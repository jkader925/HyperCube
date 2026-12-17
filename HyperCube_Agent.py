"""MCP server core for the Support Astronomer (HyperCube_Agent_SPEC.md). Qt-free, stdlib only.

An agent CLI (Claude Code, Codex, …) connects to a running HyperCube over MCP —
JSON-RPC 2.0 on the Streamable-HTTP transport, bound to 127.0.0.1 — and calls
tools that read or change HyperCube's state. This module is the protocol and
the transport; the tools themselves are in HyperCube_AgentTools.py.

Deliberately not the `mcp` SDK: the subset used here (initialize, tools/*,
resources/*, ping) is small and stable, and HyperCube stays dependency-light.

Security: loopback only, a random bearer token per session, and the Origin
header is checked so a web page in the user's browser cannot drive the GUI.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import shlex
import stat
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

SERVER_NAME = 'hypercube'
PROTOCOL_FALLBACK = '2025-06-18'
TOKEN_ENV = 'HYPERCUBE_MCP_TOKEN'
URL_ENV = 'HYPERCUBE_MCP_URL'
MAX_BODY = 8 * 1024 * 1024


# ── tools and results ───────────────────────────────────────────────────────
class ToolError(Exception):
    """A failure to report to the agent (isError), not a server fault."""


@dataclass
class ToolResult:
    content: list = field(default_factory=list)
    is_error: bool = False

    def to_mcp(self):
        return {'content': self.content, 'isError': bool(self.is_error)}


def text(s):
    return {'type': 'text', 'text': str(s)}


def json_text(obj):
    return text(json.dumps(obj, indent=1, default=_json_default))


def image_png(data: bytes):
    return {'type': 'image', 'data': base64.b64encode(data).decode('ascii'), 'mimeType': 'image/png'}


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[..., Any]
    input_schema: dict = field(default_factory=lambda: {'type': 'object', 'properties': {}})
    readonly: bool = True
    confirm: bool = False          # Stage 2: HyperCube asks the user first
    visible: bool = False          # changes what the user sees (watch layer, Stage 4)
    title: str = ''
    timeout: float = 60.0          # seconds the GUI thread may take
    on_gui: bool = True            # False: run in the request thread (network calls);
                                   # the handler then marshals its own GUI work

    def describe(self):
        d = {'name': self.name, 'description': self.description, 'inputSchema': self.input_schema,
             'annotations': {'readOnlyHint': bool(self.readonly),
                             'destructiveHint': bool(self.confirm and not self.readonly)}}
        if self.title:
            d['title'] = self.title
            d['annotations']['title'] = self.title
        return d


@dataclass
class Resource:
    uri: str
    name: str
    description: str
    loader: Callable[[], str]
    mime_type: str = 'text/markdown'


def _coerce(result):
    """A handler may return a ToolResult, a list of content blocks, a dict
    (sent as JSON text) or anything else (sent as text)."""
    if isinstance(result, ToolResult):
        return result
    if isinstance(result, list) and all(isinstance(b, dict) and 'type' in b for b in result):
        return ToolResult(result)
    if isinstance(result, dict) and result.get('type') in ('text', 'image', 'resource') \
            and set(result) <= {'type', 'text', 'data', 'mimeType', 'resource'}:
        return ToolResult([result])              # one content block, not data
    if isinstance(result, dict):
        return ToolResult([json_text(result)])
    return ToolResult([text('' if result is None else result)])


def _check_args(tool, args):
    """Required keys present and no unknown keys (the agent learns its mistake
    from the message instead of a TypeError from deep inside a handler)."""
    if not isinstance(args, dict):
        raise ToolError('arguments must be an object')
    schema = tool.input_schema or {}
    props = schema.get('properties', {})
    missing = [k for k in schema.get('required', []) if k not in args]
    unknown = [k for k in args if props and k not in props]
    if missing:
        raise ToolError(f'missing argument(s): {", ".join(missing)}')
    if unknown:
        raise ToolError(f'unknown argument(s): {", ".join(unknown)}; '
                        f'{tool.name} takes {", ".join(props) or "none"}')
    for k, v in args.items():
        t = props.get(k, {}).get('type')
        ok = {'integer': lambda v: isinstance(v, int) and not isinstance(v, bool)
              or isinstance(v, float) and v.is_integer(),
              'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
              'string': lambda v: isinstance(v, str),
              'boolean': lambda v: isinstance(v, bool),
              'array': lambda v: isinstance(v, list)}.get(t)
        if ok is not None and v is not None and not ok(v):
            raise ToolError(f'argument {k!r} must be {t}, got {type(v).__name__}')
        if t == 'integer' and isinstance(v, float):
            args[k] = int(v)
        enum = props.get(k, {}).get('enum')
        if enum and v not in enum:
            raise ToolError(f'argument {k!r} must be one of {enum}')
    return args


# ── the server (transport-independent) ─────────────────────────────────────
class McpServer:
    """JSON-RPC dispatch. `call_on_gui(fn, timeout)` runs a tool body on the
    GUI thread and returns its value (identity when None: tests, headless)."""

    def __init__(self, name=SERVER_NAME, version='0', instructions='', call_on_gui=None):
        self.name, self.version, self.instructions = name, version, instructions
        self.call_on_gui = call_on_gui
        self.tools: dict[str, Tool] = {}
        self.resources: dict[str, Resource] = {}
        self.listeners: list[Callable[[dict], None]] = []   # activity events (Stage 4)
        self.clients: list[dict] = []
        self.journal: list[dict] = []      # every state-changing call, in order
        self._lock = threading.Lock()
        # Called in the REQUEST thread around every tool call (Stage 4):
        # before_call(tool, args) may block (Pause) or raise ToolError (refuse);
        # after_call(tool, args, result) may block (the "watchable" hold).
        self.before_call: Callable | None = None
        self.after_call: Callable | None = None

    def add_tool(self, tool: Tool):
        self.tools[tool.name] = tool
        return tool

    def tool(self, name, description, schema=None, **flags):
        """Decorator form of add_tool."""
        def wrap(fn):
            self.add_tool(Tool(name, description, fn, schema or {'type': 'object', 'properties': {}},
                               **flags))
            return fn
        return wrap

    def add_resource(self, res: Resource):
        self.resources[res.uri] = res

    def _emit(self, event):
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:
                pass

    # JSON-RPC ---------------------------------------------------------------
    def handle(self, msg):
        """One message (or a batch list) → response (or None for notifications)."""
        if isinstance(msg, list):
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            return out or None
        if not isinstance(msg, dict) or msg.get('jsonrpc') != '2.0':
            return _rpc_error(None, -32600, 'invalid request')
        mid, method = msg.get('id'), msg.get('method')
        if method is None:          # a response from the client: nothing to do
            return None
        is_note = 'id' not in msg
        try:
            result = self._dispatch(method, msg.get('params') or {})
        except _RpcError as e:
            return None if is_note else _rpc_error(mid, e.code, e.message)
        except Exception as e:      # a bug here must not take down the GUI
            traceback.print_exc()
            return None if is_note else _rpc_error(mid, -32603, f'{type(e).__name__}: {e}')
        return None if is_note else {'jsonrpc': '2.0', 'id': mid, 'result': result}

    def _dispatch(self, method, params):
        if method == 'initialize':
            info = params.get('clientInfo') or {}
            self.clients.append({'name': info.get('name', '?'), 'version': info.get('version', '?'),
                                 'time': time.time()})
            self._emit({'kind': 'connect', 'client': info})
            return {'protocolVersion': params.get('protocolVersion') or PROTOCOL_FALLBACK,
                    'capabilities': {'tools': {'listChanged': False},
                                     'resources': {'listChanged': False, 'subscribe': False}},
                    'serverInfo': {'name': self.name, 'version': self.version},
                    'instructions': self.instructions}
        if method.startswith('notifications/'):
            return {}
        if method == 'ping':
            return {}
        if method == 'tools/list':
            return {'tools': [t.describe() for t in self.tools.values()]}
        if method == 'tools/call':
            return self.call_tool(params.get('name'), params.get('arguments') or {}).to_mcp()
        if method == 'resources/list':
            return {'resources': [{'uri': r.uri, 'name': r.name, 'description': r.description,
                                   'mimeType': r.mime_type} for r in self.resources.values()]}
        if method == 'resources/read':
            r = self.resources.get(params.get('uri'))
            if r is None:
                raise _RpcError(-32002, f'unknown resource {params.get("uri")!r}')
            return {'contents': [{'uri': r.uri, 'mimeType': r.mime_type, 'text': r.loader()}]}
        if method in ('resources/templates/list',):
            return {'resourceTemplates': []}
        if method in ('prompts/list',):
            return {'prompts': []}
        raise _RpcError(-32601, f'method not found: {method}')

    def call_tool(self, name, args) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult([text(f'unknown tool {name!r}; available: {", ".join(self.tools)}')], True)
        t0 = time.time()
        with self._lock:
            self._ncalls = getattr(self, '_ncalls', 0) + 1
            call_id = self._ncalls
        self._emit({'kind': 'start', 'call': call_id, 'tool': name, 'args': args,
                    'visible': tool.visible})
        try:
            args = _check_args(tool, dict(args))
            if self.before_call is not None:
                self.before_call(tool, args)
            run = lambda: tool.handler(**args)                      # noqa: E731
            res = _coerce(self.call_on_gui(run, tool.timeout)
                          if (self.call_on_gui and tool.on_gui) else run())
        except ToolError as e:
            res = ToolResult([text(str(e))], True)
        except Exception as e:
            traceback.print_exc()
            res = ToolResult([text(f'{name} failed: {type(e).__name__}: {e}')], True)
        if self.after_call is not None:
            try:
                self.after_call(tool, args, res)
            except Exception:
                pass
        summary = next((b.get('text', '')[:300] for b in res.content if b.get('type') == 'text'), '')
        jidx = None
        if not tool.readonly:
            with self._lock:
                self.journal.append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'tool': name,
                                     'args': args, 'ok': not res.is_error, 'summary': summary})
                jidx = len(self.journal) - 1
        self._emit({'kind': 'end', 'call': call_id, 'tool': name, 'args': args,
                    'error': res.is_error, 'seconds': time.time() - t0, 'visible': tool.visible,
                    'summary': summary, 'journal_index': jidx})
        return res


class _RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def _rpc_error(mid, code, message):
    return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': code, 'message': message}}


# ── Streamable-HTTP transport ───────────────────────────────────────────────
_LOCAL_HOSTS = {'127.0.0.1', 'localhost', '::1', '[::1]'}


def origin_allowed(origin):
    """No Origin (CLI clients) or a loopback origin. Anything else is a web page."""
    if not origin or origin == 'null':
        return not origin
    try:
        return urlparse(origin).hostname in _LOCAL_HOSTS
    except Exception:
        return False


class HttpTransport:
    """Serve `server` at http://127.0.0.1:<port>/mcp in a daemon thread."""

    def __init__(self, server: McpServer, token=None, host='127.0.0.1', port=0):
        self.server = server
        self.token = token or secrets.token_urlsafe(32)
        self.host, self.port = host, port
        self._httpd = None
        self._thread = None

    @property
    def url(self):
        return f'http://{self.host}:{self.port}/mcp'

    @property
    def running(self):
        return self._httpd is not None

    def start(self):
        if self._httpd is not None:
            return self.url
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *a):          # quiet; the GUI shows activity
                pass

            def _send(self, code, body=b'', ctype='application/json', extra=None):
                self.send_response(code)
                if body:
                    self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _guard(self):
                if urlparse(self.path).path.rstrip('/') != '/mcp':
                    self._send(404, b'{"error":"not found"}')
                    return False
                if not origin_allowed(self.headers.get('Origin')):
                    self._send(403, b'{"error":"origin not allowed"}')
                    return False
                auth = self.headers.get('Authorization', '')
                if not secrets.compare_digest(auth, f'Bearer {outer.token}'):
                    self._send(401, b'{"error":"missing or wrong bearer token"}',
                               extra={'WWW-Authenticate': 'Bearer'})
                    return False
                return True

            def do_POST(self):
                if not self._guard():
                    return
                n = int(self.headers.get('Content-Length') or 0)
                if n <= 0 or n > MAX_BODY:
                    self._send(400, b'{"error":"bad length"}')
                    return
                try:
                    msg = json.loads(self.rfile.read(n))
                except Exception:
                    self._send(400, json.dumps(_rpc_error(None, -32700, 'parse error')).encode())
                    return
                resp = outer.server.handle(msg)
                if resp is None:
                    self._send(202)
                else:
                    self._send(200, json.dumps(resp, default=_json_default).encode())

            def do_GET(self):               # no server-initiated stream
                if self._guard():
                    self._send(405, extra={'Allow': 'POST, DELETE'})

            def do_DELETE(self):
                if self._guard():
                    self._send(200)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, name='hypercube-mcp',
                                        daemon=True)
        self._thread.start()
        return self.url

    def stop(self):
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None


# ── connection file and client launch configuration ───────────────────────
def agent_dir():
    d = Path(os.environ.get('HYPERCUBE_AGENT_DIR') or Path.home() / '.hypercube' / 'agent')
    d.mkdir(parents=True, exist_ok=True)
    try:
        d.chmod(0o700)
    except OSError:
        pass
    return d


def _write_private(path: Path, data: str):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, 'w') as f:
        f.write(data)
    return path


def write_connection_file(url, token):
    """~/.hypercube/agent/connection.json (0600): lets the stdio bridge and
    outside clients find this HyperCube."""
    return _write_private(agent_dir() / 'connection.json',
                          json.dumps({'url': url, 'token': token, 'pid': os.getpid()}))


def remove_connection_file():
    p = agent_dir() / 'connection.json'
    try:
        if json.loads(p.read_text()).get('pid') == os.getpid():
            p.unlink()
    except Exception:
        pass


def read_connection_file():
    return json.loads((agent_dir() / 'connection.json').read_text())


def claude_mcp_config(url, token):
    """The --mcp-config JSON for Claude Code."""
    return {'mcpServers': {SERVER_NAME: {'type': 'http', 'url': url,
                                          'headers': {'Authorization': f'Bearer {token}'}}}}


def write_claude_config(url, token):
    return _write_private(agent_dir() / 'claude_mcp.json', json.dumps(claude_mcp_config(url, token)))


def claude_command(url, token):
    """argv for Claude Code connected to this HyperCube (per launch; the user's
    own config is not edited)."""
    return ['claude', '--mcp-config', str(write_claude_config(url, token))]


def codex_command(url):
    """argv for Codex; the token is read from $HYPERCUBE_MCP_TOKEN (set it in
    the launching environment), so it never appears in argv or shell history."""
    return ['codex', '-c', f'mcp_servers.{SERVER_NAME}.url="{url}"',
            '-c', f'mcp_servers.{SERVER_NAME}.bearer_token_env_var="{TOKEN_ENV}"']


def shell_line(argv):
    return ' '.join(shlex.quote(a) for a in argv)


def find_cli(name, shell=None, timeout=8.0):
    """Path of an installed CLI, looked up through the user's LOGIN shell — a
    Finder-launched app does not inherit the shell's PATH (npm globals,
    ~/.local/bin, Homebrew), so shutil.which alone reports false absences."""
    import shutil
    shell = shell or os.environ.get('SHELL') or '/bin/zsh'
    try:
        if os.path.basename(shell).lstrip('-') in ('csh', 'tcsh'):
            # csh/tcsh: `-l` must be the sole flag, and there is no `command -v`.
            probe = [shell, '-c', f'which {shlex.quote(name)}']
        else:
            probe = [shell, '-l', '-c', f'command -v {shlex.quote(name)}']
        out = subprocess.run(probe,
                             capture_output=True, text=True, timeout=timeout,
                             stdin=subprocess.DEVNULL)
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip().startswith('/')]
        if out.returncode == 0 and lines:
            return lines[-1]
    except Exception:
        pass
    return shutil.which(name)
