#!/usr/bin/env python3
"""stdio ⇄ HTTP bridge to a running HyperCube's MCP server. Stdlib only.

For MCP clients that only launch stdio servers (e.g. Claude Desktop):

    {"mcpServers": {"hypercube": {"command": "python3",
                                   "args": ["/path/to/hypercube_mcp_bridge.py"]}}}

The URL and token come from $HYPERCUBE_MCP_URL / $HYPERCUBE_MCP_TOKEN, or else
from ~/.hypercube/agent/connection.json, which HyperCube writes when its agent
server starts (Support → Agent Server…). Messages are newline-delimited JSON-RPC.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _connection():
    url, token = os.environ.get('HYPERCUBE_MCP_URL'), os.environ.get('HYPERCUBE_MCP_TOKEN')
    if url and token:
        return url, token
    d = Path(os.environ.get('HYPERCUBE_AGENT_DIR') or Path.home() / '.hypercube' / 'agent')
    try:
        c = json.loads((d / 'connection.json').read_text())
        return c['url'], c['token']
    except Exception:
        return None, None


def _error(mid, message):
    return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32000, 'message': message}}


def forward(line):
    try:
        msg = json.loads(line)
    except ValueError:
        return _error(None, 'parse error')
    mid = msg.get('id') if isinstance(msg, dict) else None
    url, token = _connection()            # re-read: HyperCube may have restarted
    if not url:
        return None if mid is None else _error(
            mid, 'HyperCube is not running its agent server (Support → Agent Server… → Start).')
    req = urllib.request.Request(url, data=line.encode(), method='POST', headers={
        'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream',
        'Authorization': f'Bearer {token}'})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            body = r.read()
    except (urllib.error.URLError, OSError) as e:
        return None if mid is None else _error(mid, f'cannot reach HyperCube at {url}: {e}')
    return json.loads(body) if body else None


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = forward(line)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + '\n')
            sys.stdout.flush()


if __name__ == '__main__':
    main()
