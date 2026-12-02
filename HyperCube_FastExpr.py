"""Compiled evaluation of lmfit constraint expressions (Qt-free).

lmfit re-evaluates every constrained parameter (K-group ties such as
``cen8 = 1.003145 * cen2``, doublet ratios, ...) each time any parameter value is
read, through asteval, which interprets the expression's syntax tree node by
node in Python. In a HyperCube cube fit that is about half of all fit time
(3.7 M evaluations for 300 spaxels of a two-component Hα model).

`FastInterpreter` is an asteval ``Interpreter`` whose ``eval`` runs an
already-parsed expression as compiled Python bytecode instead. The bytecode
performs the same operations in the same order as asteval's tree walk
(asteval's ``safe_add`` / ``safe_mult`` / ``safe_pow`` only add size guards for
strings, sequences and huge exponents, never different arithmetic on numbers),
so results are bit-identical — verified against the committed kernel by
`test_fast_expr.py`.

Safety: templates are shared files, so an expression is compiled only if its
syntax tree is plain arithmetic — numbers, names, + − × ÷ ** // %, unary ±, and
calls to a fixed set of math functions — and it runs with no builtins. Anything
else, and any evaluation that raises, goes through asteval exactly as before,
so errors are reported the way lmfit expects.

`install()` makes lmfit's ``Parameters`` use it; ``HYPERCUBE_ASTEVAL=1`` in the
environment turns it off (plain asteval everywhere).
"""
import ast
import os

from asteval import Interpreter

_FUNCS = frozenset({
    'sqrt', 'exp', 'log', 'log10', 'log2', 'abs', 'fabs', 'min', 'max',
    'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan', 'arctan2',
    'sinh', 'cosh', 'tanh', 'radians', 'degrees', 'hypot', 'pow',
})
_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.FloorDiv, ast.Mod,
        ast.USub, ast.UAdd)
_NO_CODE = False   # marker stored on a node that must stay with asteval


def _plain_arithmetic(node):
    """True if `node` is arithmetic over numbers, names and whitelisted calls."""
    if isinstance(node, ast.Expression):
        return _plain_arithmetic(node.body)
    if isinstance(node, ast.BinOp):
        return (isinstance(node.op, _OPS) and _plain_arithmetic(node.left)
                and _plain_arithmetic(node.right))
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, _OPS) and _plain_arithmetic(node.operand)
    if isinstance(node, ast.Name):
        return isinstance(node.ctx, ast.Load) and not node.id.startswith('_')
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.Call):
        return (isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords and all(_plain_arithmetic(a) for a in node.args))
    return False


def _compile(node):
    """Bytecode for an asteval-parsed expression, or _NO_CODE."""
    try:
        if isinstance(node, ast.Module) and len(node.body) == 1 and isinstance(node.body[0], ast.Expr):
            expr = ast.Expression(body=node.body[0].value)
        elif isinstance(node, ast.Expression):
            expr = node
        else:
            return _NO_CODE
        if not _plain_arithmetic(expr):
            return _NO_CODE
        return compile(ast.fix_missing_locations(expr), '<lmfit-expr>', 'eval')
    except Exception:
        return _NO_CODE


class FastInterpreter(Interpreter):
    """asteval Interpreter that runs plain-arithmetic parsed expressions as bytecode."""

    _GLOBALS = {'__builtins__': {}}

    def eval(self, expr, lineno=0, show_errors=True, raise_errors=False):
        if isinstance(expr, ast.AST) and isinstance(self.symtable, dict):
            code = getattr(expr, '_hc_code', None)
            if code is None:
                code = _compile(expr)
                try:
                    expr._hc_code = code     # cached on the node: freed with it
                except Exception:
                    pass
            if code is not _NO_CODE:
                try:
                    value = eval(code, self._GLOBALS, self.symtable)  # noqa: S307 (whitelisted AST)
                except Exception:
                    pass                      # asteval reports the error its own way
                else:
                    # The state asteval.eval leaves after a clean evaluation.
                    self.lineno = lineno
                    self.error = []
                    self.error_msg = None
                    return value
        return super().eval(expr, lineno=lineno, show_errors=show_errors,
                            raise_errors=raise_errors)


def install():
    """Make lmfit Parameters created from now on use FastInterpreter.

    Returns True if installed. Parameters that already exist keep their own
    interpreter; every copy (Model.fit, Parameters.copy, loads) builds a new one.
    """
    if os.environ.get('HYPERCUBE_ASTEVAL', '') == '1':
        return False
    import lmfit.parameter as _lp
    _lp.Interpreter = FastInterpreter
    return True
