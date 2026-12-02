"""HyperCube_FastExpr: compiled constraint expressions must equal asteval's, bit for bit,
refuse anything but plain arithmetic, and leave errors to asteval."""
import math

import numpy as np
import pytest
from asteval import Interpreter
from lmfit import Parameters

import HyperCube_FastExpr as FE
import HyperCube_fit  # noqa: F401  (installs FastInterpreter, as the GUI/batch/workers do)

EXPRS = [
    '0.99775 * cen2', '1.003145 * sigma2', 'cen2 * 0.997750', 'amp2 / 2.94',
    '2.98 * amp3', '-0.5 * cen2 + 1e-3', 'sqrt(sigma2**2 + 1.27**2)',
    'ratio1 * amp2', 'max(amp2, 0.0) - min(amp3, 1.0)', '(cen2 - 6562.819) / 6562.819 * 299792.458',
    'amp2 // 3 + amp3 % 2', 'abs(-sigma2)', 'exp(log(amp2))',
]


def _pair():
    a, f = Interpreter(), FE.FastInterpreter()
    return a, f


@pytest.mark.parametrize('use_np', [False, True])
def test_bitwise_equal_to_asteval(use_np):
    a, f = _pair()
    rng = np.random.default_rng(0)
    for _ in range(500):
        for k, base in (('cen2', 6821.2), ('sigma2', 2.3), ('amp2', 0.02), ('amp3', 0.7), ('ratio1', 1.1)):
            v = base * (1 + 0.05 * rng.standard_normal())
            v = np.float64(v) if use_np else float(v)
            a.symtable[k] = v
            f.symtable[k] = v
        for e in EXPRS:
            x, y = a.eval(a.parse(e)), f.eval(f.parse(e))
            assert type(x) is type(y), e
            assert (x == y) or (math.isnan(x) and math.isnan(y)), (e, x, y)


@pytest.mark.parametrize('expr', [
    '__import__("os").system("true")', 'open("x")', 'cen2.__class__', 'eval("1")',
    '[c for c in (1, 2)]', 'lambda: 1', 'cen2[0]', 'getattr(cen2, "real")', 'sqrt(x=cen2)',
    '"a" * 3', 'cen2 if cen2 else 1', 'cen2 > 1',
])
def test_only_plain_arithmetic_is_compiled(expr):
    f = FE.FastInterpreter()
    assert FE._compile(f.parse(expr)) is FE._NO_CODE


def test_errors_still_come_from_asteval():
    f = FE.FastInterpreter()
    f.symtable['x'] = 1.0
    node = f.parse('x / 0.0')        # compiles, raises ZeroDivisionError -> asteval path
    assert f.eval(node) is None
    assert len(f.error) > 0
    node = f.parse('undefined_name * 2')
    assert f.eval(node) is None
    assert len(f.error) > 0
    # a later clean evaluation clears the error state, as asteval does
    assert f.eval(f.parse('x * 2.0')) == 2.0 and f.error == []


def test_lmfit_parameters_use_it_and_copies_keep_it():
    p = Parameters()
    p.add('cen2', value=6821.2)
    p.add('cen1', expr='0.99775 * cen2')
    assert isinstance(p._asteval, FE.FastInterpreter)
    q = p.copy()
    assert isinstance(q._asteval, FE.FastInterpreter)
    q['cen2'].value = 6830.0
    assert q['cen1'].value == 0.99775 * 6830.0
