from fractions import Fraction

import numpy as np
import pytest

from taylorize import Taylor, atan, constant, cos, derivative, exp, sin, taylor_series, variable


def test_derivative_of_exp():
    assert abs(derivative(exp, k=5)(0.0) - 1.0) < 1e-12


def test_sin_series_matches_factorials():
    c = taylor_series(sin, order=9)(0.0)
    expected = [0.0, 1.0, 0.0, -1 / 6, 0.0, 1 / 120, 0.0, -1 / 5040, 0.0, 1 / 362880]
    for a, b in zip(c, expected):
        assert abs(a - b) < 1e-15


def test_finite_polynomial_preservation_and_diff():
    # variable(x0, order=50) preserves .c length while diff() stays degree-0 finite
    x = variable(Fraction(2), order=50)
    assert len(x.c) == 51
    dx = x.diff()
    assert dx._rule is None
    assert dx.c == [Fraction(1)]

    # Constant diff and euler_diff stay finite
    c = constant(Fraction(7), order=10)
    assert c.diff()._rule is None and c.diff().c == [Fraction(0)]
    assert x.euler_diff()._rule is None and x.euler_diff().c == [Fraction(0), Fraction(1)]

    # Ring ops on small finite polynomials stay finite
    p = (1 + x * x) - (2 * x)
    assert p._rule is None
    assert [p.coeff(k) for k in range(5)] == [
        Fraction(1),
        Fraction(2),
        Fraction(1),
        Fraction(0),
        Fraction(0),
    ]
    assert p.shift(2)._rule is None
    assert p.shift(2).c == [Fraction(0), Fraction(0), Fraction(1), Fraction(2), Fraction(1)]
    assert p.shift(-1)._rule is None
    assert p.shift(-1).c == [Fraction(2), Fraction(1)]
    assert p.shift(-5).c == [Fraction(0)]

    # Scalar rdiv/mul on finite polynomial stays finite
    q = p / Fraction(2)
    assert q._rule is None
    assert q.c == [Fraction(1, 2), Fraction(1), Fraction(1, 2)]


def test_ode1_diff_shortcut_and_reset():
    x = variable(Fraction(0))
    s = sin(x)
    ds = s.diff()
    assert [ds.coeff(k) for k in range(7)] == [cos(x).coeff(k) for k in range(7)]

    # Overwriting with bind_recurrence clears _ode1_rhs
    y = Taylor.pending(Fraction(1))
    y.bind_ode(y)
    assert y._ode1_rhs is y
    y.bind_recurrence(lambda k: Fraction(0))
    assert y._ode1_rhs is None


def test_commutative_and_noncommutative_squaring():
    # Commutative squaring with leading zeros, odd/even degrees
    for init in ([0, 1, 2, 3, 4], [0, 0, 1, -2, 3], [1, -1, 2, -3, 5]):
        a = Taylor([Fraction(v) for v in init]).bind_recurrence(
            lambda k, _init=init: Fraction(k, k + 1)
        )
        # Compare self*self (symmetric fast path) vs distinct identical series (general path)
        b = Taylor([Fraction(v) for v in init]).bind_recurrence(
            lambda k, _init=init: Fraction(k, k + 1)
        )
        sq = a * a
        gen = a * b
        assert [sq.coeff(k) for k in range(12)] == [gen.coeff(k) for k in range(12)]

    # Non-commutative squaring must NOT assume a_j * a_{k-j} == a_{k-j} * a_j
    from test_levels import NCExpr

    X, Y = NCExpr.gen("X"), NCExpr.gen("Y")
    A = Taylor([X, Y]).bind_recurrence(lambda k: X if k % 2 == 0 else Y)
    B = Taylor([X, Y]).bind_recurrence(lambda k: X if k % 2 == 0 else Y)
    sq_nc = A * A
    gen_nc = A * B
    assert sq_nc.coeff(1) == X * Y + Y * X
    assert sq_nc.coeff(1) != (X * Y) * 2
    assert [sq_nc.coeff(k) for k in range(6)] == [gen_nc.coeff(k) for k in range(6)]


def test_rdiv_ldiv_finite_and_infinite_and_ndarray():
    # Finite divisor: atan'(x) = 1 / (1 + x^2)
    x = variable(Fraction(0))
    a = atan(x)
    assert [a.coeff(k) for k in range(8)] == [
        Fraction(0),
        Fraction(1),
        Fraction(0),
        Fraction(-1, 3),
        Fraction(0),
        Fraction(1, 5),
        Fraction(0),
        Fraction(-1, 7),
    ]

    # Infinite series division: sin(x) / cos(x) == tan(x)
    ratio = sin(x).rdiv(cos(x))
    ratio_l = cos(x).ldiv(sin(x))
    expected = [
        Fraction(0),
        Fraction(1),
        Fraction(0),
        Fraction(1, 3),
        Fraction(0),
        Fraction(2, 15),
        Fraction(0),
        Fraction(17, 315),
    ]
    assert [ratio.coeff(k) for k in range(8)] == expected
    assert [ratio_l.coeff(k) for k in range(8)] == expected

    # Zero constant term raises
    with pytest.raises(ZeroDivisionError):
        _ = Taylor([Fraction(1)]).rdiv(x)
    with pytest.raises(ZeroDivisionError):
        _ = x.ldiv(Taylor([Fraction(1)]))

    # NumPy array coefficients (bool(arr == 0) raises ValueError -> tests can_check_zero=False)
    v = variable(np.array([0.2, 0.4]))
    s = np.sin(v)
    c = np.cos(v)
    prod = s * s + c * c
    assert np.allclose(prod.coeff(0), [1.0, 1.0])
    for k in range(1, 7):
        assert np.allclose(prod.coeff(k), [0.0, 0.0], atol=1e-14)
    t_div = s.rdiv(c)
    t_ref = np.tan(v)
    for k in range(7):
        assert np.allclose(t_div.coeff(k), t_ref.coeff(k), atol=1e-14)


def test_compose_with_lazy_empty_g_and_sub_mixed_types():
    # g starts with empty c (lazy) and g(0) == 0
    g = Taylor([], _rule=lambda k: Fraction(0) if k == 0 else Fraction(1, k))
    f = Taylor([Fraction(1), Fraction(2), Fraction(3)])
    comp = f.compose(g)
    # 1 + 2*(h + h^2/2 + h^3/3) + 3*(h + h^2/2 + ...)^2 = 1 + 2h + 4h^2 + (11/3)h^3
    assert [comp.coeff(k) for k in range(4)] == [
        Fraction(1),
        Fraction(2),
        Fraction(4),
        Fraction(11, 3),
    ]

    # Mixed-type finite addition/subtraction preserves type promotion
    a = Taylor([0.0])
    b = Taylor([Fraction(1), Fraction(2)])
    s = a + b
    d = a - b
    assert isinstance(s.coeff(1), float) and s.coeff(1) == 2.0
    assert isinstance(d.coeff(1), float) and d.coeff(1) == -2.0
