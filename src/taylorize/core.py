"""Core: the minimal lazy non-commutative / skew power-series ring.

This module knows *nothing* about elementary or special functions,
host-library interop, or coefficient backends.  It provides:

- Level 0: Non-commutative formal power-series ring (``+``, ``-``, ``*``,
  ``rdiv`` / ``ldiv``, ``shift``, integer ``**``, ``compose``), with optional
  Ore/skew ``derivation`` support.
- Level 1: Algebraic / implicit equations ``P(h, Y) = 0`` via
  :meth:`Taylor.solve_algebraic`.
- Level 2: Liouville extensions (:meth:`Taylor.diff`, :meth:`Taylor.euler_diff`,
  :meth:`Taylor.integrate`, :meth:`Taylor.exp_integrate_left`,
  :meth:`Taylor.exp_integrate_right`, :meth:`Taylor.log_diff_left`,
  :meth:`Taylor.log_diff_right`).
- Level 3: Holonomic / Fuchsian regular singular equations
  ``I(theta) Y = RHS`` via :meth:`Taylor.bind_euler_ode`.
- Level 4: High-order & differentially algebraic ODEs via
  :meth:`Taylor.bind_ode` and the universal :meth:`Taylor.bind_recurrence`.

Coefficients are opaque objects of type ``T``; the core only assumes they
support ``+``, ``-``, ``*``, and division by small integers (or an explicit
inverse callback).  ``float``, ``Fraction``, ``mpmath``, ``sympy``, array
scalars, matrices, and non-commutative operators all qualify.
"""
from __future__ import annotations

import math
import numbers
from typing import Callable, Generic, Iterable, Optional, Sequence, TypeVar, Union, overload

__all__ = ["Taylor", "variable", "constant", "Derivation"]

T = TypeVar("T")
U = TypeVar("U")
Derivation = Callable[[T], T]


def _sum(items: Iterable[T], zero: T) -> T:
    """Fold ``items`` with ``+`` without requiring ``0 + x`` when non-empty."""
    it = iter(items)
    try:
        acc = next(it)
    except StopIteration:
        return zero
    for x in it:
        acc = acc + x  # type: ignore[operator]
    return acc


def _pending_rule(k: int):
    raise RuntimeError(
        f"Taylor coefficient c[{k}] was read before bind_ode()/bind_recurrence() wired it. "
        "This usually means a coupled system was evaluated during construction."
    )


def _merge_derivation(
    d1: Optional[Derivation[T]],
    d2: Optional[Derivation[T]],
) -> Optional[Derivation[T]]:
    if d1 is None:
        return d2
    if d2 is None or d1 is d2 or d1 == d2:
        return d1
    raise ValueError("Cannot combine Taylor series with different derivations.")


def _is_zero(val) -> bool:
    try:
        return bool(val == 0)
    except (TypeError, ValueError):
        return False


def _is_commutative_scalar(val) -> bool:
    if type(val) in (int, float, complex):
        return True
    flag = getattr(val, "__taylorize_commutative__", None)
    if flag is not None:
        return bool(flag)
    return isinstance(val, numbers.Number)


def _is_exact_one(val, sample) -> bool:
    if type(val) is int:
        return val == 1
    if type(val) is type(sample) and _is_commutative_scalar(val):
        return bool(val == 1)
    return False


def _effective_len(coeffs: list) -> int:
    """Length of a finite coefficient list after trimming trailing zeros (at least 1)."""
    n = len(coeffs)
    while n > 1 and _is_zero(coeffs[n - 1]):
        n -= 1
    return n


class Taylor(Generic[T]):
    """A lazy truncated formal power series ``sum_{k>=0} c[k] h^k`` over any
    (possibly non-commutative or skew) ring ``T``, with coefficients produced
    on demand."""

    __slots__ = ("c", "_rule", "_derivation", "_ode1_rhs")
    __iter__ = None

    def __init__(
        self,
        coeffs: Union["Taylor[T]", Sequence[T], T],
        _rule: Optional[Callable[[int], T]] = None,
        derivation: Optional[Derivation[T]] = None,
    ) -> None:
        self._ode1_rhs: Optional[Taylor[T]] = None
        if isinstance(coeffs, Taylor):
            self.c: list[T] = list(coeffs.c)
            self._rule: Optional[Callable[[int], T]] = coeffs._rule if _rule is None else _rule
            self._derivation: Optional[Derivation[T]] = (
                coeffs._derivation if derivation is None else derivation
            )
            if _rule is None and derivation is None:
                self._ode1_rhs = coeffs._ode1_rhs
        else:
            self.c = list(coeffs) if isinstance(coeffs, (list, tuple)) else [coeffs]  # type: ignore[arg-type]
            self._rule = _rule
            self._derivation = derivation
        if not self.c and self._rule is None:
            raise ValueError("Taylor needs at least one coefficient.")

    # -- Base: Lazy Engine & Pending Knot-Tying -------------------------------
    @classmethod
    def pending(
        cls,
        *initial_coeffs: T,
        derivation: Optional[Derivation[T]] = None,
    ) -> "Taylor[T]":
        """A Taylor with known initial coefficient(s) whose recurrence is not wired yet.

        Reading any higher coefficient raises until :meth:`bind_recurrence`,
        :meth:`bind_ode`, or :meth:`bind_euler_ode` is called.
        """
        if not initial_coeffs:
            raise ValueError("pending() requires at least one initial coefficient.")
        return cls(list(initial_coeffs), _rule=_pending_rule, derivation=derivation)

    def bind_recurrence(self, rule: Callable[[int], T]) -> "Taylor[T]":
        """Universal recurrence binder: defines ``c[k] = rule(k)`` for ``k >= len(c)``."""
        self._rule = rule
        self._ode1_rhs = None
        return self

    @property
    def primal(self) -> T:
        """The constant term ``c[0]``."""
        return self.coeff(0)

    @property
    def order(self) -> int:
        """Currently materialized truncation order."""
        return len(self.c) - 1

    @property
    def zero_elem(self) -> T:
        """Additive zero in the coefficient ring ``T``."""
        return self.coeff(0) * 0  # type: ignore[operator]

    def ensure(self, n: int) -> "Taylor[T]":
        """Materialize coefficients up to degree ``n`` (lazily if possible)."""
        c = self.c
        cur = len(c)
        if n < cur:
            return self
        rule = self._rule
        if rule is None:
            c.extend([self.zero_elem] * (n + 1 - cur))
            return self
        append = c.append
        for k in range(cur, n + 1):
            append(rule(k))
        return self

    def coeff(self, k: int) -> T:
        """Return ``c[k]`` (returning ``zero_elem`` for ``k < 0``)."""
        if k < 0:
            return self.zero_elem
        if k >= len(self.c):
            return self.zero_elem if self._rule is None else self.ensure(k).c[k]
        return self.c[k]

    @overload
    def __getitem__(self, k: int) -> T: ...

    @overload
    def __getitem__(self, k: slice) -> list[T]: ...

    def __getitem__(self, k: Union[int, slice]) -> Union[T, list[T]]:
        if isinstance(k, slice):
            if k.stop is not None and k.stop > len(self.c):
                self.ensure(k.stop - 1)
            return self.c[k]
        return self.coeff(k)

    def eval(self, h, order: Optional[int] = None):
        """Evaluate the polynomial at ``h`` with Horner's scheme."""
        if order is not None:
            self.ensure(order)
            coeffs = self.c[: order + 1]
        else:
            if not self.c:
                self.ensure(0)
            coeffs = self.c
        acc = coeffs[-1]
        for c in reversed(coeffs[:-1]):
            acc = acc * h + c  # type: ignore[operator]
        return acc

    def derivative(self, k: int) -> T:
        """Return the unnormalized ``k``-th derivative at 0: ``k! * c[k]``."""
        return self.coeff(k) * math.factorial(k)  # type: ignore[operator]

    def __repr__(self) -> str:
        return "Taylor([%s])" % ", ".join(repr(v) for v in self.c)

    # =========================================================================
    # LEVEL 0: Non-Commutative Ring Operations (with Skew/Ore & Shift)
    # =========================================================================
    def __add__(self, other: Union["Taylor[T]", T, int]) -> "Taylor[T]":
        if not isinstance(other, Taylor):
            if self._rule is None and self.c:
                n = _effective_len(self.c)
                return Taylor(
                    [self.c[0] + other, *self.c[1:n]],  # type: ignore[operator]
                    derivation=self._derivation,
                )
            if self.c:
                return Taylor(
                    [self.c[0] + other],  # type: ignore[operator]
                    _rule=lambda k: self.coeff(k),
                    derivation=self._derivation,
                )
            return Taylor(
                [],
                _rule=lambda k: (self.coeff(0) + other) if k == 0 else self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        delta = _merge_derivation(self._derivation, other._derivation)
        if self._rule is None and other._rule is None and self.c and other.c:
            na = _effective_len(self.c)
            nb = _effective_len(other.c)
            m = min(na, nb)
            same_type = type(self.c[0]) is type(other.c[0])
            out_c: list[T] = [self.c[i] + other.c[i] for i in range(m)]  # type: ignore[operator]
            if na > m:
                if same_type:
                    out_c.extend(self.c[m:na])
                else:
                    zb = other.zero_elem
                    out_c.extend(self.c[i] + zb for i in range(m, na))  # type: ignore[operator]
            elif nb > m:
                if same_type:
                    out_c.extend(other.c[m:nb])
                else:
                    za = self.zero_elem
                    out_c.extend(za + other.c[i] for i in range(m, nb))  # type: ignore[operator]
            return Taylor(out_c, derivation=delta)
        if self.c and other.c:
            return Taylor(
                [self.c[0] + other.c[0]],  # type: ignore[operator]
                _rule=lambda k: self.coeff(k) + other.coeff(k),  # type: ignore[operator]
                derivation=delta,
            )
        return Taylor(
            [],
            _rule=lambda k: self.coeff(k) + other.coeff(k),  # type: ignore[operator]
            derivation=delta,
        )

    def __radd__(self, other: Union[T, int]) -> "Taylor[T]":
        if isinstance(other, int) and other == 0:
            return self
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            return Taylor(
                [other + self.c[0], *self.c[1:n]],  # type: ignore[operator]
                derivation=self._derivation,
            )
        if self.c:
            return Taylor(
                [other + self.c[0]],  # type: ignore[operator]
                _rule=lambda k: self.coeff(k),
                derivation=self._derivation,
            )
        return Taylor(
            [],
            _rule=lambda k: (other + self.coeff(0)) if k == 0 else self.coeff(k),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def __neg__(self) -> "Taylor[T]":
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            return Taylor(
                [-c for c in self.c[:n]],  # type: ignore[operator]
                derivation=self._derivation,
            )
        if self.c:
            return Taylor(
                [-self.c[0]],  # type: ignore[operator]
                _rule=lambda k: -self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        return Taylor(
            [],
            _rule=lambda k: -self.coeff(k),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def __sub__(self, other: Union["Taylor[T]", T, int]) -> "Taylor[T]":
        if not isinstance(other, Taylor):
            if self._rule is None and self.c:
                n = _effective_len(self.c)
                return Taylor(
                    [self.c[0] - other, *self.c[1:n]],  # type: ignore[operator]
                    derivation=self._derivation,
                )
            if self.c:
                return Taylor(
                    [self.c[0] - other],  # type: ignore[operator]
                    _rule=lambda k: self.coeff(k),
                    derivation=self._derivation,
                )
            return Taylor(
                [],
                _rule=lambda k: (self.coeff(0) - other) if k == 0 else self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        delta = _merge_derivation(self._derivation, other._derivation)
        if self._rule is None and other._rule is None and self.c and other.c:
            na = _effective_len(self.c)
            nb = _effective_len(other.c)
            m = min(na, nb)
            same_type = type(self.c[0]) is type(other.c[0])
            out_c: list[T] = [self.c[i] - other.c[i] for i in range(m)]  # type: ignore[operator]
            if na > m:
                if same_type:
                    out_c.extend(self.c[m:na])
                else:
                    zb = other.zero_elem
                    out_c.extend(self.c[i] - zb for i in range(m, na))  # type: ignore[operator]
            elif nb > m:
                if same_type:
                    out_c.extend(-other.c[i] for i in range(m, nb))  # type: ignore[operator]
                else:
                    za = self.zero_elem
                    out_c.extend(za - other.c[i] for i in range(m, nb))  # type: ignore[operator]
            return Taylor(out_c, derivation=delta)
        if self.c and other.c:
            return Taylor(
                [self.c[0] - other.c[0]],  # type: ignore[operator]
                _rule=lambda k: self.coeff(k) - other.coeff(k),  # type: ignore[operator]
                derivation=delta,
            )
        return Taylor(
            [],
            _rule=lambda k: self.coeff(k) - other.coeff(k),  # type: ignore[operator]
            derivation=delta,
        )

    def __rsub__(self, other: Union[T, int]) -> "Taylor[T]":
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            return Taylor(
                [other - self.c[0], *(-c for c in self.c[1:n])],  # type: ignore[operator]
                derivation=self._derivation,
            )
        if self.c:
            return Taylor(
                [other - self.c[0]],  # type: ignore[operator]
                _rule=lambda k: -self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        return Taylor(
            [],
            _rule=lambda k: (other - self.coeff(0)) if k == 0 else -self.coeff(k),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def __mul__(self, other: Union["Taylor[T]", T, int]) -> "Taylor[T]":
        if not isinstance(other, Taylor):
            if self._derivation is None:
                if self._rule is None and self.c:
                    n = _effective_len(self.c)
                    return Taylor([c * other for c in self.c[:n]])  # type: ignore[operator]
                if self.c:
                    return Taylor(
                        [self.c[0] * other],  # type: ignore[operator]
                        _rule=lambda k: self.coeff(k) * other,  # type: ignore[operator]
                    )
                return Taylor(
                    [],
                    _rule=lambda k: self.coeff(k) * other,  # type: ignore[operator]
                )
            return self * Taylor([other], derivation=self._derivation)  # type: ignore[list-item]

        delta = _merge_derivation(self._derivation, other._derivation)
        if delta is None:
            ac = self.c
            bc = other.c
            ea = _effective_len(ac) if (self._rule is None and ac) else 0
            eb = _effective_len(bc) if (other._rule is None and bc) else 0

            # Degree-0 finite factor short-circuits: O(N^2) -> O(N) or O(1)
            if eb == 1:
                b0 = bc[0]
                if ac and _is_exact_one(b0, ac[0]):
                    return self
                return self * b0
            if ea == 1:
                a0 = ac[0]
                if bc and _is_exact_one(a0, bc[0]):
                    return other
                return a0 * other

            # Small finite polynomial product stays finite (_rule=None)
            if ea and eb and ea * eb <= 64:
                c0_f = ac[0] * bc[0]  # type: ignore[operator]
                zero_f = c0_f * 0  # type: ignore[operator]
                out_len = ea + eb - 1
                out_c: list[T] = [zero_f] * out_len
                for i in range(ea):
                    ai = ac[i]
                    if _is_zero(ai):
                        continue
                    for j in range(eb):
                        bj = bc[j]
                        if _is_zero(bj):
                            continue
                        out_c[i + j] = out_c[i + j] + ai * bj  # type: ignore[operator]
                return Taylor(out_c[: _effective_len(out_c)])

            eager = bool(ac and bc)
            is_self_square = self is other
            if eager:
                c0 = ac[0] * bc[0]  # type: ignore[operator]
                zero: Optional[T] = c0 * 0  # type: ignore[operator]
                try:
                    bool(c0 == 0)
                    can_check_zero = True
                except (TypeError, ValueError):
                    can_check_zero = False
                is_comm_square = is_self_square and _is_commutative_scalar(c0)
                init_c: list[T] = [c0]
            else:
                zero = None
                can_check_zero = False
                is_comm_square = False
                init_c = []

            def mul_rule(k: int) -> T:
                nonlocal zero, can_check_zero, is_comm_square
                if k == 0:
                    c0_val = self.coeff(0) * other.coeff(0)  # type: ignore[operator]
                    zero = c0_val * 0  # type: ignore[operator]
                    try:
                        bool(c0_val == 0)
                        can_check_zero = True
                    except (TypeError, ValueError):
                        can_check_zero = False
                    is_comm_square = is_self_square and _is_commutative_scalar(c0_val)
                    return c0_val

                la = len(ac)
                lb = len(bc)
                a_fin = ea if (self._rule is None and ea) else la
                b_fin = eb if (other._rule is None and eb) else lb
                j_min = 0 if other._rule is not None else max(0, k - b_fin + 1)
                j_max = k if self._rule is not None else min(k, a_fin - 1)
                if j_min > j_max:
                    return zero  # type: ignore[return-value]

                if can_check_zero:
                    while j_min <= j_max and j_min < la and ac[j_min] == 0:
                        j_min += 1
                    while j_min <= j_max and k - j_max < lb and bc[k - j_max] == 0:
                        j_max -= 1
                    if j_min > j_max:
                        return zero  # type: ignore[return-value]

                # Materialize strictly required boundary coefficients before loop so
                # the materialized fast path triggers without breaking causal zero guards.
                if j_max >= la and k - j_max < lb and (not can_check_zero or bc[k - j_max] != 0):
                    self.ensure(j_max)
                    la = len(ac)
                if k - j_min >= lb and j_min < la and (not can_check_zero or ac[j_min] != 0):
                    other.ensure(k - j_min)
                    lb = len(bc)

                acc: Optional[T] = None
                if j_max < la and k - j_min < lb:
                    # Fast path: all required coefficients are already materialized.
                    if is_comm_square:
                        end = (k + 1) >> 1
                        if can_check_zero:
                            for j in range(j_min, end):
                                aj = ac[j]
                                if aj == 0:
                                    continue
                                bj = ac[k - j]
                                if bj == 0:
                                    continue
                                p = aj * bj  # type: ignore[operator]
                                acc = p if acc is None else acc + p  # type: ignore[operator]
                            if acc is not None:
                                acc = acc + acc  # type: ignore[operator]
                            if (k & 1) == 0:
                                mid_idx = k >> 1
                                if j_min <= mid_idx <= j_max:
                                    mid = ac[mid_idx]
                                    if mid != 0:
                                        p = mid * mid  # type: ignore[operator]
                                        acc = p if acc is None else acc + p  # type: ignore[operator]
                        else:
                            for j in range(j_min, end):
                                p = ac[j] * ac[k - j]  # type: ignore[operator]
                                acc = p if acc is None else acc + p  # type: ignore[operator]
                            if acc is not None:
                                acc = acc + acc  # type: ignore[operator]
                            if (k & 1) == 0:
                                mid_idx = k >> 1
                                if j_min <= mid_idx <= j_max:
                                    mid = ac[mid_idx]
                                    p = mid * mid  # type: ignore[operator]
                                    acc = p if acc is None else acc + p  # type: ignore[operator]
                        return zero if acc is None else acc  # type: ignore[return-value]

                    if can_check_zero:
                        for j in range(j_min, j_max + 1):
                            aj = ac[j]
                            if aj == 0:
                                continue
                            bj = bc[k - j]
                            if bj == 0:
                                continue
                            p = aj * bj  # type: ignore[operator]
                            acc = p if acc is None else acc + p  # type: ignore[operator]
                    else:
                        for j in range(j_min, j_max + 1):
                            p = ac[j] * bc[k - j]  # type: ignore[operator]
                            acc = p if acc is None else acc + p  # type: ignore[operator]
                    return zero if acc is None else acc  # type: ignore[return-value]

                # Lazy path: preserve zero short-circuiting before forcing unmaterialized terms.
                for j in range(j_min, j_max + 1):
                    idx_b = k - j
                    has_a = j < len(ac)
                    if has_a:
                        aj = ac[j]
                        if can_check_zero and aj == 0:
                            continue
                    has_b = idx_b < len(bc)
                    if has_b:
                        bj = bc[idx_b]
                        if can_check_zero and bj == 0:
                            continue
                    if not has_a:
                        aj = self.coeff(j)
                        if can_check_zero and aj == 0:
                            continue
                    if not has_b:
                        bj = other.coeff(idx_b)
                        if can_check_zero and bj == 0:
                            continue
                    p = aj * bj  # type: ignore[operator]
                    acc = p if acc is None else acc + p  # type: ignore[operator]
                return zero if acc is None else acc  # type: ignore[return-value]

            return Taylor(
                init_c,
                _rule=mul_rule,
            )

        eager = bool(self.c and other.c)
        skew_zero: Optional[T] = None
        if eager:
            skew_c0 = self.c[0] * other.c[0]  # type: ignore[operator]
            skew_zero = skew_c0 * 0  # type: ignore[operator]
            skew_init: list[T] = [skew_c0]
        else:
            skew_init = []

        def skew_rule(k: int) -> T:
            nonlocal skew_zero
            if k == 0:
                c0_val = self.coeff(0) * other.coeff(0)  # type: ignore[operator]
                skew_zero = c0_val * 0  # type: ignore[operator]
                return c0_val
            terms: list[T] = []
            j_max = k if self._rule is not None else min(k, len(self.c) - 1)
            for j in range(j_max + 1):
                if j < len(self.c) and _is_zero(self.c[j]):
                    continue
                if j == k and other.c and _is_zero(other.c[0]):
                    continue
                aj = self.coeff(j)
                if _is_zero(aj):
                    continue
                m_min = 0 if other._rule is not None else max(0, k - j - len(other.c) + 1)
                for m in range(m_min, k - j + 1):
                    binom = ((-1) ** m) * math.comb(j + m - 1, m) if j > 0 else (1 if m == 0 else 0)
                    if binom != 0:
                        idx_b = k - j - m
                        if idx_b < len(other.c) and _is_zero(other.c[idx_b]):
                            continue
                        bm = other.coeff(idx_b)
                        if _is_zero(bm):
                            continue
                        for _ in range(m):
                            bm = delta(bm)
                        if _is_zero(bm):
                            continue
                        terms.append(aj * bm * binom)  # type: ignore[operator]
            return _sum(terms, zero=skew_zero)  # type: ignore[arg-type]

        return Taylor(
            skew_init,
            _rule=skew_rule,
            derivation=delta,
        )

    def __rmul__(self, other: Union[T, int]) -> "Taylor[T]":
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            return Taylor(
                [other * c for c in self.c[:n]],  # type: ignore[operator]
                derivation=self._derivation,
            )
        if self.c:
            return Taylor(
                [other * self.c[0]],  # type: ignore[operator]
                _rule=lambda k: other * self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        return Taylor(
            [],
            _rule=lambda k: other * self.coeff(k),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def rdiv(
        self,
        other: Union["Taylor[T]", T, int],
        inv_b0: Optional[Callable[[T], T]] = None,
    ) -> "Taylor[T]":
        """Right division ``A * B^{-1}`` (solves ``C * B = A``)."""
        if not isinstance(other, Taylor):
            if inv_b0 is None and _is_zero(other):
                raise ZeroDivisionError("division of Taylor by zero")
            inv: Callable[[T], T] = (lambda x: x / other) if inv_b0 is None else inv_b0  # type: ignore[operator]
            if self._rule is None and self.c:
                n = _effective_len(self.c)
                return Taylor(
                    [inv(c) for c in self.c[:n]],
                    derivation=self._derivation,
                )
            if self.c:
                return Taylor(
                    [inv(self.c[0])],
                    _rule=lambda k: inv(self.coeff(k)),
                    derivation=self._derivation,
                )
            return Taylor(
                [],
                _rule=lambda k: inv(self.coeff(k)),
                derivation=self._derivation,
            )
        delta = _merge_derivation(self._derivation, other._derivation)
        bc = other.c
        eb = _effective_len(bc) if (other._rule is None and bc) else 0
        if eb == 1:
            return self.rdiv(bc[0], inv_b0=inv_b0)

        resolved_inv: Optional[Callable[[T], T]] = inv_b0
        can_check_zero = False
        if bc:
            b0 = bc[0]
            try:
                bool(b0 == 0)
                can_check_zero = True
            except (TypeError, ValueError):
                can_check_zero = False
            if resolved_inv is None:
                if _is_zero(b0):
                    raise ZeroDivisionError("division by Taylor with zero constant term")
                resolved_inv = lambda x, _b0=b0: x / _b0  # type: ignore[operator,misc]

        init_c: list[T] = [resolved_inv(self.c[0])] if (bc and self.c and resolved_inv is not None) else []
        out: Taylor[T] = Taylor(init_c, derivation=delta)
        oc = out.c

        def rdiv_rule(k: int) -> T:
            nonlocal resolved_inv, can_check_zero
            if resolved_inv is None:
                b0_val = other.coeff(0)
                try:
                    bool(b0_val == 0)
                    can_check_zero = True
                except (TypeError, ValueError):
                    can_check_zero = False
                if _is_zero(b0_val):
                    raise ZeroDivisionError("division by Taylor with zero constant term")
                resolved_inv = lambda x, _b0=b0_val: x / _b0  # type: ignore[operator,misc]
            if k == 0:
                return resolved_inv(self.coeff(0))

            b_fin = eb if (other._rule is None and eb) else len(bc)
            j_max = k if other._rule is not None else min(k, b_fin - 1)
            if j_max < 1:
                return resolved_inv(self.coeff(k))

            # Materialize strictly required boundary term of divisor if needed
            if j_max >= len(bc) and k - j_max < len(oc) and (not can_check_zero or oc[k - j_max] != 0):
                other.ensure(j_max)

            acc: Optional[T] = None
            if j_max < len(bc) and k - 1 < len(oc):
                if can_check_zero:
                    for j in range(1, j_max + 1):
                        bj = bc[j]
                        if bj == 0:
                            continue
                        oj = oc[k - j]
                        if oj == 0:
                            continue
                        p = oj * bj  # type: ignore[operator]
                        acc = p if acc is None else acc + p  # type: ignore[operator]
                else:
                    for j in range(1, j_max + 1):
                        p = oc[k - j] * bc[j]  # type: ignore[operator]
                        acc = p if acc is None else acc + p  # type: ignore[operator]
            else:
                for j in range(1, j_max + 1):
                    oj = out.coeff(k - j)
                    if can_check_zero and oj == 0:
                        continue
                    bj = other.coeff(j)
                    if can_check_zero and bj == 0:
                        continue
                    p = oj * bj  # type: ignore[operator]
                    acc = p if acc is None else acc + p  # type: ignore[operator]

            ak = self.coeff(k)
            return resolved_inv(ak if acc is None else ak - acc)  # type: ignore[operator]

        return out.bind_recurrence(rdiv_rule)

    def ldiv(
        self,
        other: Union["Taylor[T]", T, int],
        inv_b0: Optional[Callable[[T], T]] = None,
    ) -> "Taylor[T]":
        """Left division ``B^{-1} * A`` (solves ``B * C = A``, where ``self`` is ``B``)."""
        if not isinstance(other, Taylor):
            other = Taylor([other], derivation=self._derivation)  # type: ignore[list-item]
        delta = _merge_derivation(self._derivation, other._derivation)
        sc = self.c
        es = _effective_len(sc) if (self._rule is None and sc) else 0
        resolved_inv: Optional[Callable[[T], T]] = inv_b0
        can_check_zero = False
        if sc:
            b0 = sc[0]
            try:
                bool(b0 == 0)
                can_check_zero = True
            except (TypeError, ValueError):
                can_check_zero = False
            if resolved_inv is None:
                if _is_zero(b0):
                    raise ZeroDivisionError("division by Taylor with zero constant term")
                resolved_inv = lambda x, _b0=b0: x / _b0  # type: ignore[operator,misc]

        if es == 1 and resolved_inv is not None:
            if other._rule is None and other.c:
                no = _effective_len(other.c)
                return Taylor([resolved_inv(c) for c in other.c[:no]], derivation=delta)
            if other.c:
                return Taylor(
                    [resolved_inv(other.c[0])],
                    _rule=lambda k: resolved_inv(other.coeff(k)),  # type: ignore[misc]
                    derivation=delta,
                )

        init_c: list[T] = [resolved_inv(other.c[0])] if (sc and other.c and resolved_inv is not None) else []
        out: Taylor[T] = Taylor(init_c, derivation=delta)
        oc = out.c

        def ldiv_rule(k: int) -> T:
            nonlocal resolved_inv, can_check_zero
            if resolved_inv is None:
                b0_val = self.coeff(0)
                try:
                    bool(b0_val == 0)
                    can_check_zero = True
                except (TypeError, ValueError):
                    can_check_zero = False
                if _is_zero(b0_val):
                    raise ZeroDivisionError("division by Taylor with zero constant term")
                resolved_inv = lambda x, _b0=b0_val: x / _b0  # type: ignore[operator,misc]
            if k == 0:
                return resolved_inv(other.coeff(0))

            s_fin = es if (self._rule is None and es) else len(sc)
            j_max = k if self._rule is not None else min(k, s_fin - 1)
            if j_max < 1:
                return resolved_inv(other.coeff(k))

            if j_max >= len(sc) and k - j_max < len(oc) and (not can_check_zero or oc[k - j_max] != 0):
                self.ensure(j_max)

            acc: Optional[T] = None
            if j_max < len(sc) and k - 1 < len(oc):
                if can_check_zero:
                    for j in range(1, j_max + 1):
                        sj = sc[j]
                        if sj == 0:
                            continue
                        oj = oc[k - j]
                        if oj == 0:
                            continue
                        p = sj * oj  # type: ignore[operator]
                        acc = p if acc is None else acc + p  # type: ignore[operator]
                else:
                    for j in range(1, j_max + 1):
                        p = sc[j] * oc[k - j]  # type: ignore[operator]
                        acc = p if acc is None else acc + p  # type: ignore[operator]
            else:
                for j in range(1, j_max + 1):
                    oj = out.coeff(k - j)
                    if can_check_zero and oj == 0:
                        continue
                    sj = self.coeff(j)
                    if can_check_zero and sj == 0:
                        continue
                    p = sj * oj  # type: ignore[operator]
                    acc = p if acc is None else acc + p  # type: ignore[operator]

            ak = other.coeff(k)
            return resolved_inv(ak if acc is None else ak - acc)  # type: ignore[operator]

        return out.bind_recurrence(ldiv_rule)

    __truediv__ = rdiv

    def __rtruediv__(self, other: Union[T, int]) -> "Taylor[T]":
        return Taylor([other], derivation=self._derivation).rdiv(self)  # type: ignore[list-item]

    def shift(self, m: int) -> "Taylor[T]":
        """Multiply by ``h^m`` (``m > 0``) or divide by ``h^{-m}`` (``m < 0``, L'Hopital shift)."""
        if m == 0:
            return Taylor(self)
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            if m > 0:
                return Taylor([self.zero_elem] * m + self.c[:n], derivation=self._derivation)
            return Taylor(
                self.c[-m:n] if n > -m else [self.zero_elem],
                derivation=self._derivation,
            )
        if m > 0:
            init = [self.zero_elem] * m if self.c else []
        else:
            init = [self.c[-m]] if len(self.c) > -m else []
        return Taylor(
            init,
            _rule=lambda k: self.coeff(k - m),
            derivation=self._derivation,
        )

    def __pow__(self, p):
        if isinstance(p, int):
            if p == 0:
                if self.c:
                    return Taylor([self.c[0] ** 0], derivation=self._derivation)  # type: ignore[operator]
                return Taylor(
                    [],
                    _rule=lambda k: (self.coeff(0) ** 0) if k == 0 else self.zero_elem,  # type: ignore[operator]
                    derivation=self._derivation,
                )
            if p < 0:
                return (self ** 0).rdiv(self ** (-p))
            res: Optional[Taylor[T]] = None
            base: Taylor[T] = self
            e = p
            while e:
                if e & 1:
                    res = base if res is None else res * base
                base = base * base
                e >>= 1
            assert res is not None
            return res
        # Non-integer / Taylor exponents are functions, not ring operations:
        # they live in taylorize.functions (deferred import, no cycle).
        from .functions import power

        return power(self, p)

    def compose(self, g: "Taylor[U]") -> "Taylor[U]":
        """Formal composition ``f(g(h))`` for any ``g`` with ``g(0) = 0``."""
        unit_u: U = g.coeff(0) * 0 + 1  # type: ignore[operator]
        powers: list[Taylor[U]] = [Taylor([unit_u], derivation=g._derivation), g]

        def g_pow(j: int) -> "Taylor[U]":
            while len(powers) <= j:
                powers.append(powers[-1] * g)
            return powers[j]

        return Taylor(
            [self.coeff(0) * unit_u],  # type: ignore[operator]
            _rule=lambda k: _sum(
                (
                    self.coeff(j) * g_pow(j).coeff(k)
                    for j in range(
                        1,
                        (k + 1) if self._rule is not None else min(k, len(self.c) - 1) + 1,
                    )
                ),  # type: ignore[misc]
                zero=g.zero_elem,
            ),
            derivation=g._derivation,
        )

    # =========================================================================
    # LEVEL 1: Algebraic / Implicit Extensions P(h, Y) = 0
    # =========================================================================
    @classmethod
    def solve_algebraic(
        cls,
        residual_fn: Callable[["Taylor[T]"], "Taylor[T]"],
        y0: T,
        inv_jacobian: Callable[[T], T],
        derivation: Optional[Derivation[T]] = None,
    ) -> "Taylor[T]":
        """Solve ``P(h, Y) = 0`` given ``y0`` and ``inv_jacobian = (dP/dY(0, y0))^{-1}``."""
        y: Taylor[T] = cls.pending(y0, derivation=derivation)

        def rule(k: int) -> T:
            y_trial = cls(y.c + [y.zero_elem], derivation=derivation)
            defect = residual_fn(y_trial).coeff(k)
            return -inv_jacobian(defect)  # type: ignore[operator]

        return y.bind_recurrence(rule)

    # =========================================================================
    # LEVEL 2: Liouville Extensions (diff, integrate, non-commutative exp_int)
    # =========================================================================
    def diff(self) -> "Taylor[T]":
        """Formal derivative ``x'(h)`` as a new lazy Taylor."""
        if self._ode1_rhs is not None:
            return self._ode1_rhs
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            if n <= 1:
                return Taylor([self.zero_elem], derivation=self._derivation)
            return Taylor(
                [(k + 1) * self.c[k + 1] for k in range(n - 1)],  # type: ignore[operator]
                derivation=self._derivation,
            )
        init = [self.c[1]] if len(self.c) > 1 else []
        return Taylor(
            init,
            _rule=lambda k: (k + 1) * self.coeff(k + 1),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def euler_diff(self) -> "Taylor[T]":
        """Euler derivative ``theta(x) = h * x'(h)`` as a new lazy Taylor."""
        if self._rule is None and self.c:
            n = _effective_len(self.c)
            if n <= 1:
                return Taylor([self.zero_elem], derivation=self._derivation)
            return Taylor(
                [self.zero_elem, *(k * self.c[k] for k in range(1, n))],  # type: ignore[operator]
                derivation=self._derivation,
            )
        if self.c:
            return Taylor(
                [self.zero_elem],
                _rule=lambda k: k * self.coeff(k),  # type: ignore[operator]
                derivation=self._derivation,
            )
        return Taylor(
            [],
            _rule=lambda k: self.zero_elem if k == 0 else k * self.coeff(k),  # type: ignore[operator]
            derivation=self._derivation,
        )

    def integrate(self, c0: Optional[T] = None) -> "Taylor[T]":
        """Formal integral with constant term ``c0`` (Picard operator)."""
        init = self.zero_elem if c0 is None else c0
        return Taylor.pending(init, derivation=self._derivation).bind_ode(self)

    def exp_integrate_left(self, y0: T) -> "Taylor[T]":
        """Solve ``Y' = self * Y`` with ``Y(0) = y0``."""
        y: Taylor[T] = Taylor.pending(y0, derivation=self._derivation)
        return y.bind_ode(self * y)

    def exp_integrate_right(self, y0: T) -> "Taylor[T]":
        """Solve ``Y' = Y * self`` with ``Y(0) = y0``."""
        y: Taylor[T] = Taylor.pending(y0, derivation=self._derivation)
        return y.bind_ode(y * self)

    def log_diff_left(self) -> "Taylor[T]":
        """Left logarithmic derivative ``Y' * Y^{-1}``."""
        return self.diff().rdiv(self)

    def log_diff_right(self) -> "Taylor[T]":
        """Right logarithmic derivative ``Y^{-1} * Y'``."""
        return self.ldiv(self.diff())

    # =========================================================================
    # LEVEL 3: Holonomic / Fuchsian Regular Singular Equations I(theta) Y = RHS
    # =========================================================================
    def bind_euler_ode(
        self,
        indicial: Callable[[int], Union[T, int]],
        rhs: "Taylor[T]",
        inv_indicial: Optional[Callable[[int, T], T]] = None,
    ) -> "Taylor[T]":
        """Bind a Fuchsian regular-singular ODE ``I(theta) Y = rhs``."""
        solve_k: Callable[[int, T], T] = (
            (lambda k, r: r / indicial(k)) if inv_indicial is None else inv_indicial  # type: ignore[operator]
        )
        return self.bind_recurrence(lambda k: solve_k(k, rhs.coeff(k)))

    # =========================================================================
    # LEVEL 4: Differentially Algebraic & High-Order Non-Commutative ODEs
    # =========================================================================
    def bind_ode(self, dy: "Taylor[T]", order: int = 1) -> "Taylor[T]":
        """Wire the ``order``-th order ODE ``y^(order) = dy`` to this series."""
        if order < 1:
            raise ValueError("order must be >= 1")
        if len(self.c) > order:
            raise RuntimeError(
                "bind_ode() cannot re-wire a Taylor after higher coefficients are materialized."
            )
        if len(self.c) < order:
            raise ValueError(
                f"bind_ode(order={order}) requires at least {order} initial coefficient(s); "
                f"got {len(self.c)}."
            )
        if order == 1:
            self.bind_recurrence(lambda k: dy.coeff(k - 1) / k)  # type: ignore[operator]
            if dy._derivation == self._derivation:
                self._ode1_rhs = dy
            return self
        if order == 2:
            return self.bind_recurrence(lambda k: dy.coeff(k - 2) / (k * (k - 1)))  # type: ignore[operator]
        return self.bind_recurrence(
            lambda k: dy.coeff(k - order) / math.perm(k, order)  # type: ignore[operator]
        )


def variable(
    x0: T,
    order: Optional[int] = None,
    unit: Optional[T] = None,
) -> Taylor[T]:
    """The independent variable, ``t = x0 + unit * h``."""
    u: T = (x0 * 0 + 1) if unit is None else unit  # type: ignore[operator]
    t: Taylor[T] = Taylor([x0, u] if order != 0 else [x0])
    if order:
        t.ensure(order)
    return t


def constant(c: T, order: Optional[int] = None) -> Taylor[T]:
    t: Taylor[T] = Taylor([c])
    if order:
        t.ensure(order)
    return t
