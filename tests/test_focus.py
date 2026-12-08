from fractions import Fraction
from math import comb, prod

import pytest
import sympy as sp


def circle_means(degree):
    """Normalized angular means of x**i y**(degree-i) on the unit circle."""
    if degree % 2:
        return [0] * (degree + 1)
    # Integration by parts gives (i-1)!! (j-1)!! / (i+j)!! for even i,j.
    denominator = prod(range(2, degree + 1, 2))
    return [Fraction(prod(range(1, i, 2)) * prod(range(1, degree - i, 2)), denominator)
            if i % 2 == 0 else 0 for i in range(degree + 1)]


@pytest.mark.parametrize("degree", [3, 4, 9, 10, 31, 32])
def test_homological_mean_and_rotation_equation(verifier, degree):
    x, y = sp.symbols("x y")
    radius_squared = x*x + y*y
    primitive = (2*x - 3*y)**degree / 7
    mean = Fraction(0)
    radial = 0
    if degree % 2 == 0:
        radial = radius_squared**(degree // 2)
        # The even-degree gauge in the verifier fixes the pure-y coefficient.
        primitive -= sp.Rational((-3)**degree, 7) * radial
        mean = Fraction(-5, 13)

    def rotate(polynomial):
        return x * sp.diff(polynomial, y) - y * sp.diff(polynomial, x)

    # Rotation differentiates in angle, so its mean over a period vanishes.
    forcing = sp.Poly(mean * radial - rotate(primitive), x, y)
    coefficients = [Fraction(forcing.coeff_monomial(x**i * y**(degree-i)))
                    for i in range(degree + 1)]
    solution, ell = verifier["focus_homological"](coefficients, circle_means(degree))
    recovered = sum(c * x**i * y**(degree-i) for i, c in enumerate(solution))
    assert ell == mean
    assert sp.Poly(rotate(recovered) + forcing.as_expr() - ell * radial, x, y).is_zero
    assert sp.Poly(recovered - primitive, x, y).is_zero


@pytest.mark.parametrize("order,gamma", [(2, Fraction(0)), (1, Fraction(-2, 3)),
                                        (2, Fraction(5, 11)), (5, Fraction(-7, 13))],
                         ids=["circle", "first", "second", "fifth"])
def test_radial_field_first_nonzero_focus(verifier, order, gamma):
    # X = (-y,x) + gamma (x²+y²)^order (x,y) gives
    # X((x²+y²)/2) = gamma (x²+y²)^(order+1) identically.
    terms = []
    for j in range(order + 1):
        i = 2*j
        k = 2*(order-j)
        weight = gamma * comb(order, j)
        terms.extend([(0, i+1, k, weight), (1, i, k+1, weight)])
    levels = [None, None, [Fraction(1, 2), 0, Fraction(1, 2)]]
    for degree in range(3, 2*order + 7):
        forcing = [0] * (degree + 1)
        verifier["add_focus_forcing"](forcing, terms, levels)
        solution, ell = verifier["focus_homological"](forcing, circle_means(degree))
        assert ell == (gamma if degree == 2*order + 2 else 0), degree
        assert solution == [0] * (degree + 1), degree
        levels.append(solution)


def test_focus_jacobian_first_nonzero_for_each_direction(verifier):
    # On X0=(1-x²)(1-y²)(-y,x), V2=(x²+y²)/2 is an exact first integral.
    # P=x^(2k+1) first forces x^(2k+2) in degree 2k+2. Q gives y^(2k+2).
    # Lower levels of that variation vanish, so L_k is its unit-circle mean.
    circular = [0, 1, 0, -1]
    basis = [("P", 3, 0), ("Q", 0, 5), ("P", 7, 0)]
    jacobian, _ = verifier["nonlinear_focus_jacobian"](circular, circular, basis)
    assert len(jacobian) == len(basis)
    for k, leading in enumerate([Fraction(3, 8), Fraction(5, 16), Fraction(35, 128)]):
        assert [row[k] for row in jacobian[:k]] == [0] * k
        assert jacobian[k][k] == leading
