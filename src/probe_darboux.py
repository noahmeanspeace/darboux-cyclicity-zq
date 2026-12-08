"""Stage B. Exact first variations at two separable invariant-square centers.

Run with the project interpreter: src/probe_darboux.py [--rows 18] [--matrix] [--cross-check]
Requires SymPy for exact matrix algebra. Prints to stdout only.

Put S(t)=1-t^2, V=S(x)S(y), X0=(-S(x)a(y),S(y)b(x)).
The arrays below give ascending coefficients of a,b. On (-1,1)^2,
H=U(x)+W(y), U'=b/S, W'=a/S, U(0)=W(0)=0, and X0=V*(-H_y,H_x).
Thus 1/V is regular and positive there. Partial fractions make exp(H)
a polynomial exponential times rational powers of the four line factors.
D^2 H(0)=I, so the origin has a local annulus of counterclockwise ovals.

Y=(S(x)P,S(y)Q) runs through the entire square-tangent space with fixed
1-jet and degree <=n: divisibility by each pair of lines forces these
factors, and P,Q have just the monomials of total degree 2 through n-2.
The payoff restriction deletes P[x^(n-2)] and Q[y^(n-2)]; both bases
satisfy it. An optional linear column P=x varies the trace by one.

On y=0, x>0 take rho=sqrt(2H), and let s=rho^2. At fixed starting rho,
the first variation of the energy after one return is
 integral (P dy/S(y) - Q dx/S(x)) = integral (P_x/S(y)+Q_y/S(x)) dx dy
over the boundary and interior, respectively, of the local oval H=s/2.
Indeed dH/dt=epsilon*dH(Y), and along X0, (dx,dy)=V*(-H_y,H_x)dt.
The variation in endpoint time contributes zero to energy at epsilon=0.
Divide by pi and expand as sum_{k>=0} c_k s^(k+1). The radial first
variation divided by pi is then sum c_k rho^(2k+1). c_0 is the trace.

u=x sqrt(2U(x)/x^2), v=y sqrt(2W(y)/y^2) are analytic, orientation-
preserving near 0; the oval becomes the disk boundary of radius rho.
For u=t sqrt(B(t)) and inverse t=T(u), let f(t)=t^p/(1-t^2)^w.
The coefficient [u^m] f(T(u))T'(u) is [t^m] f(t) B(t)^(-(m+1)/2)
by changing variable in the residue of f(T(u))T'(u)du/u^(m+1).
Only even m survive disk integration, and both axes separate.
"""

import argparse
from fractions import Fraction
from math import factorial

import sympy as sp


CENTERS = {
    5: ((0, 1, 1, 2), (0, 1, -2, 3)),
    6: ((0, 1, 1, 2, 1), (0, 1, -2, 3, -1)),
}
TRACE = ("P", 1, 0)


def fixed_directions(degree):
    return [(component, i, total - i)
            for component in ("P", "Q")
            for total in range(2, degree - 1)
            for i in range(total + 1)]


def axis_weights(numerator, max_power, rows):
    """Even coefficients of t^p/(1-t^2)^w dt/du for one Morse coordinate."""
    if numerator[:2] != (0, 1):
        raise ValueError("the potential must have quadratic term t^2/2")
    # [t^k]B = 2/(k+2) [t^(k+1)] numerator/(1-t^2).
    base = []
    for k in range(2 * rows + 1):
        derivative = sum(numerator[i] for i in range((k + 1) % 2,
                                                     min(k + 2, len(numerator)), 2))
        base.append(Fraction(2 * derivative, k + 2))

    weights = {(p, w): [] for p in range(max_power + 1) for w in (0, 1)}
    for even in range(0, 2 * rows + 1, 2):
        exponent = Fraction(-even - 1, 2)
        # B F' = exponent F B' recursively determines F=B^exponent.
        power = [Fraction(1)]
        for j in range(1, even + 1):
            power.append(sum(((exponent + 1) * k - j) * base[k] * power[j - k]
                             for k in range(1, j + 1)) / j)
        for p in range(max_power + 1):
            j = even - p
            weights[p, 0].append(power[j] if j >= 0 else 0)
            weights[p, 1].append(sum(power[d] for d in range(j, -1, -2)))
    return weights


def disk_moment(k, ell):
    """Integral of u^(2k) v^(2ell) over the unit disk, divided by pi."""
    return Fraction(factorial(2*k) * factorial(2*ell),
                    4**(k+ell) * factorial(k) * factorial(ell) * factorial(k+ell+1))


def melnikov_matrix(a, b, directions, rows):
    degree = max(i + j for _, i, j in directions)
    x = axis_weights(b, degree, rows)
    y = axis_weights(a, degree, rows)
    moments = [[disk_moment(k, total-k) for k in range(total+1)]
               for total in range(rows+1)]
    columns = []
    for component, i, j in directions:
        if (component == "P" and i == 0) or (component == "Q" and j == 0):
            columns.append([0] * (rows + 1))
            continue
        if component == "P":
            multiplier, horizontal, vertical = i, x[i-1, 0], y[j, 1]
        else:
            multiplier, horizontal, vertical = j, x[i, 1], y[j-1, 0]
        column = [multiplier * sum(horizontal[k] * vertical[total-k] * weight
                                   for k, weight in enumerate(moments[total]))
                  for total in range(rows+1)]
        columns.append(column)
    return sp.Matrix(columns).T


def check_center(degree, a, b):
    x, y = sp.symbols("x y")
    sx, sy = 1 - x*x, 1 - y*y
    a_y = sum(value * y**i for i, value in enumerate(a))
    b_x = sum(value * x**i for i, value in enumerate(b))
    f, g = -sx * a_y, sy * b_x
    assert max(sp.Poly(z, x, y).total_degree() for z in (f, g)) == degree
    assert sp.Poly(f, x, y).gcd(sp.Poly(g, x, y)).total_degree() == 0
    assert sp.Matrix([f, g]).jacobian((x, y)).subs({x: 0, y: 0}) == sp.Matrix([[0,-1],[1,0]])
    assert sp.cancel(sp.diff(f/(sx*sy), x) + sp.diff(g/(sx*sy), y)) == 0


def check_controls(matrix, directions):
    column = {key: matrix[:, j] for j, key in enumerate(directions)}
    assert column[TRACE][0] == 1
    assert all(column[key][0] == 0 for key in directions if key != TRACE)
    for component, i, j in directions:
        if (component == "P" and i == 0) or (component == "Q" and j == 0):
            assert column[component, i, j].is_zero_matrix
    # The leading integral of 3x^2 (or 3y^2) on a disk is 3*pi*rho^4/4.
    for key in (("P", 3, 0), ("Q", 0, 3)):
        assert column[key][1] == sp.Rational(3, 4)
    if ("Q", 3, 1) in column:
        # K=x^2 y gives Y=V*(-K_y,K_x): mixed, center-preserving for all eps.
        assert (-column["P", 2, 0] + column["P", 2, 2]
                + 2*column["Q", 1, 1] - 2*column["Q", 3, 1]).is_zero_matrix


def check_circular_reference():
    # Here H=(x^2+y^2)/2 exactly. Direct polar integration of the one-form
    # uses angular means of cos^(2p) sin^(2q), independent of disk_moment.
    circular = (0, 1, 0, -1)
    directions = [TRACE, *fixed_directions(6)]
    rows = 7
    matrix = melnikov_matrix(circular, circular, directions, rows)
    for col, (component, i, j) in enumerate(directions):
        for k in range(rows + 1):
            # dy=rho*cos(theta)dtheta; -dx=rho*sin(theta)dtheta.
            # Expand the corresponding geometric denominator on the circle.
            extra = 2*k + 2 - (i + j + 1)
            expected = 0
            if extra >= 0 and extra % 2 == 0:
                powers = (i+1, j+extra) if component == "P" else (i+extra, j+1)
                if all(p % 2 == 0 for p in powers):
                    p, q = (power//2 for power in powers)
                    expected = Fraction(2 * factorial(2*p) * factorial(2*q),
                                        4**(p+q) * factorial(p) * factorial(q) * factorial(p+q))
            assert matrix[k, col] == expected, (directions[col], k, expected)


def boundary_axis(numerator, max_power, rows):
    """Revert sqrt(2U) directly in a SymPy polynomial ring for the line integral."""
    from sympy.polys.rings import ring
    from sympy.polys.ring_series import (
        rs_integrate, rs_mul, rs_nth_root, rs_series_inversion, rs_series_reversion,
    )

    polynomials, t, u = ring("t,u", sp.QQ)
    prec = 2*rows + 3
    num = sum(c * t**i for i, c in enumerate(numerator))
    reciprocal = rs_series_inversion(1 - t*t, t, prec + 2)
    twice_potential = 2 * rs_integrate(rs_mul(num, reciprocal, t, prec + 2), t)
    coordinate = t * rs_nth_root(twice_potential.exquo(t*t), 2, t, prec)
    inverse = rs_series_reversion(coordinate, t, prec + 1, u)
    denominator = 1 - rs_mul(inverse, inverse, u, prec)
    density = rs_mul(inverse.diff(u), rs_series_inversion(denominator, u, prec), u, prec)
    power = polynomials.one
    terms = {}
    for i in range(max_power + 1):
        # u*T(u)^i and T(u)^i*T'(u)/S(T(u)), sampled at even powers.
        for key, polynomial in ((False, u*power), (True, rs_mul(power, density, u, prec))):
            terms[i, key] = [polynomial.get((0, 2*k), 0) for k in range(rows+2)]
        power = rs_mul(power, inverse, u, prec)
    return terms


def check_boundary(matrix, a, b, directions):
    # Integrate the original one-form using u=rho*cos(theta), v=rho*sin(theta).
    # In the P term dv=u dtheta, and in the Q term -du=v dtheta.
    rows = matrix.rows - 1
    degree = max(i+j for _, i, j in directions)
    horizontal = boundary_axis(b, degree, rows)
    vertical = boundary_axis(a, degree, rows)
    for k in range(rows + 1):
        total = k + 1
        angular = [sp.Rational(2 * factorial(2*p) * factorial(2*(total-p)),
                               4**total * factorial(p) * factorial(total-p) * factorial(total))
                   for p in range(total + 1)]
        for col, (component, i, j) in enumerate(directions):
            left = horizontal[i, component == "Q"]
            right = vertical[j, component == "P"]
            direct = sum(weight * left[p] * right[total-p] for p, weight in enumerate(angular))
            assert direct == matrix[k, col], (directions[col], k, direct, matrix[k, col])
    print(f"  boundary integral matched all {matrix.rows} x {matrix.cols} coefficients")


def label(direction):
    component, i, j = direction
    return f"{component}[{i},{j}]"


def density_rank(directions):
    """Rank before integration of (1-x^2)*P_x + (1-y^2)*Q_y."""
    x, y = sp.symbols("x y")
    columns = []
    for component, i, j in directions:
        monomial = x**i * y**j
        var = x if component == "P" else y
        density = sp.Poly((1-var**2)*sp.diff(monomial, var), x, y)
        columns.append(density.as_dict())
    powers = sorted(set().union(*columns))
    return sp.Matrix([[col.get(power, 0) for col in columns] for power in powers]).rank()


def report(matrix, directions, indices, name, show_matrix):
    fixed = matrix[1:, indices]
    pivot_rows = fixed.T.to_DM().rref()[1]
    ranks = [sum(index <= k for index in pivot_rows) for k in range(fixed.rows)]
    print(f"  {name} ({fixed.cols} fixed-linear columns)")
    ceiling = density_rank([directions[j] for j in indices])
    assert ranks[-1] <= ceiling
    print("    fixed-linear density rank (first-variation ceiling):", ceiling)
    print("    rank(c1..ck):", *ranks)
    # The trace column has c0=1 and every fixed-linear column has c0=0.
    print("    with trace, rank(c0..ck), k=0 onward:", 1, *(r + 1 for r in ranks))
    if fixed.rows >= 7 and ranks[6] == 7:
        first_seven = fixed[:7, :]
        pivots = first_seven.to_DM().rref()[1]
        det = first_seven[:, list(pivots)].det(method="domain-ge")
        assert det != 0
        print("    c1..c7 minor columns:", *(label(directions[indices[j]]) for j in pivots))
        print("    c1..c7 determinant:", det)
    if show_matrix:
        print("    row", *(label(directions[j]) for j in [0, *indices]))
        for k in range(matrix.rows):
            print(f"    c{k}", *(matrix[k, j] for j in [0, *indices]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=18, metavar="K",
                        help="number of consecutive fixed-linear rows, c1 through cK (default 18)")
    parser.add_argument("--matrix", action="store_true", help="also print raw rational coefficients")
    parser.add_argument("--cross-check", action="store_true",
                        help="recompute every coefficient from the boundary one-form")
    args = parser.parse_args()
    if not 1 <= args.rows <= 24:
        parser.error("--rows must be between 1 and 24 for this low-cost probe")
    check_circular_reference()
    print("Stage B | Q arithmetic | SymPy", sp.__version__)
    print("rho=sqrt(2H); radial first variation / pi = sum c_k rho^(2k+1)")
    for degree, (a, b) in CENTERS.items():
        check_center(degree, a, b)
        directions = [TRACE, *fixed_directions(degree)]
        full = list(range(1, len(directions)))
        deleted = {("P", degree-2, 0), ("Q", 0, degree-2)}
        payoff = [j for j in full if directions[j] not in deleted]
        matrix = melnikov_matrix(a, b, directions, args.rows)
        check_controls(matrix, directions)
        print(f"n={degree}, a={a}, b={b} (ascending coefficients)")
        if args.cross_check:
            check_boundary(matrix, a, b, directions)
        report(matrix, directions, full, "all", args.matrix)
        report(matrix, directions, payoff, "payoff-restricted", args.matrix)
    print("Controls passed: circular polar integral, primitive degrees, integrating factor,")
    print("trace, cubic leading terms, separable zero columns, mixed Hamiltonian (n=6).")


if __name__ == "__main__":
    main()
