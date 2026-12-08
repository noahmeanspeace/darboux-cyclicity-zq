"""Exact, read-only verification of the P15B square-center certificate."""

import hashlib
import json
import re
from fractions import Fraction
from math import comb, factorial
from pathlib import Path


# a is the numerator on the y axis, b the numerator on the x axis.
CENTERS = {
    5: ([0, 1, 1, 2], [0, 1, -2, 3]),
    6: ([0, 1, 1, 2, 1], [0, 1, -2, 3, -1]),
}
RANKS = {5: {"full": 9, "payoff": 7}, 6: {"full": 15, "payoff": 13}}
# Ordered parameter coordinates in the two theorems, independent of the payload.
# Each pair lists the (x, y) powers in P, then in Q, as in section 4.
THEOREM_SLICES = {
    (5, "full"): ([(1, 1), (2, 0), (1, 2), (2, 1), (3, 0)],
                  [(0, 2), (1, 1), (0, 3), (1, 2)]),
    (5, "payoff"): ([(1, 1), (2, 0), (1, 2), (2, 1)],
                    [(0, 2), (1, 1), (1, 2)]),
    (6, "full"): ([(1, 1), (2, 0), (1, 2), (2, 1), (3, 0), (1, 3), (2, 2), (3, 1), (4, 0)],
                  [(0, 2), (1, 1), (0, 3), (1, 2), (2, 1), (0, 4)]),
    (6, "payoff"): ([(1, 1), (2, 0), (1, 2), (2, 1), (3, 0), (1, 3), (2, 2), (3, 1)],
                    [(0, 2), (1, 1), (0, 3), (1, 2), (2, 1)]),
}
SX = {(0, 0): 1, (2, 0): -1}
SY = {(0, 0): 1, (0, 2): -1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_number(token):
    raise ValueError(f"noninteger JSON number {token!r}")


def _reject_booleans(value):
    if type(value) is bool:
        raise ValueError("boolean in certificate")
    if isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            _reject_booleans(item)


def _load_certificate(directory):
    name = "cyclicity_cert.json"
    data = (directory / name).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    line = f"{digest}  {name}".encode("ascii")
    manifest = (directory / "SHA256SUMS").read_bytes()
    require(manifest in (line + b"\n", line + b"\r\n"), "SHA256SUMS mismatch")
    result = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                        parse_float=_reject_number, parse_constant=_reject_number)
    _reject_booleans(result)
    return result


def _keys(value, names):
    require(type(value) is dict and set(value) == set(names.split()),
            f"expected object fields {names}")


def _array(value, size, label):
    require(type(value) is list and len(value) == size, f"wrong shape for {label}")
    return value


def _rational(value):
    require(type(value) is str and re.fullmatch(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?", value),
            f"invalid rational {value!r}")
    result = Fraction(value)
    require(str(result) == value, f"noncanonical rational {value!r}")
    return result


def _check_matrix(encoded, expected, label):
    size = len(expected)
    for index, row in enumerate(_array(encoded, size, label)):
        values = [_rational(value) for value in _array(row, size, label + " row")]
        require(values == expected[index], f"{label}: mismatch in row {index + 1}")


# Sparse bivariate polynomials over Z, with zero terms omitted.
def _add(*polys):
    result = {}
    for poly in polys:
        for key, value in poly.items():
            result[key] = result.get(key, 0) + value
    return {key: value for key, value in result.items() if value}


def _multiply(left, right):
    result = {}
    for (i, j), a in left.items():
        for (k, ell), b in right.items():
            key = (i + k, j + ell)
            result[key] = result.get(key, 0) + a * b
    return {key: value for key, value in result.items() if value}


def _partial(poly, axis):
    if axis == 0:
        return {(i - 1, j): i * c for (i, j), c in poly.items() if i}
    return {(i, j - 1): j * c for (i, j), c in poly.items() if j}


def _check_field(f, g, n, jet):
    # Columns of each component's jet are the constant, x, y coefficients.
    actual = tuple(tuple(p.get(key, 0) for key in ((0, 0), (1, 0), (0, 1)))
                   for p in (f, g))
    require(actual == jet, "wrong equilibrium or linear part")
    for axis, component in enumerate((f, g)):
        require(all(i + j <= n for i, j in component), "field exceeds degree bound")
        for side in (-1, 1):
            restriction = {}
            for index, c in component.items():
                power = index[1 - axis]
                restriction[power] = restriction.get(power, 0) + c * side**index[axis]
            require(not any(restriction.values()), "nonzero normal component on an edge")


def _check_center(n, a, b, encoded_factor):
    require((a, b) == CENTERS[n], f"wrong base point for degree {n}")
    f = _multiply(SX, {(0, j): -c for j, c in enumerate(a)})
    g = _multiply(SY, {(i, 0): c for i, c in enumerate(b)})
    _check_field(f, g, n, ((0, 0, -1), (0, 1, 0)))
    require(max(i + j for i, j in f.keys() | g.keys()) == n, "wrong actual degree")

    # A common irreducible factor would divide S(x) and b(x), or a(y)
    # and S(y): nonconstant polynomials in different variables are coprime.
    for numerator in (a, b):
        for side in (-1, 1):
            require(sum(c * side**k for k, c in enumerate(numerator)) != 0,
                    "base components have a common line factor")

    factor = {}
    for term in _array(encoded_factor, 4, "inverse integrating factor"):
        i, j, c = _array(term, 3, "factor monomial")
        require(all(type(v) is int for v in term) and i >= 0 and j >= 0 and c != 0,
                "invalid factor monomial")
        require((i, j) not in factor, "repeated factor monomial")
        factor[i, j] = c
    require(factor == _multiply(SX, SY), "wrong inverse integrating factor")
    # V=(1-x²)(1-y²)>0 inside the square. Closedness of (g dx-f dy)/V
    # gives a local primitive H; the checked jet and V(0)=1 give Hess H=I.
    divergence = _add(_partial(f, 0), _partial(g, 1))
    along_field = _add(_multiply(f, _partial(factor, 0)), _multiply(g, _partial(factor, 1)))
    require(along_field == _multiply(factor, divergence), "inverse factor identity failed")


def _read_basis(encoded_basis, n, space, rank):
    basis = []
    for entry in _array(encoded_basis, rank, "basis"):
        component, i, j = _array(entry, 3, "basis monomial")
        require(component in ("P", "Q") and type(i) is int and type(j) is int
                and min(i, j) >= 0 and 2 <= i + j <= n - 2, "illegal basis monomial")
        direction = (component, i, j)
        if space == "payoff":
            require(direction not in (("P", n - 2, 0), ("Q", 0, n - 2)),
                    "payoff degree restriction violated")
        monomial = {(i, j): 1}
        f = _multiply(SX, monomial) if component == "P" else {}
        g = _multiply(SY, monomial) if component == "Q" else {}
        _check_field(f, g, n, ((0, 0, 0), (0, 0, 0)))
        basis.append(direction)
    require(len(set(basis)) == rank, "duplicate basis direction")
    expected = [(component, i, j)
                for component, powers in zip(("P", "Q"), THEOREM_SLICES[n, space])
                for i, j in powers]
    require(basis == expected, "basis differs from the ordered theorem slice")
    return basis


def _axis_terms(numerator, degree, order):
    """Directly revert u=t sqrt(2U(t)/t²), where U'=numerator/(1-t²)."""
    # T'(u) through 'order' needs T(u) through order+1. Get the derivative
    # of U by multiplying its defining equation by 1-t² coefficientwise.
    last = order + 1
    derivative = []
    for k in range(last + 1):
        ck = numerator[k] if k < len(numerator) else 0
        derivative.append(ck + (derivative[k - 2] if k >= 2 else 0))
    require(derivative[:2] == [0, 1], "potential has wrong quadratic part")
    sqrt_series = [Fraction(1)]
    for k in range(1, last):
        target = Fraction(2 * derivative[k + 1], k + 2)
        cross = sum(sqrt_series[j] * sqrt_series[k - j] for j in range(1, k))
        sqrt_series.append((target - cross) / 2)

    # powers[m][k] = [u^k]T^m. For m>=2 it involves only earlier
    # coefficients of T. At order k, setting (t sqrt(...))(T)=u then
    # determines [u^k]T with coefficient one, without Lagrange inversion.
    powers = [[Fraction(0)] * (last + 1) for _ in range(last + 1)]
    powers[0][0] = powers[1][1] = Fraction(1)
    inverse = powers[1]
    for k in range(2, last + 1):
        for m in range(2, k + 1):
            powers[m][k] = sum(inverse[j] * powers[m - 1][k - j]
                               for j in range(1, k - m + 2))
        inverse[k] = -sum(sqrt_series[m - 1] * powers[m][k] for m in range(2, k + 1))

    # (1-T²)D=T'. Along the circle, the two axis factors are u T^p
    # and T^p D. Odd exponents integrate to zero on the full circle.
    density = []
    for k in range(order + 1):
        value = (k + 1) * inverse[k + 1]
        density.append(value + sum(powers[2][j] * density[k - j] for j in range(2, k + 1)))
    coordinate_terms, differential_terms = [], []
    for p in range(degree + 1):
        power = powers[p]
        coordinate_terms.append([0] + [power[k - 1] for k in range(2, order + 1, 2)])
        differential_terms.append([sum(power[j] * density[k - j] for j in range(k + 1))
                                   for k in range(0, order + 1, 2)])
    return coordinate_terms, differential_terms


def _boundary_matrix(horizontal, vertical, basis, rank):
    """c_k multiplies rho^(2k+2) in the first energy displacement / pi."""
    x_coord, x_diff = horizontal
    y_coord, y_diff = vertical
    rows = []
    for k in range(rank + 1):
        total = k + 1
        # Integral of cos^(2p) sin^(2q) divided by pi, q=total-p.
        moments = [Fraction(2 * factorial(2*p) * factorial(2*(total-p)),
                            4**total * factorial(p) * factorial(total-p) * factorial(total))
                   for p in range(total + 1)]
        row = []
        for component, i, j in basis:
            # P dy/S(y) - Q dx/S(x), with dv=u dtheta and -du=v dtheta.
            left, right = (x_coord[i], y_diff[j]) if component == "P" else (x_diff[i], y_coord[j])
            row.append(sum(left[p] * right[total-p] * moment for p, moment in enumerate(moments)))
        rows.append(row)
    require(not any(rows[0]), "nonzero c0 in the fixed-linear family")
    return rows[1:]


def _prefix_determinant(matrix):
    """Keep the rows in amplitude order. A pivot in row k certifies rank k+1 of its prefix."""
    require(all(type(x) in (int, Fraction) for row in matrix for x in row),
            "determinant requires exact integer or rational entries")
    work = [[Fraction(x) for x in row] for row in matrix]
    r = len(work)
    det = Fraction(1)
    for k in range(r):
        col = next((j for j in range(k, r) if work[k][j]), None)
        require(col is not None, f"dependent prefix ending at c{k + 1}")
        if col != k:
            for row in work:
                row[k], row[col] = row[col], row[k]
            det = -det
        pivot = work[k][k]
        det *= pivot
        for i in range(k + 1, r):
            multiplier = work[i][k] / pivot
            work[i][k] = 0
            for j in range(k + 1, r):
                work[i][j] -= multiplier * work[k][j]
    return det


def _root_product(rank):
    result = [1]
    for root in range(1, rank):
        shifted = [0, *result]
        for k, coefficient in enumerate(result):
            shifted[k] -= root * coefficient
        result = shifted
    return result


def focus_terms(a, b, basis):
    """Expand the nonlinear part in (component, x-power, y-power, coefficient)."""
    base = []
    for j, coefficient in enumerate(a):
        if j > 1 and coefficient:
            base.append((0, 0, j, -coefficient))
        if coefficient:
            base.append((0, 2, j, coefficient))
    for i, coefficient in enumerate(b):
        if i > 1 and coefficient:
            base.append((1, i, 0, coefficient))
        if coefficient:
            base.append((1, i, 2, -coefficient))
    directions = []
    for component, i, j in basis:
        if component == "P":
            directions.append([(0, i, j, 1), (0, i+2, j, -1)])
        else:
            directions.append([(1, i, j, 1), (1, i, j+2, -1)])
    return base, directions


def add_focus_forcing(result, terms, levels):
    """Accumulate X_d dot grad(V_{m-d+1}) in homogeneous degree m."""
    m = len(result) - 1
    for component, i, j, weight in terms:
        previous_degree = m + 1 - i - j
        if previous_degree < 2:
            continue
        for k, value in enumerate(levels[previous_degree]):
            if component == 0:
                power, x_index = k, i + k - 1
            else:
                power, x_index = previous_degree - k, i + k
            if value and power:
                result[x_index] += weight * power * value


def focus_homological(forcing, moments):
    """Solve rotation(V_m) = L*(x*x+y*y)^(m/2) - forcing; V_m[0]=0 if m even."""
    m = len(forcing)-1
    ell = sum(v*c for v, c in zip(forcing, moments))
    target = [-v for v in forcing]
    if m % 2 == 0:
        for k in range(m//2+1):
            target[2*k] += ell*comb(m//2, k)
    solution = [0]*(m+1)
    # Rows with even x exponent fix the odd x powers, starting from row zero.
    for i in range(0, m, 2):
        previous = solution[i-1] if i else 0
        solution[i+1] = Fraction((m-i+1)*previous-target[i], i+1)
    if m % 2:
        # Rows with odd x exponent fix the even powers from the other end.
        for i in range(m, 0, -2):
            following = solution[i+1] if i < m else 0
            solution[i-1] = Fraction(target[i]+(i+1)*following, m-i+1)
    else:
        for i in range(1, m, 2):
            solution[i+1] = Fraction((m-i+1)*solution[i-1]-target[i], i+1)
        require(solution[m-1] == target[m], "inconsistent rotation equation")
    return solution, ell


def nonlinear_focus_jacobian(a, b, basis):
    """Evaluate the polynomial focus map F and its Jacobian at the base over Q."""
    r = len(basis)
    base, directions = focus_terms(a, b, basis)
    levels = [[None, None, [Fraction(1, 2), 0, Fraction(1, 2)]]]
    levels.extend([None, None, [0, 0, 0]] for _ in basis)
    jacobian = []
    field_norm = sum(abs(t[3]) for t in base) + sum(len(terms) for terms in directions)
    # Joint coefficient l1 bound in (x,y,parameters) for all V and focus rows.
    norm_bound = 1
    for m in range(3, 2*r+3):
        moments = [Fraction(0)]*(m+1)
        if m % 2 == 0:
            d = m//2
            for k in range(d+1):
                moments[2*k] = Fraction(factorial(2*k)*factorial(m-2*k),
                                        4**d*factorial(k)*factorial(d-k)*factorial(d))
        row = []
        for col, levels_col in enumerate(levels):
            forcing = [0]*(m+1)
            add_focus_forcing(forcing, base, levels_col)
            if col:
                add_focus_forcing(forcing, directions[col-1], levels[0])
            solution, ell = focus_homological(forcing, moments)
            levels_col.append(solution)
            row.append(ell)
        require(row[0] == 0, "nonzero focus value at the putative center")
        if m % 2 == 0:
            jacobian.append(row[1:])
        norm_bound *= field_norm*m*(1+2**(m//2))*(m+1)*(m+2)**(m+1)
    return jacobian, norm_bound


def verify_focus_witness(a, b, basis, melnikov_det, data):
    """Certify isolated real algebraic parameters by rational contraction bounds."""
    r = len(basis)
    _keys(data, "det jacobian box_exponent target_exponent target_indices")
    require(type(data["box_exponent"]) is int and data["box_exponent"] == 32768
                  and type(data["target_exponent"]) is int and data["target_exponent"] == 65536,
                  "weak focus isolator or target changed")
    indices = data["target_indices"]
    require(isinstance(indices, list) and all(type(j) is int for j in indices)
                  and indices == [r-1, r], "weak focus orders")
    jacobian, norm_bound = nonlinear_focus_jacobian(a, b, basis)
    _check_matrix(data["jacobian"], jacobian, "nonlinear focus Jacobian")
    det = _prefix_determinant(jacobian)
    require(det and det == melnikov_det / 2**r and det == _rational(data["det"]),
                  "nonlinear focus determinant mismatch")
    entry_bound = max(Fraction(1), max(abs(x) for row in jacobian for x in row))
    # Cofactor expansion bounds the infinity operator norm of the inverse.
    inverse_bound = factorial(r)*entry_bound**(r-1)/abs(det)
    delta = Fraction(1, 1 << data["box_exponent"])
    tau = Fraction(1, 1 << data["target_exponent"])
    degree_bound = 2*r
    require(inverse_bound*degree_bound*(degree_bound-1)*norm_bound*delta <= Fraction(1, 2),
                  "weak focus contraction is not certified")
    require(inverse_bound*tau <= delta/4 and r*delta < Fraction(1, 2),
                  "weak focus target or top-degree margin is too large")


def _check_witness(n, a, b, witness, seen, horizontal, vertical):
    _keys(witness, "space r basis matrix det last_direction root_polynomial weak_focus")
    space = witness["space"]
    require(space in RANKS[n] and space not in seen, "unknown or repeated witness space")
    r = RANKS[n][space]
    require(witness["r"] == r, f"wrong rank threshold for {n}/{space}")
    basis = _read_basis(witness["basis"], n, space, r)
    matrix = _boundary_matrix(horizontal, vertical, basis, r)
    _check_matrix(witness["matrix"], matrix, f"{n}/{space} boundary integral")
    det = _prefix_determinant(matrix)
    require(det == _rational(witness["det"]), f"wrong determinant for {n}/{space}")
    direction = [_rational(v) for v in _array(witness["last_direction"], r, "last direction")]
    for k, row in enumerate(matrix):
        require(sum(c * d for c, d in zip(row, direction)) == int(k == r - 1),
                f"{n}/{space}: wrong last direction at c{k + 1}")
    roots = [_rational(v) for v in _array(witness["root_polynomial"], r, "root polynomial")]
    require(roots == _root_product(r), f"wrong root polynomial for {n}/{space}")
    verify_focus_witness(a, b, basis, det, witness["weak_focus"])
    seen.add(space)


def verify_directory(directory):
    """Read only SHA256SUMS and cyclicity_cert.json; raise on any failed check."""
    certificate = _load_certificate(Path(directory))
    _keys(certificate, "format family cases")
    require(certificate["format"] == "P15B-A-v1" and certificate["family"] == "square-fixed-linear",
            "wrong certificate format or family")
    seen_cases = set()
    for case in _array(certificate["cases"], len(CENTERS), "cases"):
        _keys(case, "n a b inverse_integrating_factor witnesses")
        n, a, b = case["n"], case["a"], case["b"]
        require(n in CENTERS and n not in seen_cases, "unknown or repeated base degree")
        _check_center(n, a, b, case["inverse_integrating_factor"])
        order = 2 * max(RANKS[n].values()) + 2
        horizontal = _axis_terms(b, n - 2, order)
        vertical = _axis_terms(a, n - 2, order)
        seen_spaces = set()
        for witness in _array(case["witnesses"], len(RANKS[n]), "witnesses"):
            _check_witness(n, a, b, witness, seen_spaces, horizontal, vertical)
        seen_cases.add(n)


def main():
    verify_directory(Path(__file__).resolve().parent / "certificates")
    print("VERIFIED: PASS")


if __name__ == "__main__":
    main()
