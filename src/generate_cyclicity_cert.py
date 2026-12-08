"""Generate P15B-A-v1 from exact area moments and a Cartesian focus recurrence."""

import hashlib
import json
from fractions import Fraction
from functools import cache
from math import comb
from pathlib import Path

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from probe_darboux import CENTERS, fixed_directions, melnikov_matrix


RANKS = {5: {"full": 9, "payoff": 7}, 6: {"full": 15, "payoff": 13}}
CERTIFICATE_DIR = Path(__file__).resolve().parents[1] / "certificates"


def fraction_text(value):
    return str(Fraction(value))


@cache
def homological_inverse(m):
    """Invert D V_m - ell_m (x^2+y^2)^(m/2), augmented at even degree."""
    even = m % 2 == 0
    size = m + 2 if even else m + 1
    rows = [[0] * size for _ in range(size)]
    # Column i represents x^i y^(m-i); D = -y d/dx + x d/dy.
    for i in range(m + 1):
        if i:
            rows[i - 1][i] = -i
        if i < m:
            rows[i + 1][i] = m - i
    if even:
        for j in range(m // 2 + 1):
            rows[2*j][-1] = -comb(m // 2, j)
        rows[-1][0] = 1  # coefficient of y^m in V_m is zero
    return DomainMatrix.from_list(rows, sp.QQ).inv()


def field_terms(components, x, y):
    """List nonlinear field monomials as (derivative axis, x power, y power, coefficient)."""
    terms = []
    for axis, component in enumerate(components):
        for (p, q), coefficient in sp.Poly(component, x, y, domain=sp.ZZ).terms():
            if coefficient:
                if p + q < 2:
                    raise ValueError("Expected a field with zero constant and linear terms")
                terms.append((axis, p, q, int(coefficient)))
    return terms


def subtract_transport(rhs, layers, m, terms, parameter=None):
    """Accumulate -X_0 V (all columns) or -Y_j V(0) (only column j)."""
    for axis, p, q, coefficient in terms:
        k = m + 1 - p - q  # field times gradient of V_k has degree m
        if k < 2:
            continue
        for i, row in enumerate(layers[k]):
            factor = coefficient * (i if axis == 0 else k - i)
            if factor == 0:
                continue
            target = rhs[p + i - int(axis == 0)]
            if parameter is None:
                for j, value in enumerate(row):
                    target[j] -= factor * value
            else:
                target[parameter] -= factor * row[0]


def focus_jacobian(a, b, basis):
    """Rows are d ell_(2k+2) at the center, k=1,...,r; columns follow basis."""
    x, y = sp.symbols("x y")
    sx, sy = 1 - x**2, 1 - y**2
    a_y = sum(c * y**i for i, c in enumerate(a))
    b_x = sum(c * x**i for i, c in enumerate(b))
    nonlinear = field_terms((-sx * a_y + y, sy * b_x - x), x, y)
    perturbations = []
    for component, i, j in basis:
        monomial = x**i * y**j
        field = (sx * monomial, 0) if component == "P" else (0, sy * monomial)
        perturbations.append(field_terms(field, x, y))

    # Column zero stores the center value; column j stores its j-th parameter derivative.
    r = len(basis)
    quadratic = [[sp.QQ.zero] * (r + 1) for _ in range(3)]
    quadratic[0][0] = quadratic[2][0] = sp.QQ(1, 2)
    layers = {2: quadratic}
    jacobian = []
    for m in range(3, 2*r + 3):
        rhs = [[sp.QQ.zero] * (r + 1) for _ in range(m + 1)]
        subtract_transport(rhs, layers, m, nonlinear)
        for j, terms in enumerate(perturbations, start=1):
            subtract_transport(rhs, layers, m, terms, j)
        if m % 2 == 0:
            rhs.append([sp.QQ.zero] * (r + 1))  # same gauge for center and derivatives
        solution = (homological_inverse(m) * DomainMatrix.from_list(rhs, sp.QQ)).to_list()
        layers[m] = solution[:m + 1]
        if m % 2 == 0:
            focus = solution[-1]
            if focus[0] or any(layers[m][0]):
                raise ArithmeticError(f"Nonzero center focus or gauge at degree {m}")
            jacobian.append(focus[1:])
    return DomainMatrix.from_list(jacobian, sp.QQ).to_Matrix()


def make_witness(space, rank, directions, area, indices, a, b):
    # Row zero is c_0 (trace). Each witness selects pivots on its own c_1,...,c_r.
    candidates = area[1:rank + 1, indices]
    pivots = candidates.to_DM().rref()[1]
    if len(pivots) != rank:
        raise ValueError(f"{space}: expected rank {rank}, found {len(pivots)}")
    basis = [directions[indices[pivot]] for pivot in pivots]
    matrix = candidates[:, list(pivots)]
    determinant = Fraction(matrix.det(method="domain-ge"))
    if determinant == 0:
        raise ArithmeticError("Singular pivot minor")
    target = sp.zeros(rank, 1)
    target[-1, 0] = 1
    last_direction = matrix.LUsolve(target)
    if matrix * last_direction != target:
        raise ArithmeticError("Incorrect final direction")

    jacobian = focus_jacobian(a, b, basis)
    focus_det = Fraction(jacobian.det(method="domain-ge"))
    if focus_det != determinant / 2**rank:
        raise ArithmeticError(f"{space}, r={rank}: inconsistent focus and area determinants")

    s = sp.Symbol("s")
    polynomial = sp.Poly(sp.prod(s - j for j in range(1, rank)), s)
    return {
        "space": space,
        "r": rank,
        "basis": basis,
        "matrix": [[fraction_text(entry) for entry in row] for row in matrix.tolist()],
        "det": str(determinant),
        "last_direction": [fraction_text(entry) for entry in last_direction],
        "root_polynomial": [fraction_text(polynomial.nth(k)) for k in range(rank)],
        "weak_focus": {
            "det": str(focus_det),
            "jacobian": [[fraction_text(entry) for entry in row] for row in jacobian.tolist()],
            "box_exponent": 32768,
            "target_exponent": 65536,
            "target_indices": [rank - 1, rank],
        },
    }


def make_case(degree):
    a, b = CENTERS[degree]
    directions = fixed_directions(degree)
    ranks = RANKS[degree]
    area = melnikov_matrix(a, b, directions, max(ranks.values()))
    if any(area[0, :]):
        raise ArithmeticError("A fixed-linear direction varies the trace")
    excluded = {("P", degree - 2, 0), ("Q", 0, degree - 2)}
    indices = {
        "full": list(range(len(directions))),
        "payoff": [j for j, direction in enumerate(directions) if direction not in excluded],
    }
    return {
        "n": degree,
        "a": a,
        "b": b,
        "inverse_integrating_factor": [[0, 0, 1], [2, 0, -1], [0, 2, -1], [2, 2, 1]],
        "witnesses": [make_witness(space, rank, directions, area, indices[space], a, b)
                      for space, rank in ranks.items()],
    }


def main():
    certificate = {
        "format": "P15B-A-v1",
        "family": "square-fixed-linear",
        "cases": [make_case(degree) for degree in RANKS],
    }
    payload = (json.dumps(certificate, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    path = CERTIFICATE_DIR / "cyclicity_cert.json"
    path.write_bytes(payload)
    (CERTIFICATE_DIR / "SHA256SUMS").write_bytes(f"{digest}  {path.name}\n".encode("ascii"))

    for case in certificate["cases"]:
        for witness in case["witnesses"]:
            det = Fraction(witness["det"])
            basis = " ".join(f"{c}[{i},{j}]" for c, i, j in witness["basis"])
            print(f"n={case['n']} {witness['space']} r={witness['r']} basis={basis}")
            print(f"  det sign={'+' if det > 0 else '-'}, decimal digits "
                  f"(|num|, den)=({len(str(abs(det.numerator)))}, {len(str(det.denominator))})")
    print(f"{digest}  {path.name}")


if __name__ == "__main__":
    main()
