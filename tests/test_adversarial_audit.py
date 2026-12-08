"""Stage D counterexamples, independent normalization and isolator checks."""

import hashlib
import json
import runpy
from fractions import Fraction
from math import factorial
from pathlib import Path

import pytest
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "certificates" / "cyclicity_cert.json"


def rehash_payload(directory, data):
    (directory / CERT.name).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (directory / "SHA256SUMS").write_bytes(f"{digest}  {CERT.name}\n".encode("ascii"))


def test_alternate_full_rank_slice(verifier, tmp_path, monkeypatch):
    # The original CLI accepted this document including both new determinants,
    # its new last direction and a valid contraction on a different subspace.
    doc = json.loads(CERT.read_bytes())
    case = doc["cases"][0]
    old = case["witnesses"][0]
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    gen = runpy.run_path(str(ROOT / "src" / "generate_cyclicity_cert.py"))
    directions = gen["fixed_directions"](5)
    directions.remove(("P", 1, 1))
    rank = old["r"]
    a, b = tuple(case["a"]), tuple(case["b"])
    area = gen["melnikov_matrix"](a, b, directions, rank)
    new = gen["make_witness"]("full", rank, directions, area, list(range(len(directions))), a, b)
    assert set(new["basis"]) - set(map(tuple, old["basis"])) == {("Q", 2, 1)}
    assert Fraction(new["det"]) != 0
    verifier["verify_focus_witness"](a, b, new["basis"], Fraction(new["det"]), new["weak_focus"])
    case["witnesses"][0] = new
    rehash_payload(tmp_path, json.dumps(doc).encode())
    with pytest.raises(ValueError, match="ordered theorem slice"):
        verifier["verify_directory"](tmp_path)


def test_determinant_near_singular_integer_input(verifier):
    det = verifier["_prefix_determinant"]
    n = 2**54
    matrix = [[n, n-1], [n+1, n]]
    for rows, expected in [(matrix, 1), (matrix[::-1], -1), ([[0, n], [1, n+1]], -n)]:
        value = det(rows)
        assert type(value) is Fraction and value == expected
    for singular in ([[n, n-1], [3*n, 3*(n-1)]], [[49, 49], [1, 1]]):
        with pytest.raises(ValueError, match="dependent prefix"):
            det(singular)
    with pytest.raises(ValueError, match="exact"):
        det([[1.0]])


@pytest.mark.parametrize("replacement,reason", [
    (b'"n": 0, "n": 5', "duplicate JSON key"),
    (b'"n": 5.00000000000000000000000000000000000001', "noninteger JSON number"),
    (b'"n": 5e0', "noninteger JSON number"),
    (b'"n": NaN', "noninteger JSON number"),
])
def test_ambiguous_json_with_valid_digest(verifier, tmp_path, replacement, reason):
    raw = CERT.read_bytes()
    assert raw.count(b'"n": 5') == 1
    rehash_payload(tmp_path, raw.replace(b'"n": 5', replacement))
    with pytest.raises(ValueError, match=reason):
        verifier["verify_directory"](tmp_path)


@pytest.mark.parametrize("n,space,inverse_exp,lipschitz_exp", [
    (5, "full", 242, 1441), (5, "payoff", 132, 898),
    (6, "full", 865, 4012), (6, "payoff", 608, 2997),
])
def test_normalizations_and_isolator_table(n, space, inverse_exp, lipschitz_exp):
    case, = [c for c in json.loads(CERT.read_bytes())["cases"] if c["n"] == n]
    w, = [w for w in case["witnesses"] if w["space"] == space]
    rank = w["r"]
    A = sp.Matrix(w["matrix"]).applyfunc(sp.Rational)
    J = sp.Matrix(w["weak_focus"]["jacobian"]).applyfunc(sp.Rational)
    change = 2*J*A.inv()
    assert change.is_lower and list(change.diagonal()) == [1]*rank and change != sp.eye(rank)

    # Count the nonlinear terms of (1) by axes. The linear axis term only
    # contributes its cubic partner; higher axis terms each occur twice.
    C = 2 + 2*sum(abs(c) for axis in (case["a"], case["b"]) for c in axis[2:]) + 2*rank
    M = 1
    for m in range(3, 2*rank+3):
        M *= C*m*(1+2**(m//2))*(m+1)*(m+2)**(m+1)
    inv = J.inv()
    U = factorial(rank)*max(1, max(map(abs, J)))**(rank-1) / abs(J.det(method="domain-ge"))
    assert max(sum(map(abs, row)) for row in inv.tolist()) <= U
    H = U*(2*rank)*(2*rank-1)*M
    assert 2**(inverse_exp-1) < U <= 2**inverse_exp
    assert 2**(lipschitz_exp-1) < H <= 2**lipschitz_exp
    delta = sp.Rational(1, 2**32768)
    tau = delta**2
    assert H*delta < sp.Rational(1, 2) and U*tau < delta/4
    for ell in (rank-1, rank):
        assert max(map(abs, tau*inv[:, ell-1])) < delta/4


def circle_mean(poly, x, y):
    total = sp.S.Zero
    for (i, j), c in sp.Poly(poly, x, y).terms():
        if not (i % 2 or j % 2):
            p, q = i//2, j//2
            total += c*sp.Rational(factorial(i)*factorial(j),
                                   4**(p+q)*factorial(p)*factorial(q)*factorial(p+q))
    return total


def test_first_nonlinear_focus_on_mixed_direction(verifier):
    # In original polar coordinates R'=R² a + R³(b-a*h)+... in angle.
    # The iterated quadratic term integrates to (integral a)^2=0 in one turn.
    x, y, t = sp.symbols("x y t")
    f2, g2 = -y*y+t*(x*x+x*y), -2*x*x
    f3, g3 = x*x*y-2*y**3, 3*x**3-x*y*y
    a = x*f2+y*g2
    h = x*g2-y*f2
    exact = circle_mean(x*f3+y*g3-a*h, x, y).expand()
    assert circle_mean(a, x, y) == 0 and exact.coeff(t, 2) == sp.Rational(1, 8)
    case, second = json.loads(CERT.read_bytes())["cases"]
    for item in (case, second):
        for w in item["witnesses"]:
            slope = sum(Fraction(w["weak_focus"]["jacobian"][0][w["basis"].index(direction)])
                        for direction in (["P", 2, 0], ["P", 1, 1]))
            assert exact == slope*t + t**2/8
    for amplitude in (Fraction(-1), Fraction(0), Fraction(1, 3)):
        base, directions = verifier["focus_terms"](case["a"], case["b"], [("P", 2, 0), ("P", 1, 1)])
        terms = base + [(axis, i, j, amplitude*c) for d in directions for axis, i, j, c in d]
        layers = [None, None, [Fraction(1, 2), 0, Fraction(1, 2)]]
        for degree in (3, 4):
            forcing = [0]*(degree+1)
            verifier["add_focus_forcing"](forcing, terms, layers)
            moments = [Fraction(circle_mean(x**i*y**(degree-i), x, y)) for i in range(degree+1)]
            solution, focus = verifier["focus_homological"](forcing, moments)
            layers.append(solution)
        assert focus == exact.subs(t, amplitude)
