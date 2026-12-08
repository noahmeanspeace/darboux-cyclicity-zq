import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from fractions import Fraction
from math import prod
from pathlib import Path

import pytest
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]
CERTIFICATES = ROOT / "certificates"
CERT_NAME = "cyclicity_cert.json"
RANKS = [(5, "full", 9), (5, "payoff", 7), (6, "full", 15), (6, "payoff", 13)]


@pytest.fixture(scope="session")
def verify_directory(tmp_path_factory, verifier):
    verify = verifier["verify_directory"]
    # Mutations use compact JSON. First accept an unmodified mathematical
    # control with exactly that encoding and the corresponding new checksum.
    parent = tmp_path_factory.mktemp("valid-rehashed-control")
    control = Path(shutil.copytree(CERTIFICATES, parent / "certificates"))
    write_document(control, json.loads((control / CERT_NAME).read_bytes()))
    verify(control)
    return verify


@pytest.fixture(scope="session")
def probe():
    return runpy.run_path(str(ROOT / "src" / "probe_darboux.py"))


@pytest.fixture
def copied(tmp_path):
    return Path(shutil.copytree(CERTIFICATES, tmp_path / "certificates"))


@pytest.fixture
def document(copied):
    return json.loads((copied / CERT_NAME).read_bytes())


def rehash(directory):
    """Replace this payload's digest and preserve every other manifest byte."""
    digest = hashlib.sha256((directory / CERT_NAME).read_bytes()).hexdigest()
    manifest = directory / "SHA256SUMS"
    lines = manifest.read_bytes().splitlines(keepends=True)
    index, = [i for i, line in enumerate(lines)
              if line[64:].rstrip(b"\r\n") == b"  " + CERT_NAME.encode("ascii")]
    lines[index] = digest.encode("ascii") + lines[index][64:]
    manifest.write_bytes(b"".join(lines))


def write_document(directory, document):
    (directory / CERT_NAME).write_bytes(json.dumps(document).encode("utf-8"))
    rehash(directory)


@pytest.fixture
def reject(copied, verify_directory):
    def check(document):
        write_document(copied, document)
        with pytest.raises(Exception):
            verify_directory(copied)
    return check


def case_for(document, degree):
    result, = [c for c in document["cases"] if c["n"] == degree]
    return result


def witness_for(case, space):
    result, = [w for w in case["witnesses"] if w["space"] == space]
    return result


def test_valid_directory(copied, verify_directory):
    verify_directory(copied)


@pytest.mark.parametrize("degree,space,rank", RANKS)
def test_exact_boundary_integral(document, probe, degree, space, rank):
    """Revert the potential on each axis and integrate the original one-form."""
    case = case_for(document, degree)
    witness = witness_for(case, space)
    assert witness["r"] == rank
    matrix = sp.Matrix([[sp.Rational(x) for x in row] for row in witness["matrix"]])
    assert matrix.shape == (rank, rank)
    # The independent boundary calculation also checks the omitted trace row.
    probe["check_boundary"](sp.zeros(1, rank).col_join(matrix), case["a"], case["b"],
                            witness["basis"])
    det = matrix.det(method="domain-ge")
    assert det != 0 and str(det) == witness["det"]
    assert str(det / 2**rank) == witness["weak_focus"]["det"]
    direction = sp.Matrix([sp.Rational(x) for x in witness["last_direction"]])
    assert matrix * direction == sp.eye(rank)[:, -1]
    coefficients = [Fraction(x) for x in witness["root_polynomial"]]
    assert len(coefficients) == rank and coefficients[-1] == 1
    for root in range(1, rank):
        assert sum(c * root**k for k, c in enumerate(coefficients)) == 0


@pytest.mark.parametrize("degree,space,rank", RANKS)
def test_exported_focus_jacobian(document, verifier, degree, space, rank):
    case = case_for(document, degree)
    witness = witness_for(case, space)
    computed, _ = verifier["nonlinear_focus_jacobian"](case["a"], case["b"], witness["basis"])
    assert len(computed) == rank and all(len(row) == rank for row in computed)
    assert witness["weak_focus"]["jacobian"] == [[str(c) for c in row] for row in computed]


@pytest.mark.parametrize("degree,space,rank", RANKS)
def test_common_path_truncated_radial_polynomial(document, probe, degree, space, rank):
    """Finite Taylor polynomial of the first variation, divided by rho**3."""
    case = case_for(document, degree)
    witness = witness_for(case, space)
    t = Fraction(1, 16)
    q = [Fraction(x) for x in witness["root_polynomial"]]
    target = sp.Matrix([q[k] * t**(2*(rank-1-k)) for k in range(rank)])
    matrix = sp.Matrix([[sp.Rational(x) for x in row] for row in witness["matrix"]])
    direction = matrix.LUsolve(target)  # One w(t) for all roots and both endpoints.

    area = probe["melnikov_matrix"](tuple(case["a"]), tuple(case["b"]), witness["basis"], rank)
    trace, *coefficients = [Fraction(x) for x in area * direction]
    assert trace == 0
    scale = t**(2*rank-2)
    for root in range(1, rank):
        values = []
        for s in (root - Fraction(1, 4), root + Fraction(1, 4)):
            rho_squared = t*t*s
            terms = [c * rho_squared**k for k, c in enumerate(coefficients)]
            assert terms == [scale * c * s**k for k, c in enumerate(q)]
            value = sum(terms)
            assert value == scale * prod(s - j for j in range(1, rank))
            values.append(value)
        left, right = values
        assert (-1)**(rank-root) * left > 0
        assert left * right < 0


def test_stale_digest_on_mathematically_identical_json(copied, verify_directory):
    with (copied / CERT_NAME).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(Exception):
        verify_directory(copied)


@pytest.mark.parametrize("change", ["missing-degree", "duplicate-degree", "missing-space",
                                    "duplicate-space", "lower-rank"])
def test_incomplete_claim(document, reject, change):
    case = case_for(document, 6)
    if change == "missing-degree":
        document["cases"].remove(case)
    elif change == "duplicate-degree":
        document["cases"] = [case, case]
    elif change == "missing-space":
        case["witnesses"].remove(witness_for(case, "payoff"))
    elif change == "duplicate-space":
        full = witness_for(case, "full")
        case["witnesses"] = [full, full]
    else:
        witness_for(case, "payoff")["r"] -= 1
    reject(document)


@pytest.mark.parametrize("change", ["non-equilibrium", "nilpotent", "saddle", "degree-drop",
                                    "common-factor", "vanishing-factor", "wrong-mixed-term"])
def test_center_assumptions(document, reject, change):
    case = case_for(document, 5)
    if change == "non-equilibrium":
        case["a"][0] = 1
    elif change == "nilpotent":
        case["b"][1] = 0
    elif change == "saddle":
        case["b"][1] = -1
    elif change == "degree-drop":
        case["a"][-1] = case["b"][-1] = 0
    elif change == "common-factor":
        # Nominal degree five and a circular center, but X = V * (-y, x).
        case["a"] = case["b"] = [0, 1, 0, -1]
    else:
        powers = [0, 0] if change == "vanishing-factor" else [2, 2]
        term, = [t for t in case["inverse_integrating_factor"] if t[:2] == powers]
        term[2] = 0 if change == "vanishing-factor" else -term[2]
    reject(document)


def substitute_direction(case, witness, direction, probe, focus_jacobian):
    """Give an illegal monomial its true column in each of the two Jacobians."""
    rank = witness["r"]
    matrix = sp.Matrix([[sp.Rational(x) for x in row] for row in witness["matrix"]])
    column = probe["melnikov_matrix"](tuple(case["a"]), tuple(case["b"]), [direction], rank)
    column = column[1:, :]  # Fit c_1,...,c_r even when the monomial changes c_0.
    coordinates = matrix.inv() * column
    j = next(i for i, value in enumerate(coordinates) if value != 0)
    matrix[:, j] = column
    determinant = matrix.det(method="domain-ge")
    assert determinant != 0
    witness["basis"][j] = list(direction)
    witness["matrix"] = [[str(x) for x in row] for row in matrix.tolist()]
    witness["last_direction"] = [str(x) for x in matrix.inv()[:, -1]]
    witness["det"] = str(determinant)
    focus_rows, _ = focus_jacobian(case["a"], case["b"], witness["basis"])
    focus_det = sp.Matrix(focus_rows).det(method="domain-ge")
    if sum(direction[1:]) >= 2:
        assert focus_det == determinant / 2**rank
    witness["weak_focus"]["det"] = str(focus_det)
    witness["weak_focus"]["jacobian"] = [[str(x) for x in row] for row in focus_rows]


@pytest.mark.parametrize("degree,space,direction", [
    (5, "full", ("P", 1, 0)),       # Freeing the trace.
    (6, "full", ("Q", 0, 5)),       # Vector field degree seven.
    (5, "payoff", ("P", 3, 0)), (5, "payoff", ("Q", 0, 3)),
    (6, "payoff", ("P", 4, 0)), (6, "payoff", ("Q", 0, 4)),
])
def test_forbidden_direction_with_consistent_data(document, probe, verifier, reject,
                                                 degree, space, direction):
    case = case_for(document, degree)
    substitute_direction(case, witness_for(case, space), direction, probe,
                         verifier["nonlinear_focus_jacobian"])
    reject(document)


@pytest.mark.parametrize("direction", [["P", 0, 1], ["Q", 1, 0], ["P", -1, 3]],
                         ids=["trace-free-y", "trace-free-x", "negative-power"])
def test_invalid_monomial(document, reject, direction):
    witness_for(case_for(document, 5), "full")["basis"][0] = direction
    reject(document)


@pytest.mark.parametrize("change", ["row-operation", "duplicate-row", "duplicate-column",
                                    "duplicate-basis", "wrong-det", "wrong-direction", "ragged"])
def test_matrix_witness(document, reject, change):
    witness = witness_for(case_for(document, 5), "full")
    matrix = witness["matrix"]
    if change == "row-operation":
        # R1 <- R1 + R2 preserves det(A), A d = e_r, and the weak-focus determinant.
        matrix[0] = [str(Fraction(a) + Fraction(b)) for a, b in zip(matrix[0], matrix[1])]
    elif change == "duplicate-row":
        matrix[-1] = matrix[-2][:]
    elif change == "duplicate-column":
        for row in matrix:
            row[-1] = row[0]
    elif change == "duplicate-basis":
        witness["basis"][-1] = witness["basis"][0][:]
    elif change == "wrong-det":
        witness["det"] = str(Fraction(witness["det"]) + Fraction(1, 10**100))
    elif change == "wrong-direction":
        d = witness["last_direction"]
        d[-1] = str(Fraction(d[-1]) + Fraction(1, 10**100))
    else:
        matrix[-1].pop()
    reject(document)


@pytest.mark.parametrize("change", ["unreduced-rational", "integer-over-one", "bool", "float"])
def test_exact_encoding(document, reject, change):
    case = case_for(document, 5)
    witness = witness_for(case, "full")
    if change == "unreduced-rational":
        row = witness["matrix"][0]
        value = Fraction(row[0])
        row[0] = f"{2 * value.numerator}/{2 * value.denominator}"
    elif change == "integer-over-one":
        witness["root_polynomial"][-1] = "1/1"
    elif change == "bool":
        case["a"][1] = True
    else:
        case["a"][1] = 1.0
    reject(document)


@pytest.mark.parametrize("replacement", [1, 0, -1, 13],
                         ids=["double-root", "origin", "negative", "wrong-positive"])
def test_root_polynomial(document, reject, replacement):
    witness = witness_for(case_for(document, 6), "payoff")
    roots = list(range(1, witness["r"]))
    roots[-1] = replacement
    s = sp.Symbol("s")
    polynomial = sp.Poly(sp.prod(s - root for root in roots), s)
    witness["root_polynomial"] = [str(x) for x in reversed(polynomial.all_coeffs())]
    reject(document)


@pytest.mark.parametrize("degree,space,field", [
    (5, "full", "det"), (5, "payoff", "box_exponent"),
    (6, "full", "target_exponent"), (6, "payoff", "target_indices"),
    (5, "full", "duplicate-indices"), (5, "full", "missing-weak-focus"),
])
def test_weak_focus(document, reject, degree, space, field):
    witness = witness_for(case_for(document, degree), space)
    weak = witness["weak_focus"]
    rank = witness["r"]
    if field == "det":
        weak[field] = witness["det"]  # Misses the normalization by 2**r.
    elif field == "box_exponent":
        weak[field] = 1
    elif field == "target_exponent":
        weak[field] = weak["box_exponent"]
    elif field == "target_indices":
        weak[field] = [rank - 2, rank]  # Distinct and in range, wrong target.
    elif field == "duplicate-indices":
        weak["target_indices"] = [rank, rank]
    else:
        del witness["weak_focus"]
    reject(document)


@pytest.mark.parametrize("degree,space", [(5, "full"), (6, "payoff")])
def test_weak_focus_jacobian_with_correct_determinant(document, reject, degree, space):
    weak = witness_for(case_for(document, degree), space)["weak_focus"]
    rows = weak["jacobian"]
    original = rows[-1]
    rows[-1] = [str(Fraction(a) + Fraction(b)) for a, b in zip(original, rows[0])]
    assert rows[-1] != original
    changed = sp.Matrix([[sp.Rational(x) for x in row] for row in rows])
    assert str(changed.det(method="domain-ge")) == weak["det"]
    reject(document)


def test_standalone_cli(tmp_path):
    bundle = tmp_path / "standalone"
    bundle.mkdir()
    script = Path(shutil.copy2(ROOT / "verify.py", bundle))
    directory = Path(shutil.copytree(CERTIFICATES, bundle / "certificates"))
    command = [sys.executable, "-I", "-S", str(script)]
    result = subprocess.run(command, cwd=bundle, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert b"VERIFIED: PASS" in result.stdout.splitlines()

    doc = json.loads((directory / CERT_NAME).read_bytes())
    witness_for(case_for(doc, 6), "full")["weak_focus"]["det"] = "0"
    write_document(directory, doc)
    result = subprocess.run(command, cwd=bundle, capture_output=True, check=False)
    assert result.returncode != 0, (result.stdout, result.stderr)
    assert b"VERIFIED: PASS" not in result.stdout.splitlines()
