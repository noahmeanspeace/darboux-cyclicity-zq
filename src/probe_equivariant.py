"""Stage B. First derivatives of formal focus quantities at reversible centers.

z' = i*z + sum (i*c[a,b] + u[a,b])*z**a*w**b,  w = conjugate(z).
For H starting with z*w, suppress every higher diagonal term in H itself.
Retain the diagonal residuals in X(H); row k comes from degree 2*k+2.
The base H has real coefficients, and its u-derivative has coefficients i*T.
All real u-directions preserve rotations. Imaginary directions at this base
are tangent to the reversible center family and need not be included.
"""

from flint import fmpq, fmpq_mat, fmpq_series, nmod, nmod_mat


ROWS = 10
PRIME = 1009
COEFFICIENTS = (2, -1, 3, 1, -2, 4, 3, -1, 2, 1)


def apply_monomial(out, series, a, b, scale, second_sign):
    """Accumulate scale*(z^a w^b d_z + sign*z^b w^a d_w) of one layer."""
    degree = len(series) - 1
    for j, h in enumerate(series):
        if h:
            if j:
                out[j - 1 + a] += scale * j * h
            if j < degree:
                out[j + b] += second_sign * scale * (degree - j) * h


def compute_rows(terms, coeffs, one):
    zero = one * 0
    base = {2: [zero, one, zero]}
    tangents = [{2: [zero] * 3} for term in terms]
    rows = []
    for degree in range(3, 2 * ROWS + 3):
        base_rhs = [zero] * (degree + 1)
        linear_rhs = [[zero] * (degree + 1) for term in terms]
        for col, ((a, b), c) in enumerate(zip(terms, coeffs, strict=True)):
            prev = degree + 1 - a - b
            if prev < 2:
                continue
            apply_monomial(base_rhs, base[prev], a, b, c, -1)
            apply_monomial(linear_rhs[col], base[prev], a, b, one, 1)
            for rhs, tangent in zip(linear_rhs, tangents):
                apply_monomial(rhs, tangent[prev], a, b, -c, -1)

        def solve_nonresonant(rhs, sign):
            return [sign * v / (2*j-degree) if 2*j != degree else zero
                    for j, v in enumerate(rhs)]

        base[degree] = solve_nonresonant(base_rhs, -1)
        for rhs, tangent in zip(linear_rhs, tangents):
            tangent[degree] = solve_nonresonant(rhs, 1)
        if degree % 2 == 0:
            assert not base_rhs[degree // 2]
            rows.append([rhs[degree // 2] for rhs in linear_rhs])
    return rows


def allowed_terms(q, n):
    return [(a, d-a) for d in range(2, n+1) for a in range(d+1)
            if (2*a-d-1) % q == 0]


def probe(q, n, radial_only=False):
    terms = allowed_terms(q, n)
    coeffs = COEFFICIENTS[:len(terms)]
    if radial_only:
        coeffs = tuple(c if a-b == 1 else 0 for (a, b), c in zip(terms, coeffs))
    mod_rows = compute_rows(terms, coeffs, nmod(1, PRIME))
    rows = compute_rows(terms, coeffs, fmpq(1))
    for mod_row, row in zip(mod_rows, rows):
        assert all(nmod(int(v.p), PRIME) / int(v.q) == u for u, v in zip(mod_row, row))
    ranks = [fmpq_mat(rows[:k]).rank() for k in range(1, ROWS+1)]
    assert ranks == [nmod_mat(mod_rows[:k], PRIME).rank() for k in range(1, ROWS+1)]
    # Changing the reflection axis is an equivariant conjugacy of the base.
    rotation = [(a-b-1)*c for (a, b), c in zip(terms, coeffs)]
    assert all(sum(v*t for v, t in zip(row, rotation)) == 0 for row in rows)
    if radial_only:
        # At a purely angular radial base with constant linear frequency, only
        # cubic and quintic radial drifts enter these formal first derivatives.
        assert ranks == [1] + [2] * (ROWS-1)
    print(f'q={q} n={n} terms={terms} base={coeffs} prefix_ranks={ranks}')


def mixed_probe():
    """Mixed derivative in a moving reversible family, modulo s squared."""
    terms = allowed_terms(4, 5)
    coeffs = COEFFICIENTS[:len(terms)]
    # Vary only Im(coefficient of bar(z)^3) with s. Take the fixed real
    # perturbation direction v(c) tangent to rotation at s=0.
    slope = [1, 0, 0, 0, 0]
    weights = [a-b-1 for a, b in terms]
    base = [fmpq_series([c, d], prec=2) for c, d in zip(coeffs, slope)]
    rows = compute_rows(terms, base, fmpq_series([1], prec=2))
    mixed = []
    for row in rows:
        product = sum(u*w*c for u, w, c in zip(row, weights, coeffs))
        assert product.prec >= 2 and product[0] == 0
        # J(c+s*d) v(c+s*d)=0 by rotation, v linear in c.
        assert product[1] == -sum(u[0]*w*d for u, w, d in zip(row, weights, slope))
        mixed.append(product[1])
    linear = [[u[0] for u in row] for row in rows]
    augmented = [row+[v] for row, v in zip(linear, mixed)]
    print('Z4 quintic mixed derivative: first 4 rows', mixed[:4],
          'ranks before/after', fmpq_mat(linear).rank(), fmpq_mat(augmented).rank())


if __name__ == '__main__':
    for q, n in [(3, 5), (3, 6), (4, 5), (5, 5), (5, 6), (6, 5)]:
        probe(q, n)
    print('Radial base control (directions still Z3-equivariant):')
    probe(3, 6, radial_only=True)
    mixed_probe()
