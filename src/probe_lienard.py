"""Stage B. First parameter derivatives of local Lienard involution jets over Q.

Convention: x'=y, y'=-g(x)-f(x)y, F'=f, G'=g, F(0)=G(0)=0.
The raw polynomial degree is max(1,deg(g),1+deg(f)). Fix g'(0)=1.
Fk denotes delta F=x^k and Gk denotes delta G=x^k. F1 changes trace by -1.
The bases F=A(W), G=B(W) are chosen here within the polynomial composition
center class of C. Christopher, https://doi.org/10.1006/jmaa.1998.6175 .
W=x^2/2+c*x^3/3. B'(0)=1, so G defines the same local involution as W.

In the chart v=y+F(x), x'=v-F(x), v'=-g(x). If G(alpha)=G(x),
alpha=-x+O(x^2), the odd coefficients of Phi=F(alpha)-F(x) are focal
coordinates. The displacement and Phi are related by a filtered triangular
change with nonzero diagonal, not by coefficientwise equality. See Tian and
Han, https://doi.org/10.1016/j.jde.2011.05.029 , Theorem 2 (smooth case).
Han, Tian and Yu, https://doi.org/10.1007/s11425-013-4618-9 , Eq. (1.6)
and Lemmas 2.1 and 2.2, give the derivative including the varying involution.
In these bases it simplifies to

    dPhi = (Q(alpha)-Q(x))/B'(W),   Q=B'(W)*dF-A'(W)*dG.

We compute dPhi itself, including division by the unit. Powers W^j give a
kernel for the numerator map since W(alpha)=W(x). Quotienting by their
span gives an upper bound for the rank through *any* amplitude order at
first parameter order. This probe reports ranks, not a cyclicity theorem.
"""

import argparse

import sympy as sp


x, w = sp.symbols("x w")


def poly(expr):
    return sp.Poly(expr, x, domain=sp.QQ)


def local_involution(c, order):
    """Divide W(z)-W(x) by z-x, then solve z+x+(2c/3)(z^2+zx+x^2)=0."""
    coeff = [0, -1]
    for k in range(2, order + 1):
        square = sum(coeff[i] * coeff[k - i] for i in range(1, k))
        coeff.append(-sp.Rational(2, 3) * c * (square + coeff[k - 1] + int(k == 2)))
    return poly(sum(a * x**k for k, a in enumerate(coeff)))


def coefficient_matrix(polys, degrees):
    return sp.Matrix([[p.nth(k) for p in polys] for k in degrees])


def compute_jet(n, c, A, B, order):
    W = poly(x**2 / 2 + c * x**3 / 3)
    F, G = [poly(p.subs(w, W.as_expr())) for p in (A, B)]
    assert F.nth(0) == G.nth(0) == F.nth(1) == G.nth(1) == 0
    assert G.nth(2) == sp.Rational(1, 2)
    base_degree = max(1, F.degree(), G.degree() - 1)
    assert base_degree <= n
    A_prime, B_prime = [poly(sp.diff(p, w).subs(w, W.as_expr())) for p in (A, B)]

    # Every monomial in the two normalized primitive perturbations is included.
    names = [f"F{k}" for k in range(1, n + 1)] + [f"G{k}" for k in range(3, n + 2)]
    numerators = [B_prime * poly(x**k) for k in range(1, n + 1)]
    numerators += [-A_prime * poly(x**k) for k in range(3, n + 2)]
    max_degree = max(p.degree() for p in numerators)
    modulus = poly(x**(order + 1))
    alpha = local_involution(c, order)
    assert W.compose(alpha).rem(modulus) == W.rem(modulus)
    assert F.compose(alpha).rem(modulus) == F.rem(modulus)
    assert G.compose(alpha).rem(modulus) == G.rem(modulus)
    unit_inverse = B_prime.invert(modulus)
    powers = [poly(1)]
    for k in range(1, max_degree + 1):
        powers.append((powers[-1] * alpha).rem(modulus))
    differences = [z_power - poly(x**k) for k, z_power in enumerate(powers)]
    jets = []
    for q in numerators:
        difference = sum((a * differences[k] for (k,), a in q.terms()), poly(0))
        jets.append((difference * unit_inverse).rem(modulus))

    # A known tangent varying the common right factor by dW=x^3.
    tangent_F, tangent_G = (p * poly(x**3) for p in (A_prime, B_prime))
    assert tangent_F.degree() <= n and tangent_G.degree() <= n + 1
    tangent = [tangent_F.nth(k) for k in range(1, n + 1)]
    tangent += [tangent_G.nth(k) for k in range(3, n + 2)]
    matrix = coefficient_matrix(jets, range(1, order + 1))
    assert matrix * sp.Matrix(tangent) == sp.zeros(order, 1)
    assert list(matrix.row(0)) == [-2] + [0] * (len(names) - 1)

    kernel = [W**j for j in range(1, max_degree // W.degree() + 1)]
    degrees = range(1, max_degree + 1)
    kernel_matrix = coefficient_matrix(kernel, degrees)
    numerator_matrix = coefficient_matrix(numerators, degrees)
    return base_degree, names, matrix, kernel_matrix, numerator_matrix


def summarize(names, matrix, kernel, numerators, free_trace, show_matrix):
    start = 0 if free_trace else 1
    selected = matrix[:, start:]
    _, rows = selected.T.rref()
    _, cols = selected[list(rows), :].rref()
    minor = selected.extract(rows, cols)
    orders = [i + 1 for i in rows]
    assert all(k % 2 == 1 for k in orders)
    bound = kernel.row_join(numerators[:, start:]).rank() - kernel.rank()
    rank = len(rows)
    assert rank <= bound
    status = "saturated" if rank == bound else "truncated"
    labels = [names[start + i] for i in cols]
    mode = "variable-trace" if free_trace else "trace-zero"
    print(f"  {mode}: rank={rank}, all-order ceiling={bound} ({status}), "
          f"pivot orders={orders}, columns={','.join(labels)}, det={minor.det()}")
    if show_matrix:
        print(f"    pivot minor={minor.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--order", type=int, default=21, help="maximum amplitude power (default 21)")
    parser.add_argument("--matrix", action="store_true", help="print pivot minors")
    args = parser.parse_args()
    if args.order < 3:
        parser.error("--order must be at least 3")

    potential = w + w**2 / 2
    print(f"Stage B | Q | SymPy {sp.__version__} | amplitude order {args.order}")
    print("Fk=dF=x^k, Gk=dG=x^k; trace=-[x]F; rows=[x^j]d(F(alpha)-F(x)).")
    for n, damping, control in [(5, w, sp.S.Zero), (6, w**2 / 2, potential)]:
        cases = [
            ("main", 1, damping),
            ("Hamiltonian" if n == 5 else "F=G", 1, control),
            ("even W", 0, damping),
        ]
        for label, c, A in cases:
            degree, names, matrix, kernel, numerators = compute_jet(
                n, c, A, potential, args.order
            )
            print(f"n={n} {label}: base degree={degree}, c={c}, A(w)={A}, B(w)={potential}")
            for free_trace in (False, True):
                summarize(names, matrix, kernel, numerators, free_trace, args.matrix)


if __name__ == "__main__":
    main()
