# Simultaneous Nested Limit Cycles in Quintic and Sextic Darboux Centers with an Invariant Square

Code, computational certificates, and reproducibility artifacts accompanying the manuscript:

> **Simultaneous Nested Limit Cycles in Quintic and Sextic Darboux Centers with an Invariant Square**  
> Xuhao Yang (College of Physics, Sichuan University, Chengdu, China)  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788)  
> Target journal: *Journal of Differential Equations*

## Abstract

We construct an explicit quintic and an explicit sextic planar polynomial center from which at least eight and fourteen nested hyperbolic limit cycles, respectively, bifurcate simultaneously under perturbations preserving four invariant boundary lines forming a square and fixing the entire linear part at the origin. Under the two additional highest-degree coefficient restrictions arising from polynomial payoff models, the corresponding local cyclicity lower bounds are six and twelve. For each of the four cases, we obtain an explicit polynomial path in parameter space, defined over Q, along which all counted limit cycles coexist in a single vector field and shrink uniformly to the origin. The first variation of the Poincaré return map reduces to products of one-variable moments evaluated through two independent exact rational representations. On each parameter slice yielding K limit cycles, a separate exact computation of the nonlinear focus quantities isolates two distinct real algebraic weak foci of orders K and K+1 inside an explicit dyadic cube. All finite rational eliminations and isolation inequalities are recorded in a verifiable exact certificate.

## Repository Contents

- `certificates/`
- `src/`
- `tests/`
- `verify.py`

## Verification

Run the independent certificate verifier:

```bash
python verify.py
```

## License

Released under the MIT License (see `LICENSE`).
