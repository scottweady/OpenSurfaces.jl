# Method overview

Every potential is the plain quadrature rule ``\sum_j K(x_i - y_j)\,w_j\,\tilde\mu_j``, summed fast over all pairs,
plus a sparse correction ``C`` that replaces it on the few panels near each target, where ``K`` is singular:

```math
u_i = \underbrace{\textstyle\sum_{j \ne i} K(x_i - y_j)\, w_j\, \tilde\mu_j}_{\text{fast sum}} + (C\tilde\mu)_i.
```

`Evaluator` holds the fast sum (chosen by the kernel's type) and the corrections (built once). The pages:

1. [Geometry](@ref method-geometry): boundary panels, the area mesh, and the edge layer whose weights hold the
   ``d^{-1/2}`` singularity.
2. [Quadrature](@ref method-quadrature): the local corrections for area and line sources.
3. [Fast sums](@ref method-fast-sums): FMM, Ewald + NUFFT, smooth convolutions.
4. [Kernels from Fourier symbols](@ref method-symbols): a standard kernel plus a tabulated remainder.
5. [Limits](@ref): what the method does not do.

## Validation

![Errors against the requested tolerance: area quadrature, boundary quadrature, fast sums, a kernel from its symbol](../assets/convergence-light.png)
![Errors against the requested tolerance: area quadrature, boundary quadrature, fast sums, a kernel from its symbol](../assets/convergence-dark.png)

*(a)* Area quadrature on the unit disc against closed forms, p = 6 to 14 (tol 1e-10): smooth and edge-singular
densities and the Stokeslet identity reach 1e-10 to 1e-11. *(b)* Boundary quadrature at tol 1e-12, on ``\Gamma``
and down to 1e-8 from it: 1e-13 to 1e-15. *(c)* Fast sums against direct sums, by requested tol: FMM at or below tol,
Ewald within 1–3 × tol for tol ≤ 1e-5. *(d)* `SymbolKernel` remainder tables: spectral for exponentially decaying
remainders; the screened kernel, with an algebraically decaying remainder, levels off at 1e-6 to 1e-5
([Limits](@ref)).

`test/` checks these at the production settings; `test/validation/run_all.jl` runs the sweeps.
