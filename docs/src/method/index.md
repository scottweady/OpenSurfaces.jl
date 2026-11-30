# Method overview

Every potential is the plain quadrature rule ``\sum_j K(x_i - y_j)\,w_j\,\tilde\mu_j``, summed fast over all pairs,
plus a sparse correction ``C`` that replaces it on the few panels near each target, where ``K`` is singular:

```math
u_i = \underbrace{\textstyle\sum_{j \ne i} K(x_i - y_j)\, w_j\, \tilde\mu_j}_{\text{fast sum}} + (C\tilde\mu)_i.
```

`Evaluator` holds the fast sum (chosen by the kernel's type) and the corrections (built once). The pages:

1. [Geometry](@ref method-geometry): boundary panels, the area mesh, and the edge layer whose weights carry the
   density's edge behaviour: ``d^{-1/2}`` times a series in ``d^{1/2}`` by default, or a given profile
   ``\psi(d/\ell)``.
2. [Quadrature](@ref method-quadrature): the local corrections for area and line sources.
3. [Fast sums](@ref method-fast-sums): FMM, Ewald + NUFFT, smooth convolutions.
4. [Kernels from Fourier symbols](@ref method-symbols): a standard kernel plus a tabulated remainder.
5. [Limits](@ref): what the method does not do.

The checks against exact solutions are under Validation: [building blocks](@ref validation-blocks) and
[solves and potentials](@ref validation-solves).
