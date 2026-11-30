# [Building blocks](@id validation-blocks)

Every check here compares OpenSurfaces against an exact solution or a direct sum. This page checks the pieces
separately: the area quadrature, the boundary quadrature, the fast sums, the kernels from symbols and the edge
profiles. [Solves and potentials](@ref validation-solves) checks them together.

The error should fall spectrally in ``p`` until it reaches the requested `tol`, and stay below `tol` once it does.

## Area quadrature

The unit disc with 16 boundary panels at every ``p``, `tol` = 1e-10, against four closed forms (``\omega = \sqrt{1 - r^2}``):

- ``S[1] = E(r^2)/\pi``: a smooth density;
- ``S[1/\omega] = \pi/4`` at the area nodes and on ``\Gamma``: the edge-singular density of a first-kind equation;
- ``S[e_x/2\pi\omega] = (3/32)\,e_x`` for the half-space Stokeslet with ``\mu_{3D} = 2``: the rigid disc.

![Area quadrature error against p](../assets/validation-area-light.png)
![Area quadrature error against p](../assets/validation-area-dark.png)

All four converge spectrally. The smooth density reaches 1e-13 by ``p = 8``. The edge-singular densities converge
more slowly in the interior, where ``1/\omega`` is steep but not singular, and reach 3e-10 at ``p = 14``
(the Stokeslet 4e-11). On ``\Gamma`` they reach a few times 1e-12.

## Boundary quadrature

`tol` = 1e-12, at targets on ``\Gamma`` and at targets down to 1e-8 from it:

- the 2D Laplace single layer of ``\cos 5\theta`` on the unit circle (12 panels), against ``-r^5\cos 5\theta/10``;
- the 2D Stokes single layer of the normal on a five-armed star (48 panels), against ``S[n] = 0``.

![Boundary quadrature error against p](../assets/validation-line-light.png)
![Boundary quadrature error against p](../assets/validation-line-dark.png)

Targets near ``\Gamma`` converge at the same rate as targets on it. Laplace reaches rounding (1e-15) by ``p = 14``, and Stokes
on the star reaches 3e-13 to 6e-13 at ``p = 16``.

## Fast sums

The 8600 nodes of an ellipse mesh with random vector sources, against direct sums, for each requested tolerance.

![Fast sum error against the requested tolerance](../assets/validation-fast-light.png)
![Fast sum error against the requested tolerance](../assets/validation-fast-dark.png)

Every method stays below the dashed line, error = tol, from 1e-3 to 1e-11.

## Kernels from symbols

Tables of `SymbolKernel` remainders against their closed forms, by the number of Chebyshev points per table panel
``n_q``:

- an exponentially decaying pair, ``e^{-ck}/k \leftrightarrow 1/(2\pi\sqrt{\rho^2 + c^2})``, scalar and tensor;
- the screened kernel ``e^{-\kappa\rho}/4\pi\rho`` on the base `LaplaceKernel3D()`, whose remainder decays only
  algebraically in ``k``.

![Symbol table error against the Chebyshev points per panel](../assets/validation-symbol-light.png)
![Symbol table error against the Chebyshev points per panel](../assets/validation-symbol-dark.png)

The exponential pair converges spectrally, to 6e-15 at ``n_q = 16``. The screened kernel stays at 2e-6 to 5e-5: its
error comes from the truncated ``k`` integral and sits at ``\rho \to 0``, so more points per panel don't help
([Limits](@ref)).

## Running the checks

| | |
|:--|:--|
| Regression tests | `julia -t 8 --project -e 'using Pkg; Pkg.test()'`: every piece at the production settings against exact or direct references (`test/test_*.jl`) |
| Convergence sweeps | `test/validation/run_all.jl` (opt-in; needs QuadGK, see its header) |
| This page's data | `docs/figures/make_data.jl` (about 2 minutes), then `docs/figures/plot_figures.py` |
