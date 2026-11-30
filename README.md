# OpenSurfaces.jl

Singular integrals on flat open surfaces Ω ⊂ R² and on their edges Γ = ∂Ω, to a set tolerance: high-order meshes
whose edge panels carry the density's edge behaviour (d^{−1/2} times a series in d^{1/2}, the edge expansion of a
first-kind solution; any other known profile ψ(d/ℓ); or none), local quadrature corrections, fast sums (FMM,
Ewald + NUFFT), and evaluators that work as linear operators for Krylov solvers. Kernels are passed in: the standard
ones of potential theory and Stokes flow, any callable, or one built from its Fourier symbol (`SymbolKernel`).

**Documentation:** https://scottweady.github.io/OpenSurfaces.jl/

## Install

```julia
using Pkg; Pkg.add(url="https://github.com/scottweady/OpenSurfaces.jl")
```

## Example

```julia
using OpenSurfaces

pans = discretize_curve(θ -> Vec2(cos(θ), sin(θ)), 10)   # boundary panels of the unit disc, p = 10
bd, ad, _ = build_mesh(pans, 10)                          # boundary nodes and area mesh

S = Evaluator(Laplace3D(), ad; density=:smooth)    # 3D Laplace single layer on the disc
u = S(ones(length(ad)))                            # within 8e-9 of E(r²)/π
```

Every solve, fast sum and quadrature takes `tol` (default `DEFAULT_TOL` = 1e-6). The kernel contract is in the
module docstring, `?OpenSurfaces`.

## Layout

| | |
|:--|:--|
| `src/geometry/` | panels and rules, boundary panels, meshes (Gmsh), edge weights, panel sides, interpolation |
| `src/kernels/` | closed-form kernels, FMM wrappers, Ewald sums, `SymbolKernel`, `LogSplitKernel`, `GradientKernel` |
| `src/quadrature/` | boundary (`line_quad.jl`) and area corrections (polar, near, principal value) |
| `src/evaluators/` | `Evaluator`, `ComplexEvaluator`, operators and dense blocks, volume potentials, single layer, torsion weight |
| `test/` | regression tests (`test_*.jl`); `validation/` the opt-in convergence sweeps |
| `examples/` | scripts: exact solutions (Validation) and small physical problems (Examples): `julia -t 8 --project examples/<name>.jl` |
| `docs/` | the documentation (`julia --project=docs docs/make.jl`) |

## Tests

```bash
julia -t 8 --project -e 'using Pkg; Pkg.test()'                                # all
julia -t 8 --project -e 'using Pkg; Pkg.test(test_args=["kernels"])'           # test_kernels.jl only
```

The validation tier needs QuadGK as well (see the head of `test/validation/run_all.jl`).
