# [Evaluators and solves](@id start-evaluators)

## An evaluator

An `Evaluator` is the potential of a kernel from sources on a mesh, at a set of targets. Build it once and apply it to
many densities. A layer potential is the `Evaluator` of its kernel: the 3D Laplace single layer of a smooth density is

```julia
E = Evaluator(Laplace3D(), ad; density = :smooth)      # 1/(4πρ)
u = E(ones(length(ad)))                                # S[1] = E(r²)/π, to 8e-9

Eb = Evaluator(Laplace3D(), ad; density = :smooth, targets = :boundary, bd)
Ep = Evaluator(Laplace3D(), ad; density = :smooth, targets = [Vec2(0, 0), Vec2(0.5, 0)])
```

`targets` is `:area` (default), `:boundary`, a vector of points, or a tuple of these. Scalar kernels take numbers per
node; vector and tensor kernels take `Vec2`s. Kernels are named by equation and dimension (`Laplace3D`,
`Stokeslet3D`, `ModHelmholtz2D`); `FilmStokeslet` is the film's own sum of the 2D and 3D Stokeslets.

```julia
# a disc translating in its plane under the half-space Stokeslet
F = [Vec2(1, 0) / (2π * sqrt(max(1 - sum(abs2, x), 0.0))) for x in ad.x] ./ ad.wfac
U = Evaluator(Stokeslet3D(), ad)(F)                        # (3/16, 0) at every node, to 4e-8
```

| Kernel | | Fast sum |
|:--|:--|:--|
| `Stokeslet3D(; μ_3D)` | half-space Stokeslet, in-plane block (unbounded fluid: ``\mu_{3D} = 2\mu_f``) | Ewald or FMM3D |
| `Laplace3D()` | ``1/(4\pi\rho)`` | Ewald or FMM3D |
| `Laplace2D()`, `LaplaceGradient2D()`, `BiharmonicGradient2D(; κ, R)` | ``\log\rho/2\pi`` and gradients | FMM2D or Ewald |
| `ModHelmholtz2D(k)`, `ModHelmholtzNormal2D(k, normals)` | ``K_0(k\rho)/2\pi`` and its normal derivative | FMM2D or Ewald |
| `FilmStokeslet(μ_2D, μ_3D)` | `G2` + `G3` | Ewald |
| `SymbolKernel` | from a Fourier symbol (below) | the base's, or Ewald |
| any callable `K(r)` or `K(i, r)` | your kernel | direct |

`fast = :direct` forces direct sums; `tol` and `eps` set the accuracy of the corrections and the fast sum.

## Solving

With one target set an evaluator is a linear operator on `Float64` vectors (interleaved for vector kernels), so it
goes straight into a Krylov solver. The charged disc, ``\int_\Omega \sigma(y)/(4\pi|x - y|)\,dA_y = 1``:

```julia
using Krylov, LinearAlgebra
p = 8
bd, ad, _ = build_mesh(discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p), p)
E = Evaluator(Laplace3D(), ad)
σ̃, stats = gmres(E, ones(length(ad)); rtol = 1e-8)        # 38 iterations
sum(σ̃ .* ad.w)                                     # 8, the capacitance
```

`local_blocks(E, panel_groups(ad))` gives the diagonal blocks for a block-Jacobi preconditioner (26 iterations):

```julia
idx, blocks = local_blocks(E, panel_groups(ad))
F = lu.(blocks)
struct BlockJacobi end
Base.size(::BlockJacobi) = size(E); Base.eltype(::BlockJacobi) = Float64
LinearAlgebra.mul!(y, ::BlockJacobi, x) = (for (i, f) in zip(idx, F); y[i] = f \ x[i]; end; y)
σ̃, stats = gmres(E, ones(length(ad)); M = BlockJacobi(), ldiv = false, rtol = 1e-8)
```

`evaluator_matrix(E)` is the dense matrix.

## Sources on the boundary

`Evaluator(K, bd; targets)` takes sources on ``\Gamma``. Targets on ``\Gamma`` need a kernel bounded at ``r = 0`` or
one with a known log split (`Laplace2D`, `ModHelmholtz2D`, the 2D Stokeslet, `LogSplitKernel`). For the 2D Stokes
single layer there are also dense operators (`stokes2d_slp_*`):

```julia
lq = LineQuad(bd)
S = stokes2d_slp_velocity_matrix(lq)              # single layer on Γ
T = traction_self_matrix(bd)                      # its interior traction on Γ
u = stokes2d_slp_eval(lq, [Vec2(0.3, 0.1)], ν)    # off Γ
```

## Panel sides as line sources

A piecewise-polynomial density jumps across panel sides, so its derivative includes line sources of the jumps.
`panel_sides(ad)` gives the interior sides as curve panels, each shared by two panels:

```julia
S = panel_sides(ad)                 # S.bd, S.n (normal out of panel P), S.T, S.kP, S.kQ
jump = S.T * v                      # v_P − v_Q at the side nodes
E = Evaluator(GradientKernel(Laplace3D()), ad; lines = S)
u = E(f; line = jump .* getindex.(S.n, 1))
```

Line sources take scalar densities; an evaluator with lines has no operator interface.
