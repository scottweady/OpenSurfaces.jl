# [Fast sums](@id method-fast-sums)

The plain rule is ``u_i = \sum_j K(x_i - y_j)\,f_j`` over all pairs, with the weights in ``f``. Every fast sum
skips coincident pairs, as the local corrections expect. An `Evaluator` picks the sum by the kernel's type:

| Kernel | Default sum | Alternative |
|:--|:--|:--|
| `Stokeslet3D`, `LaplaceKernel3D` | Ewald (`EwaldStokes3D`, `EwaldLaplace3D`) | FMM3D (`fast = :fmm`) |
| `LaplaceKernel2D`, `LaplaceGradient2D`, `BiharmonicGradient2D` | FMM2D | Ewald (`RadialEwald2D`) |
| `MHKernel`, `MHNormalKernel` | FMM2D (Helmholtz at ``ik``) | Ewald (`RadialEwald2D`) |
| `StokesKernel(μ_2D, μ_3D)` | Ewald (`EwaldStokes3D` with `μ_2D`) | |
| `SymbolKernel` of base `Stokeslet3D` or `LaplaceKernel3D` | Ewald of the whole kernel | |
| `GradientKernel` | Ewald of the gradient | |
| `BiharmonicGradient2D` + a remainder | Ewald of the whole kernel, or a local sum | |
| any other | direct | |

With few targets the direct sum is faster than Ewald, whose cost hardly depends on the number of targets.
`fast = :auto` sums directly below ``M^* = 2000\,(\log_{10}(1/\text{eps})/6)^{3.5}`` targets (about 2000 at eps
1e-6). For the 3D Laplace kernel, Ewald is 4–15 times faster than FMM3D. For the 2D kernels FMM2D is as fast or
faster, so it stays the default.

`eps` sets the accuracy of the sum (default `tol`).

## FMM

`stokes2d_apply` and `stokes3d_plane_apply` wrap the Stokes FMMs of FMM2D and FMM3D in this package's normalization,
for points in the plane: ``G_2 = (-\log\rho\,I + rr^T/\rho^2)/(4\pi\mu_{2D})`` and
``G_3 = (I/\rho + rr^T/\rho^3)/(4\pi\mu_{3D})``. FMM2D adds a spurious term at coincident pairs other than ``i = j``;
`stokes2d_apply` subtracts it.

## Ewald splitting for the 3D kernels

The 3D Stokeslet is split with ``\phi = 1/\rho`` as

```math
\frac{1}{\rho} = \underbrace{\frac{\operatorname{erf}(\rho/\sigma)}{\rho}}_{\phi_L,\ \text{smooth}}
              + \underbrace{\frac{\operatorname{erfc}(\rho/\sigma)}{\rho}}_{\phi_S,\ \text{short range}}.
```

- **Long range.** Windowed to the point set's extent, its free-space convolution is periodic on twice the extent: a
  type-1 NUFFT, a multiplier and a type-2 NUFFT.
- **Short range.** Pairs closer than ``r_c``, with ``\operatorname{erfc}(r_c/\sigma) \approx`` `tol`, are summed
  through a sparse matrix built once.
- **Coincident pairs.** The long range's self value is subtracted.

``\sigma`` gives about 150 short-range neighbours per target. A smooth remainder (`SymbolKernel`) adds to the
multiplier. With a finite `μ_2D`, `EwaldStokes3D` sums ``G_2 + G_3`` on the same grid.

`EwaldLaplace3D` is the same split for ``1/(4\pi\rho)``. With `out = :gradient` it sums the in-plane gradient
(`GradientKernel`), and `nd` sums several densities in one pass.

## A whole kernel from its symbol

A `SymbolKernel` used as the kernel itself is summed by the base's split plus its remainder ``R``. When ``R`` is not
smooth at ``\rho = 0`` (an algebraically decaying symbol), it is split by a weight,

```math
R = \underbrace{w R}_{\text{long range}} + \underbrace{(1 - w) R}_{\text{short range}},\qquad
w(\rho) = 1 - e^{-U}\sum_{j<4} \frac{U^j}{j!},\quad U = \rho^2/\sigma^2,
```

which vanishes to high order at ``\rho = 0`` and is resolved by the base's grid. The remainder's table must reach
the long-range window.

## Ewald splitting for the 2D kernels

`RadialEwald2D` sums ``\log\rho/2\pi`` and ``K_0(k\rho)/2\pi`` (values or gradients) by splitting their heat-kernel
integrals at ``s = \sigma^2/4``. `BiharmonicGradient2D` is three log sums. With a finite-depth remainder,
`out = :bgrad` sums the whole decaying kernel on one grid (0.2 s against 32 s for the local sum on a 72k-node film).

`FilmEwald` evaluates all far-field sums of a coupled 2D + 3D Stokes operator on one grid: area to area, edge to
area, and the area-to-edge traction. The 2D Stokeslet uses Hasimoto's split.

## Smooth convolutions

`SmoothConvolution` sums a kernel smooth on a given length scale over all pairs, coincident ones included, with the
long-range half of Ewald alone.

## Threads

The FMMs, NUFFTs and corrections are threaded. FINUFFT and FFTW.jl share a libfftw3, so with more than one thread
the package removes FFTW.jl's threads callback when it loads.
