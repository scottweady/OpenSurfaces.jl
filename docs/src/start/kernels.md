# [Kernels](@id start-kernels)

## Kernels of your own

A kernel is any callable `K(r)` of `r = x - y`, or `K(i, r)` when it depends on the target. It returns a number or a
`Mat2`. A non-scalar kernel declares its shape:

```julia
struct MyTensor end
(::MyTensor)(r) = (ρ = hypot(r...); Mat2(1/ρ, 0, 0, 1/ρ) / 4π)
OpenSurfaces.kernel_shape(::MyTensor) = (2, 2)       # (1, 1) scalar, (2, 1) vector, (2, 2) tensor
E = Evaluator(MyTensor(), ad)
```

The quadrature handles any integrable singularity at ``r = 0``. The kernel is called many times per target, so
tabulate an expensive one. `LogSplitKernel` fits ``K = A(\rho)\log\rho + B(\rho)`` once, and also serves line sources
with targets on ``\Gamma``:

```julia
using SpecialFunctions: besselk, besseli
κ = 2.5                                              # K0(κρ)/2π
A(ρ) = -besseli(0, κ * ρ) / 2π
B(ρ) = ρ == 0 ? (-log(κ / 2) - Base.MathConstants.eulergamma) / 2π : (besselk(0, κ * ρ) + besseli(0, κ * ρ) * log(ρ)) / 2π
K = LogSplitKernel(A, B, 3.0; tol = 1e-10)           # ρmax = 3
E = Evaluator(K, ad)
L = Evaluator(K, bd; targets = bd.x)
```

## Complex kernels

A complex scalar kernel on area sources is a `ComplexEvaluator`. It has no fast sum (the far field is direct), so use
a tabulated kernel and a preconditioned iterative solver beyond a few thousand nodes.

```julia
Kc = LogSplitKernel(ρ -> cis(0.7ρ), ρ -> 0.3 + im * ρ, 3.0)
E = ComplexEvaluator(Kc, ad; density = :smooth)
u = E * f                                                       # f::Vector{ComplexF64}
```

## Kernels from Fourier symbols

A radial kernel known by its symbol ``\hat s(k)`` is a standard kernel plus a smooth remainder. `SymbolKernel`
tabulates the remainder, and the evaluator keeps the standard kernel's fast sum and corrections. The 3D Laplace kernel
over a layer of depth ``H``:

```julia
H = 0.3
K = SymbolKernel(k -> tanh(k * H) / (2k); base = Laplace3D(), scale = H, outputs = (:value,),
                 remainder = k -> -1 / (k * (exp(2k * H) + 1)))
S = Evaluator(Laplace3D(), ad; density=:smooth, remainder = K)
```

See [Kernels from Fourier symbols](@ref method-symbols).

## Gradients of radial kernels

`GradientKernel` is the in-plane gradient of ``K = 1/(4\pi\rho) + R(\rho)``. Its area potential is a principal value
on the film, a `Vec2` per target from a scalar density.

```julia
G = GradientKernel(Laplace3D())
E = Evaluator(G, ad; tol = 1e-8)
g = E(1 ./ ad.wfac)                             # ∇S[1] on the unit disc
```

``R`` is the remainder of a `SymbolKernel` (`GradientKernel(K)`) or a `LogSplitKernel`
(`GradientKernel(Laplace3D(), R)`). Several densities share one Ewald pass:

```julia
plan = EwaldLaplace3D(ad.x; out = :gradient, nd = 2, tol = 1e-8)
U = Evaluator(G, ad; plan, tol = 1e-8)([f1 f2])
```
