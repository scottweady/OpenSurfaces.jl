# [Kernels from Fourier symbols](@id method-symbols)

## A standard kernel plus a smooth remainder

Many kernels are known only by their Fourier transform: a layer of finite depth, a screened kernel, a membrane in a
fluid. For a radial kernel with symbol ``\hat s(k)`` (or a tensor kernel
``\hat G = a(k)(I - \hat k\hat k^T) + b(k)\hat k\hat k^T``), `SymbolKernel` writes the symbol as that of a standard
kernel `base` with the same singularity plus a remainder,

```math
\hat s(k) = \hat s_{\text{base}}(k) + \Delta(k).
```

``\Delta`` decays in ``k``, so its kernel ``R`` is smooth and is tabulated once by Hankel transforms (``x = k\rho``):

| Output | |
|:--|:--|
| `:value` | ``R(\rho) = \frac{1}{2\pi}\int_0^\infty \Delta\,J_0(x)\,k\,dk`` |
| `:gradient` | ``R'(\rho)/\rho = -\frac{1}{2\pi}\int_0^\infty \Delta\,k^2\,\frac{J_1(x)}{x}\,k\,dk`` |
| `:potential_gradient` | ``P'(\rho)/\rho = \frac{1}{2\pi}\int_0^\infty \Delta\,\frac{J_1(x)}{x}\,k\,dk`` (``\Delta P = R``) |
| `:potential` | ``P(\rho) - P(0) = \frac{1}{2\pi}\int_0^\infty \Delta\,\frac{1 - J_0(x)}{k^2}\,k\,dk`` |
| tensor | ``R = \alpha I + \beta rr^T`` from ``J_0`` and ``J_2`` transforms of ``\Delta a``, ``\Delta b`` |

The singular parts (local corrections, Ewald's short range, self terms) use the base kernel only; the smooth
remainder is added to Ewald's long-range multiplier, as a local sum, or through `SmoothConvolution`.

```julia
H = 0.3     # 3D Laplace over a layer of depth H: tanh(kH)/(2k)
K = SymbolKernel(k -> tanh(k * H) / (2k); base = LaplaceKernel3D(), scale = H, outputs = (:value,),
                 remainder = k -> -1 / (k * (exp(2k * H) + 1)))
K(Vec2(0.1, 0.2))             # 1/(4πρ) + R(ρ)
kernel_remainder(K, 0.5)      # R alone
E = Evaluator(LaplaceKernel3D(), ad; remainder = K)
```

## Conditions

- **The base** must match the symbol at large ``k`` (so ``\Delta`` decays) and at small ``k`` (so ``k\,\Delta`` is
  integrable). The constructor checks the small-``k`` limit.
- **`remainder`** gives ``\Delta`` in a stable form when the plain difference cancels.
- **``\Delta \sim k^{-4}``** at ``k = 0`` has a gradient only up to a multiple of ``r``; `regularize = true` handles
  it for the `:gradient` output.
- **Algebraic decay** (a screened kernel, ``\Delta \sim k^{-3}``) gives ``R`` a cone or logarithm at ``\rho = 0``.
  The constructor detects it (`K.decay === :algebraic`) and extends ``k_{\max}``. Use the `SymbolKernel` itself as
  the kernel: its near corrections then cover the whole kernel, and Ewald splits the remainder by a weight
  ([Fast sums](@ref method-fast-sums)).

`cached_kernel(build, key)` keeps a table per key for the session.
