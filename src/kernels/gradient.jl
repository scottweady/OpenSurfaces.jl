# The in-plane gradient of a radial 3D-type kernel, ∇ₓK(x − y) = K′(ρ) r/ρ (r = x − y): a Calderón–Zygmund kernel
# (O(1/ρ²) on the plane, odd), whose area potential is a principal value at targets on the film. The near
# corrections take it as such (`_pv_fix!`, src/quadrature/area_pv.jl): the polar rule integrates K (ℓ_k − ℓ_k(x0)),
# O(1/ρ), and the constant part gets the exact principal value PV ∫_P ∇ₓK dA = −∮_∂P K n ds. Far field: Ewald of
# the 3D Laplace kernel with the gradient multiplier (`EwaldLaplace3D(…; out = :gradient)`), the remainder split by
# weight as for a whole `SymbolKernel` (src/kernels/ewald.jl).

"""
    GradientKernel(LaplaceKernel3D())
    GradientKernel(K::SymbolKernel)
    GradientKernel(LaplaceKernel3D(), R::LogSplitKernel)

The in-plane gradient ∇ₓK(x − y) of a radial scalar kernel K = 1/(4πρ) + R(ρ): R = 0; R the remainder of a scalar
`SymbolKernel` with base `LaplaceKernel3D()` and the outputs `:value` and `:gradient` (K the whole kernel); or R a
real `LogSplitKernel` A(ρ) log ρ + B(ρ) (a log at ρ = 0, which a SymbolKernel's Hankel table cannot hold; valid on
[0, ρmax], which must reach the largest distance used, the Ewald window included). A vector kernel (`kernel_shape`
(2, 1)): the potential of a scalar density f is ∇ S_K[f], a principal value at targets inside a panel.
- `Evaluator(GradientKernel(…), ad; …)`: near corrections with the principal value on the target's own panel (targets
  inside a panel, not on its sides: area nodes, or points off the panel sides; not Γ), Ewald far field
  (`EwaldLaplace3D(…; out = :gradient, remainder = R)`; several densities at once through `plan` and `E(F)` with a
  matrix F). Not on a mesh with a tangential edge weight, nor in a tuple of kernels.
"""
struct GradientKernel{R}
    rem::R                       # nothing, a SymbolKernel (its remainder), or a LogSplitKernel{Float64}
    iv::Int                      # SymbolKernel: the indices of :value and :gradient in its outputs
    ig::Int
end
GradientKernel(::LaplaceKernel3D) = GradientKernel{Nothing}(nothing, 0, 0)
function GradientKernel(K::SymbolKernel)
    (!K.tensor && K.base isa LaplaceKernel3D) ||
        throw(ArgumentError("GradientKernel: a SymbolKernel must be scalar with base LaplaceKernel3D"))
    iv = findfirst(==(:value), K.outputs); ig = findfirst(==(:gradient), K.outputs)
    (iv === nothing || ig === nothing) &&
        throw(ArgumentError("GradientKernel: the SymbolKernel needs the outputs :value and :gradient"))
    GradientKernel{typeof(K)}(K, iv, ig)
end
GradientKernel(::LaplaceKernel3D, R::LogSplitKernel{Float64}) = GradientKernel{typeof(R)}(R, 0, 0)
GradientKernel(K, R...) = throw(ArgumentError("GradientKernel: LaplaceKernel3D(), a scalar SymbolKernel with base " *
                                              "LaplaceKernel3D, or LaplaceKernel3D() and a real LogSplitKernel " *
                                              "(got $(typeof(K)) $(typeof.(R)))"))

# the remainder's value R(ρ) and R′(ρ)/ρ
@inline _rem_value(::Nothing, ρ, iv) = 0.0
@inline _rem_dρ(::Nothing, ρ, ig) = 0.0
@inline _rem_value(R::SymbolKernel, ρ, iv) = kernel_remainder(R, ρ)[iv]
@inline _rem_dρ(R::SymbolKernel, ρ, ig) = kernel_remainder(R, ρ)[ig]
@inline _rem_value(R::LogSplitKernel, ρ, iv) = kernel_value(R, ρ)
@inline _rem_dρ(R::LogSplitKernel, ρ, ig) = kernel_derivative(R, ρ) / ρ

@inline function (G::GradientKernel)(r::Vec2)
    ρ2 = r[1]^2 + r[2]^2; ρ = sqrt(ρ2)
    c = -1 / (4π * ρ2 * ρ) + _rem_dρ(G.rem, ρ, G.ig)
    Mat2(c * r[1], c * r[2], 0, 0)
end
@inline (G::GradientKernel)(i::Int, r::Vec2) = G(r)

"""The scalar kernel K(ρ) of which `G` is the gradient (the principal value's boundary term)."""
@inline _radial_value(G::GradientKernel, ρ) = 1 / (4π * ρ) + _rem_value(G.rem, ρ, G.iv)

"""Whether the near corrections take the kernel's potential as a principal value (`_pv_fix!`)."""
_is_pv(K) = false
_is_pv(::GradientKernel) = true
