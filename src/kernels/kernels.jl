# Stokes kernels of the film (2D Stokes) and the bulk (in-plane block of 3D Stokes), in two layers:
# - point formulas, plain functions of r returning a `Mat2` (or a `Vec2`), named as in the papers (G2, G3, P2, σ2, T2);
# - kernel types, the callables an `Evaluator` takes, each built on these formulas: `Stokeslet3D` (G3),
#   `FilmStokeslet` (G2 + G3), `StokesTraction2D` (T2).
#
# Normalizations, r = x − y ∈ R², ρ = |r|:
#   G3(r)       = (1/(4π μ_3D)) (I/ρ + r rᵀ/ρ³)           in-plane block of the half-space Stokeslet
#   G2(r)       = (1/(4π μ_2D)) (−log ρ I + r rᵀ/ρ²)       2D Stokeslet, log length scale 1
#   P2(r)⋅f     = (1/(2π)) (r⋅f)/ρ²                        2D Stokeslet pressure
#   σ2(r)[f]    = −(1/π) r rᵀ (r⋅f)/ρ⁴                     2D Stokeslet stress (μ_2D-independent)
#   T2(r,n) f   = σ2(r)[f] n = −(1/π) r (r⋅n)(r⋅f)/ρ⁴      traction at target with normal n
#
# G3 is the in-plane block of the Stokeslet of a half-space of viscosity μ_3D below a free
# surface (the full-space Stokeslet of viscosity μ_3D/2). All kernels are singular at r = 0;
# callers must exclude coincident points.

"""
    G3(r; μ_3D=1) -> Mat2

Point formula of the 3D Stokeslet (the kernel type is `Stokeslet3D`): the in-plane (2×2) block of the half-space
Stokeslet on its free surface z = 0, (1/(4π μ_3D)) (I/ρ + r rᵀ/ρ³), at r = x − y. A fluid of viscosity μ_3D below the
surface; it equals the full-space Stokeslet at viscosity μ_3D/2, so for an unbounded fluid of viscosity μ_f, pass
μ_3D = 2μ_f.
"""
@inline function G3(r::Vec2; μ_3D::Real=1.0)
    ρ2 = r[1]^2 + r[2]^2
    ρ = sqrt(ρ2)
    c = 1 / (4π * μ_3D)
    a = c / ρ
    b = c / (ρ2 * ρ)
    o = b * r[1] * r[2]
    Mat2(a + b * r[1] * r[1], o, o, a + b * r[2] * r[2])
end

"""
    G2(r; μ_2D=1) -> Mat2

Point formula of the 2D Stokeslet, (1/(4π μ_2D)) (−log ρ I + r rᵀ/ρ²) at r = x − y (log length scale 1). As an
`Evaluator` kernel: `FilmStokeslet(μ_2D, Inf)`.
"""
@inline function G2(r::Vec2; μ_2D::Real=1.0)
    ρ2 = r[1]^2 + r[2]^2
    c = 1 / (4π * μ_2D)
    a = -c * 0.5 * log(ρ2)
    b = c / ρ2
    o = b * r[1] * r[2]
    Mat2(a + b * r[1] * r[1], o, o, a + b * r[2] * r[2])
end

"""
    P2(r) -> Vec2

Point formula of the pressure of the 2D Stokeslet: a point force f at the source gives the pressure P2(r) ⋅ f =
(1/(2π)) (r⋅f)/ρ² at r = x − y (independent of μ_2D).
"""
@inline function P2(r::Vec2)
    ρ2 = r[1]^2 + r[2]^2
    r / (2π * ρ2)
end

"""
    stress2(r, f) -> Mat2

Point formula of the stress of the 2D Stokeslet (σ2 in the header): a point force f at the source gives the stress
tensor σ2(r)[f] = −(1/π) r rᵀ (r⋅f)/ρ⁴ at r = x − y (independent of μ_2D).
"""
@inline function stress2(r::Vec2, f::Vec2)
    ρ2 = r[1]^2 + r[2]^2
    c = -(r[1] * f[1] + r[2] * f[2]) / (π * ρ2 * ρ2)
    o = c * r[1] * r[2]
    Mat2(c * r[1] * r[1], o, o, c * r[2] * r[2])
end

"""
    T2(r, n) -> Mat2

Point formula of the traction of the 2D Stokeslet (the kernel type is `StokesTraction2D`): the 2×2 matrix mapping a
point force f at the source to the traction σ2(r)[f] n at a target with normal n, −(1/π) r (r⋅n) rᵀ/ρ⁴.
"""
@inline function T2(r::Vec2, n::Vec2)
    ρ2 = r[1]^2 + r[2]^2
    c = -(r[1] * n[1] + r[2] * n[2]) / (π * ρ2 * ρ2)
    o = c * r[1] * r[2]
    Mat2(c * r[1] * r[1], o, o, c * r[2] * r[2])
end

# Kernels passed to the area quadrature as callable structs, K(r) and K(i, r) (i the target): the
# quadrature is specialized on the kernel's type, and an anonymous closure is a new type at every call
# site, so the same kernel written as closures at eight sites was compiled eight times (precompile time).

"""
    Stokeslet3D(; μ_3D=1)

The 3D Stokeslet on the plane: the in-plane (2×2) block, on z = 0, of the Stokeslet of a **half-space** of viscosity
μ = `μ_3D` below a free surface at z = 0 (a force on the surface, the fluid below it):

    G(r) = (1/(4πμ)) (I/ρ + r rᵀ/ρ³),   symbol (1/(μk), 1/(2μk)),

the point formula `G3(r; μ_3D = μ)`. This is the full-space Stokeslet at viscosity μ/2 (twice the Oseen tensor at
μ): for an unbounded fluid of viscosity μ_f, pass μ_3D = 2μ_f.
"""
struct Stokeslet3D
    μ::Float64
end
Stokeslet3D(; μ_3D::Real=1.0) = Stokeslet3D(Float64(μ_3D))
@inline (K::Stokeslet3D)(r::Vec2) = G3(r; μ_3D=K.μ)
kernel_symbol(K::Stokeslet3D, k) = (1 / (K.μ * k), 1 / (2K.μ * k))

"""
    FilmStokeslet(μ_2D, μ_3D)

The film's Stokes kernel, the sum of the 2D and 3D Stokeslets G2(r; μ_2D) + G3(r; μ_3D); an infinite viscosity drops
that term (`FilmStokeslet(μ_2D, Inf)` is the 2D Stokeslet alone). For an unbounded fluid of viscosity μ_f, pass
μ_3D = 2μ_f. An `Evaluator` sums it by Ewald (`EwaldStokes3D` with `μ_2D`).
"""
struct FilmStokeslet
    μ_2D::Float64
    μ_3D::Float64
end
@inline function (K::FilmStokeslet)(r::Vec2)
    G = zero(Mat2)
    isfinite(K.μ_2D) && (G += G2(r; μ_2D=K.μ_2D))
    isfinite(K.μ_3D) && (G += G3(r; μ_3D=K.μ_3D))
    G
end
@inline (K::FilmStokeslet)(i::Int, r::Vec2) = K(r)

"""
    StokesTraction2D(n)

The traction kernel of the 2D Stokeslet at targets with normals `n`: T2(r, n[i]) at target i.
"""
struct StokesTraction2D
    n::Vector{Vec2}
end
@inline (K::StokesTraction2D)(i::Int, r::Vec2) = T2(r, K.n[i])

"""`keep` predicate of `area_correction` for several drops: target i and panel k on different drops."""
struct OtherDrop
    target_drop::Vector{Int}
    panel_drop::Vector{Int}
end
(k::OtherDrop)(i::Int, j::Int) = k.target_drop[i] != k.panel_drop[j]
