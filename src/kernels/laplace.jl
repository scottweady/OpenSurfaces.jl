# Laplace kernels on the plane (r = x − y): the 3D one, 1/(4πρ) (a scalar), and the 2D Laplace and biharmonic kernels
# of the volume potentials on the film (Gomez Herrera & Weady 2026), in the 2×2 form of the quadrature routines:
#   Laplace2D              (1/2π) log ρ                         scalar, both diagonal slots
#   LaplaceGradient2D      ∇ of it, (1/2π) r/ρ²                 vector, first column
#   BiharmonicGradient2D   (1/8π) r (2 log ρ + c0),  c0 = −1 + 2κ − 2 log R: ∇ of the bilaplacian kernel
#                          (ρ²/8π)(log(ρ/R) − 1 + κ)           vector, first column
# Far field: FMM2D's Laplace FMM (`Evaluator`), or `RadialEwald2D` (fast = :ewald).

"""
    Laplace3D()

The 3D Laplace kernel on the plane, 1/(4πρ) (a scalar); symbol 1/(2k). Its `Evaluator` with `density = :smooth` is
the single layer S_Ω of a smooth density.
"""
struct Laplace3D end
@inline (::Laplace3D)(r::Vec2) = 1 / (4π * norm(r))
kernel_symbol(::Laplace3D, k) = 1 / (2k)

"""
    Laplace2D()

The 2D Laplace kernel (1/2π) log ρ (a scalar, returned as (1/2π) log ρ · I).
"""
struct Laplace2D end
@inline (::Laplace2D)(r::Vec2) = (g = log(norm(r)) / 2π; Mat2(g, 0, 0, g))

"""
    LaplaceGradient2D()

The gradient of the 2D Laplace kernel, (1/2π) r/ρ² (a vector, the first column of a `Mat2`).
"""
struct LaplaceGradient2D end
@inline (::LaplaceGradient2D)(r::Vec2) = (ρ2 = r[1]^2 + r[2]^2; Mat2(r[1] / (2π * ρ2), r[2] / (2π * ρ2), 0, 0))

"""
    BiharmonicGradient2D(; κ=0, R=1)

The gradient of the 2D biharmonic kernel (ρ²/8π)(log(ρ/R) − 1 + κ): (1/8π) r (2 log ρ + c0), c0 = −1 + 2κ − 2 log R
(a vector, the first column of a `Mat2`).
"""
struct BiharmonicGradient2D
    c0::Float64
end
BiharmonicGradient2D(; κ::Real=0.0, R::Real=1.0) = BiharmonicGradient2D(-1 + 2κ - 2log(R))
@inline function (K::BiharmonicGradient2D)(r::Vec2)
    ρ = norm(r)
    f = (ρ == 0 ? 0.0 : 2log(ρ)) + K.c0
    Mat2(r[1] * f / (8π), r[2] * f / (8π), 0, 0)
end
