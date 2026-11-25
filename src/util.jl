# Point layouts shared by the kernels, fast sums and evaluators.

"""Points as a 2 × N matrix (one column per point)."""
points2xN(x::AbstractVector{Vec2}) = (m = zeros(2, length(x)); for (i, v) in enumerate(x); m[1, i] = v[1]; m[2, i] = v[2]; end; m)
"""The columns of a 2 × N (or larger) matrix as `Vec2`s; the inverse of `points2xN`."""
vec2s(m::AbstractMatrix) = [Vec2(m[1, i], m[2, i]) for i in axes(m, 2)]
"""Points of the plane z = 0 as a 3 × N matrix (the layout of the FMM3D library)."""
function points3xN(v::AbstractVector{Vec2})
    A = zeros(3, length(v))
    @inbounds for i in eachindex(v)
        A[1, i] = v[i][1]; A[2, i] = v[i][2]
    end
    A
end
