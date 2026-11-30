# Interpolation of nodal values on an area mesh at arbitrary points (locating each point in a panel by its Newton
# preimage, `panel_preimage` in src/geometry/preimage.jl).

"""
    interpolate_nodal(ad, v, pts; outside=nothing) -> values at pts

Evaluate the per-panel tensor interpolant of nodal values `v` (no edge-weight conversion) at
arbitrary points; points outside every panel get `outside`.
"""
function interpolate_nodal(ad0::AreaDisc, v0::AbstractVector{T}, pts::AbstractVector{Vec2}; outside=nothing) where {T}
    np0 = npanels(ad0); p = ad0.p; p2 = p * p
    lo = Vector{Vec2}(undef, np0); hi = Vector{Vec2}(undef, np0)
    for (k, P) in enumerate(ad0.panels)
        q = [panel_map(P, s, t)[1] for s in range(-1, 1, length=7) for t in (-1.0, 1.0)]
        append!(q, [panel_map(P, s, t)[1] for t in range(-1, 1, length=7) for s in (-1.0, 1.0)])
        a = reduce((u, w) -> min.(u, w), q); b = reduce((u, w) -> max.(u, w), q)
        pad = 0.05 * norm(b - a); lo[k] = a .- pad; hi[k] = b .+ pad
    end
    glo = reduce((u, w) -> min.(u, w), lo); ghi = reduce((u, w) -> max.(u, w), hi)
    hcell = sqrt(prod(ghi - glo) / np0)
    cell(x) = (floor(Int, (x[1] - glo[1]) / hcell), floor(Int, (x[2] - glo[2]) / hcell))
    bins = Dict{Tuple{Int,Int},Vector{Int}}()
    for k in 1:np0
        (i0, j0) = cell(lo[k]); (i1, j1) = cell(hi[k])
        for i in i0:i1, j in j0:j1
            push!(get!(bins, (i, j), Int[]), k)
        end
    end
    out = Vector{Union{T,typeof(outside)}}(undef, length(pts))
    Threads.@threads for i in eachindex(pts)
        x = pts[i]; val = outside
        for k in get(bins, cell(x), Int[])
            (all(x .>= lo[k]) && all(x .<= hi[k])) || continue
            s, t, res = panel_preimage(ad0.panels[k], x)
            (abs(s) <= 1 + 1e-9 && abs(t) <= 1 + 1e-9 && res <= 1e-9 * (1 + norm(x))) || continue
            ls = lagrange_row(ad0.rs, clamp(s, -1.0, 1.0)); lt = lagrange_row(trule(ad0, k), clamp(t, -1.0, 1.0))
            acc = zero(T); off = (k - 1) * p2
            for jj in 1:p, ii in 1:p
                acc += (ls[ii] * lt[jj]) * v0[off+ii+(jj-1)*p]
            end
            val = acc
            break
        end
        out[i] = val
    end
    out
end

"""
    panel_gradients(ad) -> (Dx, Dy)

Per-panel derivative matrices of the nodal interpolant: sparse N × N, blocks of p² × p², so that `Dx * v` and
`Dy * v` are ∂ₓ and ∂ᵧ of the tensor interpolant of the nodal values `v` on each panel, at its nodes (no edge-weight
conversion; the t-derivative is that of the panel's own t-rule, `trule(ad, k)`). Exact for values of a polynomial
of degree < p in the panel parameters (the coordinates themselves: `Dx * x = 1`).
"""
function panel_gradients(ad::AreaDisc)
    p = ad.p; p2 = p^2; Ds = diff_matrix(ad.rs)
    Is = Int[]; Js = Int[]; Vx = Float64[]; Vy = Float64[]
    Ip = Matrix(1.0I, p, p); Ms = kron(Ip, Ds)
    for (k, P) in enumerate(ad.panels)
        Mt = kron(diff_matrix(trule(ad, k)), Ip)                # node i + (j − 1)p, s fastest
        off = (k - 1) * p2
        for a in 1:p2
            st = ad.st[off+a]
            _, xs, xt, _ = panel_map(P, st[1], st[2])
            G = inv([xs[1] xs[2]; xt[1] xt[2]])               # ∇v = G (v_s, v_t)
            for b in 1:p2
                (Ms[a, b] == 0 && Mt[a, b] == 0) && continue
                push!(Is, off + a); push!(Js, off + b)
                push!(Vx, G[1, 1] * Ms[a, b] + G[1, 2] * Mt[a, b]); push!(Vy, G[2, 1] * Ms[a, b] + G[2, 2] * Mt[a, b])
            end
        end
    end
    N = length(ad.x)
    sparse(Is, Js, Vx, N, N), sparse(Is, Js, Vy, N, N)
end
