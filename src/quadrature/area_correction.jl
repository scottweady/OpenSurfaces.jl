# Area quadrature (area_quad.jl): local weights of one (target, panel) pair, the spatial lookup of near panels,
# boundary targets, and the assembly of the sparse correction matrix (`area_correction`).

# ---------------------------------------------------------------------------------------
# Single (target, panel) local weights
# ---------------------------------------------------------------------------------------

_wrap_kernel(K) = hasmethod(K, Tuple{Int,Vec2}) ? K : ((i, r) -> K(r))

"""
Compute into wk.W the local weights of panel k for target x0. `on` = (s0,t0) if the target
lies on the panel (closed square), otherwise `nothing` (adaptive boxes).
"""
function _local_weights!(wk::_AQWork{V}, ad::AreaDisc, k::Int, kern::F, it::Int, x0::Vec2, on,
                         opts::AreaQuadOpts, P::Panel=ad.panels[k]) where {F,V}
    fill!(wk.W, zero(V))
    rt = trule(ad, k)
    wk.twon = ad.tw !== nothing && P.weighted
    wk.twon && (wk.tw = ad.tw)
    if on === nothing
        _boxes!(wk, P, ad.rs, rt, kern, it, x0, opts)
    elseif _is_pv(kern)              # a Calderón–Zygmund kernel: principal value (area_pv.jl)
        s0 = Float64(on[1]); t0 = Float64(on[2])
        _pv_check(P, s0, t0)
        wk.pv = true; wk.pvS = zero(V)
        _polar!(wk, P, ad.rs, rt, kern, it, x0, s0, t0, opts)
        wk.pv = false
        _pv_fix!(wk, P, ad.rs, rt, kern, x0, s0, t0, opts)
    else
        _polar!(wk, P, ad.rs, rt, kern, it, x0, Float64(on[1]), Float64(on[2]), opts)
    end
    wk.W
end

"""
    area_local_weights(ad, k, x0, K; on=:auto, tol=DEFAULT_TOL, opts=nothing, itarg=0)

Accurate local weights of panel `k` for the target `x0`: a vector of p² 2×2 blocks W[m],
in the node order of `panel_nodes(ad,k)`, such that ∫_panel K(x0 − y) μ(y) dA ≈ Σ_m W[m] μ̃_m.
`K` is K(r) or K(i, r) (then called with i = `itarg`). `on`: `(s0,t0)` if x0 = x(s0,t0) lies
on the panel, `nothing` if it does not, `:auto` to detect it.
"""
function area_local_weights(ad::AreaDisc, k::Int, x0::Vec2, K; on=:auto, tol=DEFAULT_TOL,
                            opts=nothing, itarg::Int=0)
    opts = opts === nothing ? AreaQuadOpts(ad.p; tol=tol) : opts
    kern = _wrap_kernel(K)
    if on === :auto
        fl, s0, t0 = _on_panel(ad.panels[k], x0, panel_diameter(ad.panels[k]))
        on = fl ? (s0, t0) : nothing
    end
    wk = _AQWork(ad.p, max(opts.qmax_box, opts.qmax_v))
    W = _local_weights!(wk, ad, k, kern, itarg, x0, on, opts, _trim_panel(ad.panels[k]))
    p = ad.p
    [SMatrix{2,2,Float64,4}(Tuple(W[i, j])) for j in 1:p for i in 1:p]
end

# ---------------------------------------------------------------------------------------
# Spatial lookup of near panels
# ---------------------------------------------------------------------------------------

struct _PanelGrid
    lo::Vec2
    h::Float64
    nx::Int
    ny::Int
    cells::Vector{Vector{Int32}}
end

function _PanelGrid(cen::Vector{Vec2}, rad::Vector{Float64})
    n = length(cen)
    lo = Vec2(minimum(c[1] - r for (c, r) in zip(cen, rad)), minimum(c[2] - r for (c, r) in zip(cen, rad)))
    hi = Vec2(maximum(c[1] + r for (c, r) in zip(cen, rad)), maximum(c[2] + r for (c, r) in zip(cen, rad)))
    h = max(sort(rad)[cld(n, 2)], 1e-300) * 1.0
    span = hi - lo
    nx = clamp(ceil(Int, span[1] / h), 1, 4096); ny = clamp(ceil(Int, span[2] / h), 1, 4096)
    h = max(span[1] / nx, span[2] / ny) * (1 + 1e-12)
    cells = [Int32[] for _ in 1:nx*ny]
    for k in 1:n
        c = cen[k]; r = rad[k]
        i1 = clamp(floor(Int, (c[1] - r - lo[1]) / h) + 1, 1, nx); i2 = clamp(floor(Int, (c[1] + r - lo[1]) / h) + 1, 1, nx)
        j1 = clamp(floor(Int, (c[2] - r - lo[2]) / h) + 1, 1, ny); j2 = clamp(floor(Int, (c[2] + r - lo[2]) / h) + 1, 1, ny)
        for j in j1:j2, i in i1:i2
            push!(cells[i+(j-1)*nx], Int32(k))
        end
    end
    _PanelGrid(lo, h, nx, ny, cells)
end

function _near_panels!(out::Vector{Int32}, g::_PanelGrid, x::Vec2, cen, rad)
    empty!(out)
    i = floor(Int, (x[1] - g.lo[1]) / g.h) + 1
    j = floor(Int, (x[2] - g.lo[2]) / g.h) + 1
    (1 <= i <= g.nx && 1 <= j <= g.ny) || return out
    for k in g.cells[i+(j-1)*g.nx]
        norm(x - cen[k]) < rad[k] && push!(out, k)
    end
    sort!(out)
    out
end

# ---------------------------------------------------------------------------------------
# Boundary (Γ) targets
# ---------------------------------------------------------------------------------------

"""
    boundary_target_info(ad, bd) -> Vector{Tuple{Int,Vec2}}

For each node of the boundary discretization `bd`, the edge panel k whose bottom edge
(t = −1) contains it and its parameters (s0, −1). Entry (0, ·) if none is found.
Use as `area_correction(ad, K; targets=bd.x, target_info=boundary_target_info(ad, bd))`.
"""
function boundary_target_info(ad::AreaDisc, bd::BoundaryDisc)
    info = Vector{Tuple{Int,Vec2}}(undef, length(bd.x))
    byb = Dict{Int,Vector{Int}}()
    for (k, P) in enumerate(ad.panels)
        P.weighted && P.bpanel > 0 && push!(get!(byb, P.bpanel, Int[]), k)
    end
    for b in 1:npanels(bd), (i, s) in enumerate(bd.rule.x)
        idx = (b - 1) * bd.p + i
        x0 = bd.x[idx]
        info[idx] = (0, Vec2(0.0, -1.0))
        for k in get(byb, b, Int[])
            P = ad.panels[k]
            # bottom curve B(s): 1D Newton from the boundary parameter
            ss = s
            for _ in 1:30
                xb, dxb = legendre_eval(P.B, ss)
                Δ = dot(dxb, x0 - xb) / dot(dxb, dxb)
                ss += Δ
                abs(Δ) < 1e-15 && break
            end
            xb = legendre_eval(P.B, ss)[1]
            if abs(ss) <= 1 + 1e-12 && norm(xb - x0) <= 1e-11 * panel_diameter(P)
                info[idx] = (k, Vec2(clamp(ss, -1.0, 1.0), -1.0))
                break
            end
        end
    end
    info
end

# ---------------------------------------------------------------------------------------
# Assembly of the correction matrix
# ---------------------------------------------------------------------------------------

"""
    area_correction(ad, K; targets=nothing, target_info=nothing, tol=DEFAULT_TOL,
                    near_factor=nothing, opts=nothing, detect_on_panel=true,
                    transposed=false, stats=nothing, upsampling=nothing, keep=nothing,
                    ncomp=nothing) -> SparseMatrixCSC  (or a Vector of them, with `ncomp`)

Sparse correction C (2Nt × 2N, interleaved) such that, for the area potential
u(xᵢ) = ∫_Ω K(xᵢ − y) μ(y) dA_y,

    u(xᵢ) ≈ Σ_{j ≠ i} K(xᵢ − x_j) w_j μ̃_j + (C μ̃)ᵢ          (smooth rule as in the FMM).

* `targets === nothing`: targets are the area nodes; the smooth-rule self term (j = i) is
  excluded (it is 0 in the FMM).
* `targets::Vector{Vec2}`: arbitrary targets; the smooth rule includes all j (except
  sources coinciding exactly with the target). `target_info[i] = (k, (s0,t0))` declares that
  target i lies on panel k at parameters (s0,t0) (e.g. Γ nodes: `boundary_target_info`);
  k = 0 means no information. With `detect_on_panel=true` targets lying on other near panels
  (shared sides/corners) are detected automatically by a Newton solve.
* `K`: K(r)::SMatrix{2,2} or the target-dependent K(i, r) (i = target index), e.g. a
  traction kernel with the normal of target i.
* `ncomp = M`: K returns M scalar components instead (an `SVector{M}`, a tuple of length M, or a
  number for M = 1), and the result is a vector of M scalar corrections Cᶜ (Nt × N, one row per
  target, one column per source node), all from one pass: the rules depend on the geometry only.
  They share one sparsity pattern (the same `colptr` and `rowval` arrays). Each equals the
  correction of the scalar kernel Kᶜ alone (bit for bit, up to the fused multiply–adds the compiler
  may choose for a different M).
* `transposed=true` returns Cᵀ (2N × 2Nt; with `ncomp`, N × Nt each), which is what is
  assembled internally (saves a copy).
* `stats`: optional Dict to receive statistics (pairs, kernel evaluations, nnz).
* `upsampling::AreaUpsampling`: the far field is evaluated from the upsampled rule instead of
  the nodes; the corrections subtract the upsampled smooth weights and the near radius shrinks.
* `keep(i, k)::Bool`: correct only the near (target, panel) pairs it accepts; the others keep
  the smooth rule (e.g. only pairs from different drops).
"""
function area_correction(ad::AreaDisc, K; targets=nothing, target_info=nothing, tol::Real=DEFAULT_TOL,
                         near_factor=nothing, opts=nothing, detect_on_panel::Bool=true,
                         transposed::Bool=false, stats=nothing, upsampling=nothing, keep=nothing,
                         ncomp::Union{Nothing,Integer}=nothing)
    if near_factor === nothing && upsampling !== nothing
        # smooth q-point rule: needed distance from the Bernstein-ellipse estimate with q
        ρ = (1 / tol)^(1 / (2upsampling.q))
        near_factor = _near_floor((1 + (ρ - 1 / ρ) / 2) / sqrt(2))
    end
    # (a new binding: reassigning the keyword would box it in the threaded closures below)
    qo = opts === nothing ? AreaQuadOpts(ad.p; tol=tol, near_factor=near_factor) : opts
    kern = _wrap_kernel(K)
    ad.tw === nothing || (ncomp === nothing && upsampling === nothing) ||
        throw(ArgumentError("area_correction: an edge weight needs the 2×2 form without upsampling"))
    _is_pv(kern) && (ad.tw !== nothing || ncomp !== nothing) &&
        throw(ArgumentError("area_correction: a GradientKernel (principal value) needs the 2×2 form (no `ncomp`) on " *
                            "a mesh without a tangential edge weight"))
    _is_pv(kern) && target_info !== nothing && any(ti -> ti[1] > 0 && ti[2][2] <= -1, target_info) &&
        throw(ArgumentError("area_correction: a GradientKernel (principal value) takes no targets on Γ"))
    selfmode = targets === nothing
    X = selfmode ? ad.x : collect(Vec2, targets)
    geo = _near_setup(ad, X, qo, selfmode, target_info, keep)
    if ncomp === nothing
        return _correction_pass(Val(0), ad, kern, X, geo, qo, selfmode, target_info, detect_on_panel, upsampling,
                                transposed, stats)
    end
    ncomp >= 1 || throw(ArgumentError("area_correction: ncomp ≥ 1"))
    _correction_pass(Val(Int(ncomp)), ad, _Components{Int(ncomp),typeof(kern)}(kern), X, geo, qo, selfmode,
                     target_info, detect_on_panel, upsampling, transposed, stats)
end

# panel geometry (center, circumradius, diameter, trimmed copies) and the near panels of every target
function _near_setup(ad::AreaDisc, X::Vector{Vec2}, qo::AreaQuadOpts, selfmode::Bool, target_info, keep)
    p2 = ad.p^2; np = npanels(ad); Nt = length(X)
    cen = Vector{Vec2}(undef, np); crad = zeros(np); diam = zeros(np)
    for (k, P) in enumerate(ad.panels)
        c = panel_center(P); cen[k] = c
        r = 0.0
        for m in 0:15
            τ = -1 + m / 8
            for (s, t) in ((τ, -1.0), (1.0, τ), (-τ, 1.0), (-1.0, -τ))
                r = max(r, norm(panel_map(P, s, t)[1] - c))
            end
        end
        crad[k] = r; diam[k] = panel_diameter(P)
    end
    nrad = qo.near_factor .* crad
    if ad.tw !== nothing
        # tangentially weighted panels: the smooth tangential weights are exact to degree p − 1 only (not 2p − 1), so
        # the smooth rule needs ρ² where the Gauss rule needs ρ: near_factor = (1 + d)/√2, d = (ρ − 1/ρ)/2
        d = sqrt(2) * qo.near_factor - 1; ρ = d + sqrt(d^2 + 1); ρw = ρ^2
        nfw = (1 + (ρw - 1 / ρw) / 2) / sqrt(2)
        for (k, P) in enumerate(ad.panels)
            P.weighted && (nrad[k] = nfw * crad[k])
        end
    end
    tpan = [_trim_panel(P) for P in ad.panels]
    grid = _PanelGrid(cen, nrad)
    near = Vector{Vector{Int32}}(undef, Nt)
    Threads.@threads for i in 1:Nt
        out = Int32[]
        _near_panels!(out, grid, X[i], cen, nrad)
        if selfmode
            k0 = (i - 1) ÷ p2 + 1
            insorted(k0, out) || (push!(out, Int32(k0)); sort!(out))
        elseif target_info !== nothing && target_info[i][1] > 0
            k0 = target_info[i][1]
            insorted(k0, out) || (push!(out, Int32(k0)); sort!(out))
        end
        keep === nothing || filter!(k -> keep(i, Int(k)), out)
        near[i] = out
    end
    (; cen, crad, diam, tpan, near)
end

# Local weights of the pair (target i, panel k) minus the smooth rule's (the nodes, or the upsampled points), in wk.W
function _pair_weights!(wk::_AQWork{V}, ad::AreaDisc, kern::F, i::Int, x0::Vec2, k::Int, geo, qo, selfmode::Bool,
                        target_info, detect_on_panel::Bool, upsampling) where {V,F}
    p = ad.p; p2 = p * p
    P = ad.panels[k]
    on = nothing
    jself = 0
    if selfmode
        if (i - 1) ÷ p2 + 1 == k
            on = (ad.st[i][1], ad.st[i][2]); jself = i
        end
    else
        if target_info !== nothing && target_info[i][1] == k
            on = (target_info[i][2][1], target_info[i][2][2])
        elseif detect_on_panel && norm(x0 - geo.cen[k]) <= 1.05geo.crad[k]
            fl, s0, t0 = _on_panel(P, x0, geo.diam[k])
            fl && (on = (s0, t0))
        end
    end
    W = _local_weights!(wk, ad, k, kern, i, x0, on, qo, geo.tpan[k])
    base = (k - 1) * p2
    if upsampling !== nothing
        # subtract the upsampled smooth rule: Σ_u K(x0 − y_u) ω_u ℓ_l(y_u)
        q2 = upsampling.q^2
        I_ = P.weighted ? upsampling.Iw : upsampling.Iu
        ub = (k - 1) * q2
        for u in 1:q2
            r = x0 - upsampling.x[ub+u]
            (r[1] == 0 && r[2] == 0) && continue
            Ks = _kv(V, kern(i, r), upsampling.w[ub+u])
            for jj in 1:p, ii in 1:p
                c = I_[u, ii + (jj - 1) * p]
                W[ii, jj] -= c * Ks
            end
        end
    else
        for jj in 1:p, ii in 1:p
            j = base + ii + (jj - 1) * p
            j == jself && continue
            r = x0 - ad.x[j]
            if !(selfmode && j == i) && (r[1] != 0 || r[2] != 0)
                W[ii, jj] -= ad.tw === nothing ? _kv(V, kern(i, r), ad.w[j]) :
                                               _kv(V, SMatrix{2,2,Float64,4}(kern(i, r)) * source_weight(ad, j), 1.0)
            end
        end
    end
    W
end

_acc_type(::Val{0}) = SVector{4,Float64}
_acc_type(::Val{M}) where {M} = SVector{M,Float64}

# pass 2: the weights of every pair. Val(0): the 2×2 form, interleaved (2N × 2Nt); Val(M): M scalar corrections
# (N × Nt each) on one pattern
function _correction_pass(::Val{M}, ad::AreaDisc, kern::F, X, geo, qo, selfmode, target_info, detect_on_panel,
                          upsampling, transposed, stats) where {M,F}
    p = ad.p; p2 = p * p; N = length(ad); Nt = length(X)
    near = geo.near
    nb = M == 0 ? 2 : 1                            # columns per target, entries per node in a column
    colptr = Vector{Int}(undef, nb * Nt + 1)
    colptr[1] = 1
    for i in 1:Nt, c in 1:nb
        colptr[nb*(i-1)+c+1] = colptr[nb*(i-1)+c] + nb * p2 * length(near[i])
    end
    nnzt = colptr[end] - 1
    rowval = Vector{Int}(undef, nnzt)
    nzval = [Vector{Float64}(undef, nnzt) for _ in 1:max(M, 1)]
    nthr = Threads.nthreads()
    nextt = Threads.Atomic{Int}(1)
    npts = Threads.Atomic{Int}(0)
    qmx = max(qo.qmax_box, qo.qmax_v)
    Threads.@threads for _ in 1:nthr
        wk = _AQWork{_acc_type(Val(M))}(p, qmx)
        while true
            i = Threads.atomic_add!(nextt, 1)
            i > Nt && break
            x0 = X[i]
            for (m, k) in enumerate(near[i])
                k = Int(k)
                W = _pair_weights!(wk, ad, kern, i, x0, k, geo, qo, selfmode, target_info, detect_on_panel, upsampling)
                base = (k - 1) * p2
                if M == 0
                    pos1 = colptr[2i-1]; pos2 = colptr[2i]; nz = nzval[1]
                    for jj in 1:p, ii in 1:p
                        l = ii + (jj - 1) * p
                        j = base + l
                        w11, w21, w12, w22 = W[ii, jj]
                        off = ((m - 1) * p2 + (l - 1)) * 2
                        # column 2i-1 (row component 1 of C): entries (2j-1, 2j) ← W[1,1], W[1,2]
                        rowval[pos1+off] = 2j - 1; nz[pos1+off] = w11
                        rowval[pos1+off+1] = 2j; nz[pos1+off+1] = w12
                        rowval[pos2+off] = 2j - 1; nz[pos2+off] = w21
                        rowval[pos2+off+1] = 2j; nz[pos2+off+1] = w22
                    end
                else
                    pos = colptr[i] + (m - 1) * p2
                    for jj in 1:p, ii in 1:p
                        l = ii + (jj - 1) * p
                        rowval[pos+l-1] = base + l
                        w = W[ii, jj]
                        for c in 1:M
                            nzval[c][pos+l-1] = w[c]
                        end
                    end
                end
            end
        end
        Threads.atomic_add!(npts, wk.npts)
    end
    if stats !== nothing
        stats[:pairs] = sum(length, near)
        stats[:kernel_evals] = npts[]
        stats[:nnz] = nnzt
    end
    if M == 0
        Ct = SparseMatrixCSC(2N, 2Nt, colptr, rowval, nzval[1])
        return transposed ? Ct : copy(transpose(Ct))
    end
    Cts = [SparseMatrixCSC(N, Nt, colptr, rowval, nzval[c]) for c in 1:M]
    transposed && return Cts
    # Cᶜ = (Cᶜᵀ)ᵀ: one transpose of the pattern (a permutation), applied to every component
    perm = SparseMatrixCSC(N, Nt, colptr, rowval, collect(1.0:nnzt))
    Pt = copy(transpose(perm))
    idx = round.(Int, Pt.nzval)
    [SparseMatrixCSC(Nt, N, Pt.colptr, Pt.rowval, nzval[c][idx]) for c in 1:M]
end
