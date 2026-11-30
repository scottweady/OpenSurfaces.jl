# The data behind the figures of the Examples page (the scripts examples/charged_plates.jl, free_surface_plates.jl,
# vibrating_plate.jl, at their settings), as CSV files in docs/figures/data/. Included at the end of make_data.jl, or
# run alone (about a minute, 8 threads):
#   julia -t 8 --project=docs docs/figures/examples_data.jl          (from the package root)
if !@isdefined(csv)
    using OpenSurfaces, LinearAlgebra, Printf
    using OpenSurfaces: SpecialFunctions
    const DATA = joinpath(@__DIR__, "data")
    mkpath(DATA)
    cell(v) = v isa AbstractString ? "\"" * v * "\"" : string(v)
    csv(name, header, rows) = open(joinpath(DATA, name), "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(cell.(r), ","))
        end
        println("wrote data/", name, " (", length(rows), " rows)")
    end
end

# outlines of parametrized curves, for the plots: (curve, x, y)
outline_rows(curves) = [(c, γ(θ)[1], γ(θ)[2]) for (c, γ) in enumerate(curves) for θ in range(0, 2π; length=241)]

# ---- charged plates (examples/charged_plates.jl) -------------------------------------------------------------------
t0 = time()
let p = 8, kw = (; tol=1e-4, lfs_factor=3)
    cc(c, r) = θ -> c + r * Vec2(cos(θ), sin(θ))
    square(c, a) = θ -> c + a * Vec2(cos(θ), sin(θ)) / (cos(θ)^8 + sin(θ)^8)^(1 / 8)
    curves = [cc(Vec2(-2.4, 0.3), 1.0), θ -> Vec2(0.4 + 1.1cos(θ), -0.2 + 0.7sin(θ)), cc(Vec2(0.55, -0.15), 0.3),
              square(Vec2(2.9, 0.4), 0.9)]
    disc = discretize_curve(curves[1], p; kw...)
    ell, hole = discretize_curves(curves[2:3], p; kw...)
    sq = discretize_curve(curves[4], p; kw...)
    _, ad, _ = build_mesh([[disc], [ell, reverse_curve(hole)], [sq]], p; coarse_interior=true)
    F = lu(evaluator_matrix(Evaluator(Laplace3D(), ad; fast=:direct)))
    C = zeros(3, 3); σ2 = nothing
    for j in 1:3
        φ = zeros(length(ad)); φ[drop_nodes(ad, j)] .= 1
        σ̃ = F \ φ
        j == 2 && (σ2 = σ̃ .* ad.wfac)
        for i in 1:3
            C[i, j] = sum(ad.w[drop_nodes(ad, i)] .* σ̃[drop_nodes(ad, i)])
        end
    end
    csv("plates_density.csv", ("x", "y", "sigma"), [(x[1], x[2], s) for (x, s) in zip(ad.x, σ2)])
    csv("plates_capacitance.csv", ("i", "j", "C"), [(i, j, C[i, j]) for i in 1:3 for j in 1:3])
    csv("plates_curves.csv", ("curve", "x", "y"), outline_rows(curves))
    @printf("charged plates: %d nodes, %.0f s\n", length(ad), time() - t0)
end

# ---- plates on a free surface (examples/free_surface_plates.jl) ----------------------------------------------------
t0 = time()
let p = 8
    circ(c) = θ -> c + Vec2(cos(θ), sin(θ))
    spin(x, c) = Vec2(-(x[2] - c[2]), x[1] - c[1])      # e_z × (x − c)
    cross2(a, b) = a[1] * b[2] - a[2] * b[1]
    function torques(ad, cs)
        nd = node_drop(ad)
        u = [spin(x, cs[nd[i]]) for (i, x) in enumerate(ad.x)]
        f̃ = deinterleave(evaluator_matrix(Evaluator(Stokeslet3D(), ad; fast=:direct)) \ interleave(u))
        [sum(ad.w[i] * cross2(ad.x[i] - cs[d], f̃[i]) for i in drop_nodes(ad, d)) for d in eachindex(cs)], f̃
    end
    _, ad1, _ = build_mesh(discretize_curve(circ(Vec2(0, 0)), p), p; coarse_interior=true)
    T1 = torques(ad1, [Vec2(0, 0)])[1][1]
    centre(g) = (1 + g / 2) * Vec2(0, 1)
    function pair(g)
        c = centre(g)
        discs = discretize_curves([circ(-c), circ(c)], p)
        build_mesh([[discs[1]], [discs[2]]], p; coarse_interior=true)[2], [-c, c]
    end
    rows = []
    for g in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
        ad, cs = pair(g)
        push!(rows, (g, torques(ad, cs)[1][1] / T1))
    end
    csv("freesurface_torque.csv", ("gap", "torque_ratio"), rows)
    g = 0.5; c = centre(g)
    ad, cs = pair(g)
    f̃ = torques(ad, cs)[2]
    xs = range(-3.5, 3.5; length=281); ys = range(-3.5, 3.5; length=281)
    grid = [Vec2(x, y) for y in ys for x in xs]
    on = [min(norm(q - c), norm(q + c)) < 1 for q in grid]
    off = findall(q -> min(norm(q - c), norm(q + c)) > 1.01, grid)
    u = fill(Vec2(NaN, NaN), length(grid))
    u[on] = [spin(q, norm(q - c) < 1 ? c : -c) for q in grid[on]]   # the plates rotate rigidly
    u[off] = Evaluator(Stokeslet3D(), ad; targets=grid[off])(f̃)
    csv("freesurface_field.csv", ("x", "y", "ux", "uy"), [(q[1], q[2], v[1], v[2]) for (q, v) in zip(grid, u)])
    csv("freesurface_curves.csv", ("curve", "x", "y"), outline_rows([circ(-c), circ(c)]))
    @printf("free-surface plates: %.0f s\n", time() - t0)
end

# ---- a vibrating plate (examples/vibrating_plate.jl) ---------------------------------------------------------------
t0 = time()
let p = 8
    function pressure(ad, k, v)
        S = Evaluator(Laplace3D(), ad; density=:smooth)
        R = ComplexEvaluator(r -> (ρ = norm(r); ρ == 0 ? im * k / 2π : (cis(k * ρ) - 1) / (2π * ρ)), ad; density=:smooth)
        -im * k * (2 .* S(v) .+ R * complex.(v))
    end
    g = gl_rule(64)
    struve1(x) = 2x / π * sum(w * cos(θ)^2 * sin(x * sin(θ)) for (θ, w) in zip(π / 4 .* (g.x .+ 1), π / 4 .* g.w))
    Zex(ka) = 1 - SpecialFunctions.besselj1(2ka) / ka - im * struve1(2ka) / ka
    _, ad, _ = build_mesh(discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p), p; coarse_interior=true)
    sw = smooth_weights(ad); v = ones(length(ad))
    rows = []
    for k in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
        Z = sum(sw .* pressure(ad, k, v)) / π
        push!(rows, (k, real(Z), imag(Z)))
    end
    csv("piston_impedance.csv", ("ka", "re", "im"), rows)
    csv("piston_exact.csv", ("ka", "re", "im"), [(ka, real(Zex(ka)), imag(Zex(ka))) for ka in range(0.05, 8.5; length=400)])
    star = θ -> (1 + 0.3cos(5θ)) * Vec2(cos(θ), sin(θ))
    _, ads, _ = build_mesh(discretize_curve(star, p; tol=1e-4, lfs_factor=3), p; coarse_interior=true)
    k = 8.0
    ps = pressure(ads, k, ones(length(ads)))
    csv("star_pressure.csv", ("x", "y", "abs_p"), [(x[1], x[2], abs(q)) for (x, q) in zip(ads.x, ps)])
    csv("star_curves.csv", ("curve", "x", "y"), outline_rows([star]))
    sws = smooth_weights(ads)
    D(θ, φ) = sum(sws .* cis.(-k * sin(θ) .* (cos(φ) .* getindex.(ads.x, 1) .+ sin(φ) .* getindex.(ads.x, 2))))
    θs = range(0, π / 2; length=46); φs = range(0, 2π; length=145)
    csv("star_farfield.csv", ("theta", "phi", "abs_D"), [(θ, φ, abs(D(θ, φ))) for θ in θs for φ in φs])
    @printf("vibrating plate: %.0f s\n", time() - t0)
end
