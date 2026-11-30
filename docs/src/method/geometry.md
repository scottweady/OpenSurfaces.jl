# [Geometry](@id method-geometry)

## Conventions

``\Omega`` lies in the plane ``z = 0``, and points are `Vec2`. ``\Gamma`` has ``\Omega`` on its left: outer curves
counterclockwise, holes clockwise. ``n = (\tau_2, -\tau_1)`` is the outward normal, ``\tau`` the tangent, and
``\kappa > 0`` where ``\Omega`` is convex.

## Boundary panels

`discretize_curve(γ, p)` cuts a 2π-periodic ``\gamma(\theta)`` into panels, each the degree ``p - 1`` interpolant at
``p`` Gauss–Legendre nodes (`CurvePanel`). A panel is bisected until

- its last two Legendre coefficients are below `tol` × its length;
- it is no longer than `maxlen`, `lencap(x)` and `lfs_factor` × the local feature size;
- its neighbours differ from it in length by at most a factor 2.

The local feature size combines curvature and thickness,

```math
\mathrm{lfs}(x) = \min\Big(\frac{1}{|\kappa(x)|},\ \tfrac12 \min\{|x - y| : y \in \Gamma,\ n(x)\cdot n(y) < 0\}\Big).
```

`discretize_curves` treats the curves of a domain together and also limits each panel to `gap_factor` × its
distance to the other curves. `BoundaryDisc` holds the nodes, weights, tangents, normals and curvatures.

## The area mesh

Every area panel is a ruled quadrilateral over ``(s, t) \in [-1, 1]^2``,

```math
x(s, t) = \tfrac12(1 - t)\,B(s) + \tfrac12(1 + t)\,T(s),
```

with a ``p \times p`` tensor grid of nodes (``s`` fastest) and weights ``w = w_s w_t J``. `build_mesh` builds it in
three parts.

### The edge layer

One edge panel sits on each boundary panel, with ``t = -1`` on ``\Gamma`` and a straight top
between inner vertices ``w_k = v_k - h_k n_k``. The strip width is

```math
h_k = \min\big(\text{strip\_factor} \cdot \min(L_{k-1}, L_k),\ \text{thick\_factor} \cdot \mathrm{lfs}(v_k)\big)
```

(defaults 0.25 and 0.35). It is then shrunk locally until every edge panel has a positive Jacobian and the inner
polygon ``W`` is simple and clear of ``\Gamma``. If that fails, the error asks for a finer boundary.

### The edge weight

The solution of a first-kind equation on an open surface behaves like ``d^{-1/2}`` at the edge.
On the edge panels a density is written

```math
\mu = \tilde\mu\,(1 + t)^{-1/2},
```

with ``\tilde\mu`` a polynomial in ``\sigma = \sqrt{(1 + t)/2}``, which holds both the ``d^{k-1/2}`` and ``d^k``
terms of the edge expansion. The ``t``-rule (`SqrtRule1D`) is Gauss–Legendre in ``\sigma``. With `edge_sqrt = false`,
``\tilde\mu`` is a polynomial in ``t`` with a Gauss–Jacobi rule instead. `ad.wfac` is ``(1 + t)^{-1/2}`` on these
*weighted* panels and 1 elsewhere.

### Edge profiles

Some densities have other edge terms, such as the ``d^{1/2}\log d`` term in the tangential force
of a film driven along its edge. `build_mesh(…; tw)` puts a known profile ``\psi(d/\ell)`` into the weight. A
`TangentialEdgeWeight` applies it to the tangential component only,

```math
\mu = (1 + t)^{-1/2}\left[(\tilde\mu\cdot n)\,n + \psi(d/\ell)\,(\tilde\mu\cdot\tau)\,\tau\right],
\qquad d = \tfrac{1 + t}{2}\,h(s),
```

and works with tensor kernels only. A `ScalarEdgeWeight` applies it to every component,

```math
\mu = (1 + t)^{-1/2}\,\psi(d/\ell)\,\tilde\mu,
\qquad \psi(x) \approx x^{\beta}\,(1 + c_1 x\log x + c_2 x) \quad (x < x_0),
```

and works with any real kernel. With ``\beta = 1/2`` it cancels the ``d^{-1/2}``, giving a bounded density.
In both, ``\tilde\mu`` keeps the basis of the default weight (a polynomial in ``\sigma``), so the profile need only
carry the terms that basis lacks.

Both tabulate ``\psi`` on geometric panels ``[x_0 2^{k-1}, x_0 2^k]``, with the head series below ``x_0`` and a power
tail above. `with_scale(ψ, ℓ)` rescales the profile. `point_density(ad, μ̃)` gives ``\mu`` at the nodes and
`source_strengths(ad, μ̃)` the far-field sources. See [Limits](@ref limits-edge-profiles).

### The interior

Gmsh meshes the polygon ``W`` with sizes graded away from it and recombines the triangles into
quadrilaterals; leftovers are split into three quadrilaterals each. `coarse_interior = true` halves the number of
edges on ``W``, giving coarser panels next to the strip.

A domain with holes is one *drop* with several curves. Several drops are meshed one by one and concatenated
(`drop_panels(ad, i)`, `drop_curves(bd, i)`). `mesh_quality` reports Jacobian and aspect ratios.

## Smooth densities

A density smooth up to ``\Gamma`` converges only algebraically with the weighted rule. With `density = :smooth`, an
evaluator integrates it on an unweighted copy of the mesh instead. `interpolate_nodal` evaluates the panel
interpolant at any points.
