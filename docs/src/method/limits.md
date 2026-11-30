# Limits

## Geometry

- ``\Omega`` is flat and every target lies in its plane. There are no off-plane targets and no curved surfaces.
- ``\Gamma`` should be smooth. At a corner the density's singularity has another exponent, which the edge weight
  does not represent.
- Where two parts of ``\Gamma`` come within a gap ``g``, the panels facing it must be shorter than about ``g``. Use
  `discretize_curves` for several curves, since `build_mesh` meshes drops independently.

## [Edge profiles](@id limits-edge-profiles)

The default weight represents ``d^{-1/2}`` times a series in ``d^{1/2}`` (the ``d^{k-1/2}`` and ``d^k`` terms of the
edge expansion on a smooth ``\Gamma``). Other terms, such as ``d^{1/2}\log d`` or another exponent, converge only
algebraically. An `EdgeWeight` whose profile ``\psi(d/\ell)`` carries the term removes it
([Geometry](@ref method-geometry)). The profile is the caller's to supply, as a table. With either kind of weight:

- the smooth weights of the weighted panels are exact to degree ``p - 1`` only, so those panels get a larger near zone;
- the corrections need the 2×2 form: upsampling, `ComplexEvaluator` and `GradientKernel` are refused;
- a `TangentialEdgeWeight` takes tensor kernels only (a scalar density is refused); a `ScalarEdgeWeight` takes any
  real kernel;
- `density = :smooth` integrates on the unweighted copy, which ignores the profile;
- terms not in the profile remain, at the algebraic rate.

## Densities

An edge-singular density goes in the stored form, and a smooth one in the smooth form. Either one in the other form
converges only algebraically. Likewise `ad.w` integrates edge-singular values and `smooth_weights(ad)` smooth ones.

## Kernels

- A non-scalar kernel must declare its shape (`kernel_shape`), so a closure can only be scalar.
- Line sources with targets on ``\Gamma`` need a kernel bounded at ``r = 0`` or with a known log split.
- `Stokeslet3D` and `G3` are the **half-space** Stokeslet: for an unbounded fluid of viscosity ``\mu_f``, pass
  ``\mu_{3D} = 2\mu_f``.
- Kernels not in the [Fast sums](@ref method-fast-sums) table are summed directly, ``O(NM)``.

## Kernels from symbols

- The base is given, not extracted, and must match the symbol at both ends of ``k``.
- An algebraically decaying remainder needs ``k_{\max} \sim 1/(\text{tol}\,\kappa)`` and is refused as an Ewald
  `remainder`. Use the `SymbolKernel` itself as the kernel instead.
- Under Ewald the remainder's table must reach the long-range window (the extent plus about ``11\sigma``).
- A remainder without a far field is summed locally, which is ``O(N^2)`` when its range exceeds the film.

## Fast sums

- `FilmEwald` needs distinct area nodes, with no boundary node on an area node (true of `build_mesh`).
- An `Evaluator` of `Stokeslet3D` takes one target set; with a remainder, Ewald or direct sums only.
- `ModHelmholtzNormal2D` takes one target set.
- An Ewald plan's accuracy is fixed when it's built; only the FMMs take `eps` per call.
- `evaluator_matrix` is dense: 130 MB for the 4000-node unit disc at p = 10 with a scalar kernel.
