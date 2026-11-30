# [Quadrature](@id method-quadrature)

For each target, the local corrections replace the plain rule on its near panels by weights that integrate the
singular kernel. They are assembled once into a sparse matrix (`area_correction`, `line_correction`). The rules
depend only on the geometry and treat the kernel as a black box, so they serve every kernel, including yours.

Because the rules don't depend on the kernel, several kernels can share one pass: `area_correction(ad, K; ncomp = M)`
takes a kernel with ``M`` components, and `Evaluator((K1, K2, …), ad)` builds several evaluators at once.

## Area sources

For a target ``x`` and a panel, the weights satisfy

```math
\int_{\text{panel}} K(x - y)\,\mu(y)\,dA_y \approx \sum_m W_m\,\tilde\mu_m,
\qquad W_m = \sum_q K(x - y_q)\,\ell_m(s_q, t_q)\,\omega_q\,J(s_q, t_q),
```

with ``\ell_m`` the Lagrange basis and ``(s_q, t_q, \omega_q)`` a rule adapted to the target. A pair is near when
``|x - c_k| <`` `near_factor` ``\cdot R_k``, with `near_factor` set from ``p`` and `tol`.

### Targets on the panel

A target on the panel (at a node, side, corner or on ``\Gamma``) gets a polar rule with its apex at the target.
The panel is cut into triangles from the apex, whose Jacobian cancels ``1/\rho``. The radial rule clusters at the apex,
and the angular rule is refined toward the kernel's complex singularities, so apexes close to a side work too. On a
weighted panel the coordinates remove the ``(1 + t)^{-1/2}`` weight exactly; an edge profile ``\psi(d/\ell)`` is
evaluated in the integrand.

### Targets off the panel

These use an adaptive quadtree in ``(s, t)``, with tensor rules sized by the target's distance.
Boxes touching ``\Gamma`` on a weighted panel use the edge rule.

### Principal values

For a `GradientKernel` (``O(1/\rho^2)``) the potential on the film is a principal value. The
polar rule integrates ``K\,(\ell_m - \ell_m(x_0))``, and the constant part comes from the divergence theorem,

```math
\mathrm{PV}\!\int_{\text{panel}} \nabla_x K(x_0 - y)\,dA_y = -\int_{\partial\,\text{panel}} K(x_0 - y)\,n\,ds_y.
```

Targets on ``\Gamma`` or on a panel side are refused.

Point targets are located on their near panels by Newton's method (`panel_preimage`).

## Line sources

For a density ``\nu`` on ``\Gamma``,

```math
v(x) = \int_\Gamma K(x - y)\,\nu(y)\,ds_y.
```

### Targets off ``\Gamma``

Adaptive bisection of the near panels with Gauss–Legendre leaves.

### Targets on ``\Gamma``

The logarithm is split off, ``-\log|r(s)| = -\log|s_i - s| - \log(|r(s)|/|s_i - s|)``, and the first part is
integrated exactly against Legendre polynomials (`log_product_weights`). This needs the kernel's split
``A\log\rho + S``, known for `Laplace2D`, `ModHelmholtz2D`, the 2D Stokeslet and `LogSplitKernel`. Kernels bounded at
``r = 0`` use the adaptive weights; other unbounded kernels are refused.

### The traction

The interior traction of the 2D Stokes single layer on ``\Gamma``,

```math
T_{\Gamma\Gamma}\nu(x) = \tfrac12\nu(x) + \mathrm{PV}\!\int_\Gamma T_2(x - y, n(x))\,\nu(y)\,ds_y,
\qquad T_2(r, n)f = -\frac{1}{\pi}\frac{r\,(r\cdot n)(r\cdot f)}{\rho^4},
```

has a smooth kernel along ``\Gamma`` with diagonal limit ``-(\kappa/2\pi)\,\tau\tau^T``, so the plain rule is
spectrally accurate (`traction_self_matrix`).
