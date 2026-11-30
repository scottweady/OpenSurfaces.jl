# API reference

```@docs
OpenSurfaces
```

## Geometry

### Points, rules and Legendre series

```@docs
Vec2
Mat2
Rule1D
gl_rule
gj_rule
SqrtRule1D
weighted_rule
lagrange_row
lagrange_row!
interp_matrix
diff_matrix
legendre_P
legendre_eval
legendre_coefs
legendre_deriv_coefs
segment_coefs
points2xN
points3xN
vec2s
```

### Boundary curves

```@docs
CurvePanel
curve_eval
discretize_curve
discretize_curves
reverse_curve
local_feature_size
curve_area
curve_length
panel_length
```

### Area meshes

```@docs
build_mesh
film_drops
mesh_quality
Panel
panel_map
panel_diameter
panel_center
panel_interp_matrix
interpolate_nodal
panel_gradients
smooth_weights
unweighted_copy
to_unweighted
```

### Edge weights

```@docs
EdgeWeight
edge_psi
with_scale
edge_sqrt
edge_frame
tangential_tweights
source_weight
source_strengths
point_density
```

### Discretizations, drops and curves

```@docs
BoundaryDisc
AreaDisc
npanels
panel_nodes
trule
ndrops
drop_panels
drop_nodes
panel_drop
node_drop
ncurves
curve_panels
curve_nodes
drop_curves
cyclic_maps
```

### Panel sides

```@docs
PanelSides
panel_sides
```

## Kernels

### Closed forms

The kernel types: the callables an `Evaluator` takes, named by equation and dimension.

```@docs
Stokeslet3D
FilmStokeslet
StokesTraction2D
Laplace3D
Laplace2D
LaplaceGradient2D
BiharmonicGradient2D
ModHelmholtz2D
ModHelmholtzNormal2D
```

The point formulas of the Stokes kernels, in the papers' notation: plain functions of ``r = x - y`` that return the
2×2 block (or the pressure row), not kernels to pass to an `Evaluator`. `G3` is the formula of `Stokeslet3D`, `G2`
that of the 2D Stokeslet (`FilmStokeslet(μ_2D, Inf)`), `T2` that of `StokesTraction2D`; `P2` and `stress2` give the
pressure and the stress of the 2D Stokeslet.

```@docs
G3
G2
P2
stress2
T2
```

### Kernels from Fourier symbols

```@docs
SymbolKernel
kernel_symbol
kernel_remainder
remainder_tensor
kernel_integral
table_range
RadialTable
cached_kernel
one_minus_j0_over_z2
```

### Log-singular radial kernels

```@docs
LogSplitKernel
log_split
kernel_value
kernel_derivative
```

### Gradients of radial kernels

```@docs
GradientKernel
```

## Fast sums

```@docs
stokes2d_apply
stokes2d_direct
stokes3d_plane_apply
stokes3d_plane_direct
interleave
deinterleave
EwaldStokes3D
EwaldLaplace3D
RadialEwald2D
ewald_apply
FilmEwald
film_ewald_apply
ewald_spread
ewald_velocity
ewald_traction
ewald_velocity3d_boundary
ewald_velocity_boundary
SRMat
SmoothConvolution
smooth_apply
```

## Quadrature

### On the boundary

```@docs
LineQuad
line_near_lists
line_near_panels!
line_panel_weights!
line_correction
line_potential_eval
line_smooth_matrix
log_product_weights
stokes2d_slp_correction
stokes2d_slp_self_correction
stokes2d_slp_velocity_matrix
stokes2d_slp_eval
stokes2d_slp_traction_eval
traction_self_matrix
```

### On the area mesh

```@docs
area_correction
area_local_weights
OtherDrop
AreaQuadOpts
AreaUpsampling
upsample
boundary_target_info
panel_preimage
```

## Evaluators

```@docs
Evaluator
ComplexEvaluator
kernel_shape
evaluator_matrix
local_blocks
panel_groups
VolumePotentials
volume_grad
volume_bgrad
volume_potential
torsion_weight
```
