# Code map

Which functions of `src/` each feature runs. On the left are the kernels `Evaluator` sums and the options that apply
to them (S: Stokeslet3D, L: Laplace3D, 2: Laplace2D, B: BiharmonicGradient2D, M: ModHelmholtz2D, C: a
function, Γ: line sources). Each setting is a small run under line coverage, changed from the base case
(`Evaluator(Stokeslet3D(), ad)` on the unit disc at p = 8) in one setting only. On the right is `src/` by directory,
one dot per function. Links join a setting to the functions it runs beyond those of the setting it is compared with
(the underlined mark). Hover for details; click a directory to open it.

```@raw html
<div class="codemap" data-var="CODEMAP" data-src="codemap_data.js"></div>
```

The map shows only what these runs reach and may lag the code (the date and commit are under it). Regenerate it with
`julia --project=docs docs/codemap.jl` (about three minutes).

## Layout

| Path | |
|:--|:--|
| `src/OpenSurfaces.jl` | the module docstring (the kernel contract), `DEFAULT_TOL`, includes, the FFTW threads fix in `__init__`, exports |
| `src/geometry/` | `panels.jl` (`Vec2`, panel rules, `CurvePanel`, `BoundaryDisc`, `AreaDisc`, drop and curve accessors), `boundary.jl` (`discretize_curve`, `discretize_curves`, `reverse_curve`, `local_feature_size`), `mesh.jl` (`build_mesh` by Gmsh, `film_drops`, `mesh_quality`), `interpolate.jl` (`interpolate_nodal`), `panel_sides.jl` (`PanelSides`, `panel_sides`) |
| `src/kernels/` | `kernels.jl` (Stokes kernels `Stokeslet3D`, `FilmStokeslet`, `StokesTraction2D` and their point formulas `G2`, `G3`, `P2`, `T2`, `stress2`), `laplace.jl` (`Laplace3D` and the 2D Laplace and biharmonic kernels), `helmholtz.jl` (`ModHelmholtz2D`, `ModHelmholtzNormal2D`), `fmm.jl` (FMM2D and FMM3D Stokes wrappers, `interleave`), `symbol.jl` (`SymbolKernel`, `kernel_symbol`), `ewald.jl` (`EwaldStokes3D`, `EwaldLaplace3D`, `SmoothConvolution`), `ewald_radial2d.jl` (`RadialEwald2D`), `ewald2d.jl` (`FilmEwald`), `logsplit.jl` (`LogSplitKernel`, `log_split`, `kernel_value`, `kernel_derivative`), `gradient.jl` (`GradientKernel`) |
| `src/quadrature/` | `line_quad.jl` (`LineQuad`, line corrections, the 2D Stokes single layer and traction on Γ), `area_quad.jl` (options, workspace, the edge weight in the near rules), `area_lines.jl`, `area_polar.jl`, `area_boxes.jl`, `area_correction.jl` (`area_correction`, `area_local_weights`), `area_pv.jl` (the principal value of a `GradientKernel` on the target's panel) |
| `src/evaluators/` | `kernel_forms.jl` (`kernel_shape`), `evaluator.jl` (`Evaluator`), `far_field.jl` (its fast sums by kernel), `evaluator_matrix.jl` (`evaluator_matrix`, `local_blocks`, `panel_groups`, `mul!`), `complex.jl` (`ComplexEvaluator`), `volume.jl` (`VolumePotentials`), `torsion.jl` (`torsion_weight`) |
| `test/` | `test_geometry.jl`, `test_kernels.jl`, `test_symbol.jl`, `test_quadrature.jl`, `test_evaluator.jl`, `test_volume.jl`, `test_single_layer.jl`, `test_complex.jl`, `test_logsplit.jl`, `test_gradient.jl`, `test_panel_sides.jl`, `test_torsion.jl`; `common/` (shared references); `validation/` (convergence sweeps and timings, opt-in) |
| `examples/` | the scripts of [Solves and potentials](@ref validation-solves) (`single_layer_disc.jl`, `charged_disc.jl`, `rigid_disc.jl`, `ellipse_single_layer.jl`, `screened_kernel.jl`, `stokes2d_curve.jl`, `holes_and_drops.jl`) and of [Examples](@ref) (`charged_plates.jl`, `free_surface_plates.jl`, `vibrating_plate.jl`) |
| `docs/` | this site: `make.jl`, `src/` (the pages), `figures/` (data and plots), `codemap.jl`; `.github/workflows/Documentation.yml` builds it and publishes it to the gh-pages branch |
