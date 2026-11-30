# [Installation](@id start-install)

```julia
using Pkg
Pkg.add(url = "https://github.com/scottweady/OpenSurfaces.jl")
```

Julia 1.12 or later. The fast sums and the quadrature are threaded, so start Julia with threads (`julia -t 8`).

The tests run from the package root with `julia -t 8 --project -e 'using Pkg; Pkg.test()'`.
