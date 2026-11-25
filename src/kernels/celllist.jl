# Cell lists for neighbor search within a cutoff radius, and the chunked threaded loop that uses them (the
# short-range parts of the Ewald sums, the evaluator's local sums).

function _cell_list(src, rc)
    lo = reduce((a, b) -> min.(a, b), src)
    cell(p) = (floor(Int, (p[1] - lo[1]) / rc), floor(Int, (p[2] - lo[2]) / rc))
    cells = Dict{Tuple{Int,Int},Vector{Int}}()
    for (j, y) in enumerate(src)
        push!(get!(cells, cell(y), Int[]), j)
    end
    cells, cell
end

function _neighbors!(out::Vector{Int}, x, src, cells, cell, rc2, skip::Int)
    empty!(out)
    (ci, cj) = cell(x)
    for di in -1:1, dj in -1:1
        lst = get(cells, (ci + di, cj + dj), nothing)
        lst === nothing && continue
        for j in lst
            j == skip && continue
            r = x - src[j]; ρ2 = r[1]^2 + r[2]^2
            (ρ2 < rc2 && ρ2 > 0) && push!(out, j)
        end
    end
    sort!(out)
end

# Threaded `f(buf, i)` over 1:n in chunks, one neighbor buffer per chunk. Not `@threads :static`
# with per-thread buffers: :static errors for the rest of the session once a threaded loop has
# been interrupted (Julia leaves its threaded-region flag set).
function _chunked_foreach(f, n::Int)
    nchunk = max(1, min(n, 8 * Threads.nthreads()))
    @sync for rng in Iterators.partition(1:n, cld(max(n, 1), nchunk))
        Threads.@spawn (b = Int[]; for i in rng; f(b, i); end)
    end
end
