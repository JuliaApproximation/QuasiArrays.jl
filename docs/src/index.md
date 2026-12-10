# Getting started

QuasiArrays.jl represents arrays whose indices can be coordinates, irregular
grid points, or elements of a continuous domain. Each dimension has an axis
that specifies its valid indices.

Install the package from the Julia REPL.

```julia
using Pkg
Pkg.add("QuasiArrays")
```

This guide follows the development branch. To try examples from the latest
source, install directly from the repository.

```julia
Pkg.add(url="https://github.com/JuliaApproximation/QuasiArrays.jl", rev="master")
```

## A vector indexed by coordinates

A `QuasiVector` pairs ordinary vector storage with an axis. The elements of
the axis identify entries in the same order as the entries in the storage.

```jldoctest
julia> using QuasiArrays

julia> v = QuasiVector([2, 4, 6], 0.0:0.5:1.0);

julia> v[0.5]
4

julia> collect(axes(v, 1))
3-element Vector{Float64}:
 0.0
 0.5
 1.0

julia> parent(v)[2] == v[0.5]
true
```

Use [Indexing and axes](indexing.md) to create higher-dimensional quasi-arrays,
select entries, and work with views. [Linear algebra](linear-algebra.md) shows
how the axes determine the inputs and outputs of matrix operations.
[Continuous axes](continuous.md) shows how to evaluate a quasi-array defined
over an interval.
