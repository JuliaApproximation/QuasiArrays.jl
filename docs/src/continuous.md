# Continuous axes

`Inclusion(domain)` represents the identity function on a domain. To use an
interval domain, install `IntervalSets.jl` and construct a closed interval
with `..` from that package.

```jldoctest continuous
julia> using QuasiArrays, IntervalSets

julia> x = Inclusion(0.0..1.0);

julia> x[0.5]
0.5

julia> squared = abs2.(x);

julia> axes(squared) == axes(x)
true
```

The broadcast expression retains the domain. Evaluate it on a finite set of
coordinates to obtain a finite array of values.

```jldoctest continuous
julia> squared[[0.0, 0.5, 1.0]] == [0.0, 0.25, 1.0]
true
```

A continuous quasi-vector can also serve as the diagonal of a structured
quasi-matrix.

```jldoctest continuous
julia> D = QuasiDiagonal(x);

julia> (D[0.5, 0.5], D[0.5, 1.0])
(0.5, 0.0)
```

For function expansions, integration, and linear algebra on continuous
domains, see [ContinuumArrays.jl](https://github.com/JuliaApproximation/ContinuumArrays.jl).
