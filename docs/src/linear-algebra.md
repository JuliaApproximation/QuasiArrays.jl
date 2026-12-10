# Linear algebra

## Products and solves

A quasi-matrix has an output axis for its rows and an input axis for its
columns. For products of two quasi-arrays, the contracted axes must agree.
The input vector in `A * x` uses the column axis of `A`, and the result uses
its row axis.

```jldoctest solve
julia> using QuasiArrays

julia> A = QuasiMatrix([2.0 1.0; 0.0 4.0], [0.0, 0.5], [10, 30]);

julia> x = QuasiVector([3.0, 2.0], [10, 30]);

julia> b = A * x;

julia> axes(b, 1) == axes(A, 1)
true

julia> (b[0.0], b[0.5])
(8.0, 8.0)
```

In the solve `A \ b`, the right-hand side uses the row axis of `A`, and the
solution uses its column axis.

```jldoctest solve
julia> solution = A \ b;

julia> axes(solution, 1) == axes(A, 2)
true

julia> solution ≈ x
true
```

For dimension-wise reductions such as `sum(A; dims=1)` and
`count(>(0), A; dims=1)`, the unreduced dimensions keep their axes.
The reduced dimension gets a singleton axis.

## Structured quasi-arrays

A `QuasiDiagonal` uses a quasi-vector as its diagonal. Both matrix axes
come from the vector. For constant entries, `QuasiFill`, `QuasiZeros`, and
`QuasiOnes` represent the value and the axes without storing a dense array.

```jldoctest
julia> using QuasiArrays

julia> v = QuasiVector([2, 4, 6], 0.0:0.5:1.0);

julia> D = QuasiDiagonal(v);

julia> (D[0.5, 0.5], D[0.5, 1.0])
(4, 0)

julia> ones_on_grid = QuasiOnes(axes(v, 1));

julia> (D * ones_on_grid) == v
true
```
