# Indexing and axes

## Labeling the dimensions

Pass one axis per dimension when constructing a `QuasiArray`. Each axis must
have the same number of entries as the corresponding dimension of the storage
array. `QuasiMatrix` and `QuasiVector` are the two- and one-dimensional forms.

```jldoctest matrix
julia> using QuasiArrays

julia> A = QuasiMatrix([1 2; 3 4], [0.0, 0.5], [10, 30]);

julia> size(A)
(2, 2)

julia> A[0.5, 30]
4

julia> A[0.5, 30] == parent(A)[2, 2]
true
```

Use `firstindex(A, d)`, `lastindex(A, d)`, or `axes(A, d)` to inspect valid
coordinates along dimension `d`. For finite quasi-arrays, `eachindex(A)`
yields indices that can be passed directly to `A`.

```jldoctest matrix
julia> (firstindex(A, 1), lastindex(A, 2))
(0.0, 30)

julia> values = [A[i] for i in eachindex(A)];

julia> values == parent(A)
true
```

## Selecting entries

When you select labels with an ordinary vector or range, the corresponding
output dimension is indexed by the positions of that selector. Use
`Inclusion` to keep the selected labels as the output axis. A view shares
storage with its parent in both cases.

```jldoctest
julia> using QuasiArrays

julia> v = QuasiVector([2, 4, 6], 0.0:0.5:1.0);

julia> positional = view(v, [0.5, 1.0]);

julia> positional[1]
4

julia> labeled = view(v, Inclusion(0.5:0.5:1.0));

julia> labeled[0.5] = 9;

julia> (positional[1], v[0.5])
(9, 9)
```

## Broadcasting and permuting dimensions

Broadcasting over a quasi-array uses its axes. For multiple operands, the
axes of matching non-singleton dimensions must agree.

```jldoctest matrix
julia> squared = A .^ 2;

julia> axes(squared) == axes(A)
true

julia> squared[0.5, 30]
16
```

Use `permutedims(A, perm)` to copy a finite quasi-array into a different axis
order. Use `PermutedDimsQuasiArray(A, perm)` for a view with that axis order.

```jldoctest matrix
julia> B = permutedims(A, (2, 1));

julia> W = PermutedDimsQuasiArray(A, (2, 1));

julia> W[30, 0.5] = 8;

julia> (B[30, 0.5], A[0.5, 30])
(4, 8)
```

Use `reshape` to change the shape of a finite quasi-array while keeping the
same elements and storage. When a vector becomes a single row, its axis
becomes the column axis.

```jldoctest
julia> using QuasiArrays

julia> labels = QuasiVector(["left", "right"], [-0.5, 1.5]);

julia> row = reshape(labels, 1, 2);

julia> axes(row, 2) == axes(labels, 1)
true

julia> row[1, 1.5]
"right"
```
