# This file is based on a part of Julia. License is MIT: https://julialang.org/license

import Base: permutedims, permutedims!
export PermutedDimsQuasiArray

# Some day we will want storage-order-aware iteration, so put perm in the parameters
struct PermutedDimsQuasiArray{T,N,perm,iperm,AA<:AbstractQuasiArray} <: AbstractQuasiArray{T,N}
    parent::AA

    function PermutedDimsQuasiArray{T,N,perm,iperm,AA}(data::AA) where {T,N,perm,iperm,AA<:AbstractQuasiArray}
        (isa(perm, NTuple{N,Int}) && isa(iperm, NTuple{N,Int})) || error("perm and iperm must both be NTuple{$N,Int}")
        isperm(perm) || throw(ArgumentError(string(perm, " is not a valid permutation of dimensions 1:", N)))
        all(map(d->iperm[perm[d]]==d, 1:N)) || throw(ArgumentError(string(perm, " and ", iperm, " must be inverses")))
        new(data)
    end
end

"""
    PermutedDimsQuasiArray(A, perm) -> B

Given an AbstractQuasiArray `A`, create a view `B` such that the
dimensions appear to be permuted. Similar to `permutedims`, except
that no copying occurs (`B` shares storage with `A`).

Use `permutedims(A, perm)` to obtain a copy with the same axis order.

# Examples
```jldoctest
julia> A = QuasiMatrix([1 2; 3 4], [0.0, 0.5], [10, 30]);

julia> B = PermutedDimsQuasiArray(A, (2, 1));

julia> B[30, 0.5] == A[0.5, 30]
true
```
"""
function PermutedDimsQuasiArray(data::AbstractQuasiArray{T,N}, perm) where {T,N}
    length(perm) == N || throw(ArgumentError(string(perm, " is not a valid permutation of dimensions 1:", N)))
    iperm = invperm(perm)
    PermutedDimsQuasiArray{T,N,(perm...,),(iperm...,),typeof(data)}(data)
end

Base.parent(A::PermutedDimsQuasiArray) = A.parent
Base.size(A::PermutedDimsQuasiArray{T,N,perm}) where {T,N,perm} = genperm(size(parent(A)), perm)
Base.axes(A::PermutedDimsQuasiArray{T,N,perm}) where {T,N,perm} = genperm(axes(parent(A)), perm)

Base.similar(A::PermutedDimsQuasiArray, T::Type, dims::Base.Dims) = similar(parent(A), T, dims)

function copy(A::PermutedDimsQuasiArray{T,0}) where T
    dest = QuasiArray{T,0}(undef, ())
    dest[] = A[]
    dest
end


@inline function _getindex(::Type{IND}, A::PermutedDimsQuasiArray{T,N,perm,iperm}, I::IND) where {T,N,perm,iperm,IND}
    @boundscheck checkbounds(A, I...)
    @inbounds val = getindex(A.parent, genperm(I, iperm)...)
    val
end
@inline function _setindex!(::Type{IND}, A::PermutedDimsQuasiArray{T,N,perm,iperm}, val, I::IND) where {T,N,perm,iperm,IND}
    @boundscheck checkbounds(A, I...)
    @inbounds setindex!(A.parent, val, genperm(I, iperm)...)
    val
end

@inline genperm(I::NTuple{N,Any}, perm::Dims{N}) where {N} = ntuple(d -> I[perm[d]], Val(N))

"""
    permutedims(A::AbstractQuasiArray, perm)

Copy `A` with its axes and entries reordered according to `perm`.
"""
permutedims(A::AbstractQuasiArray, perm) = copy(PermutedDimsQuasiArray(A, perm))

permutedims(A::AbstractQuasiMatrix) = PermutedDimsQuasiArray(A, (2,1))
permutedims(v::AbstractQuasiVector{<:Real}) = v'
permutedims(v::AbstractQuasiVector{<:Number}) = transpose(v)

"""
    permutedims(v::AbstractQuasiVector)

Reshape `v` into a one-row quasi-matrix whose column axis is the axis of `v`.
The result shares storage with `v` and leaves its entries unchanged.
"""
permutedims(v::AbstractQuasiVector) = reshape(v, (1, length(v)))


## diagonal special case
permutedims(D::Diagonal{<:Any,<:SubArray{<:Any,1,<:AbstractQuasiArray}}) = D
