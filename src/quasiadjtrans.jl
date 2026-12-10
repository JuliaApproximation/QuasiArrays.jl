# This file is a part of Julia. License is MIT: https://julialang.org/license



### basic definitions (types, aliases, constructors, abstractarray interface, sundry similar)

# note that QuasiAdjoint and QuasiTranspose must be able to wrap not only vectors and matrices
# but also factorizations, rotations, and other linear algebra objects, including
# user-defined such objects. so do not restrict the wrapped type.
struct QuasiAdjoint{T,S} <: AbstractQuasiMatrix{T}
    parent::S
end
struct QuasiTranspose{T,S} <: AbstractQuasiMatrix{T}
    parent::S
end

# basic outer constructors
QuasiAdjoint(A) = QuasiAdjoint{Base.promote_op(adjoint,eltype(A)),typeof(A)}(A)
QuasiTranspose(A) = QuasiTranspose{Base.promote_op(transpose,eltype(A)),typeof(A)}(A)

Base.dataids(A::Union{QuasiAdjoint, QuasiTranspose}) = Base.dataids(A.parent)
Base.unaliascopy(A::Union{QuasiAdjoint,QuasiTranspose}) = typeof(A)(Base.unaliascopy(A.parent))

# wrapping lowercase quasi-constructors
"""
    adjoint(A)

Lazy adjoint (conjugate transposition) (also postfix `'`).
Note that `adjoint` is applied recursively to elements.

This operation is intended for linear algebra usage - for general data manipulation see
[`permutedims`](@ref Base.permutedims).

# Examples
```jldoctest
julia> A = [3+2im 9+2im; 8+7im  4+6im]
2×2 Array{Complex{Int64},2}:
 3+2im  9+2im
 8+7im  4+6im

julia> adjoint(A)
2×2 QuasiAdjoint{Complex{Int64},Array{Complex{Int64},2}}:
 3-2im  8-7im
 9-2im  4-6im
```
"""
adjoint(A::AbstractQuasiVecOrMat) = QuasiAdjoint(A)

"""
    transpose(A)

Lazy transpose. Mutating the returned object should appropriately mutate `A`. Often,
but not always, yields `QuasiTranspose(A)`, where `QuasiTranspose` is a lazy transpose wrapper. Note
that this operation is recursive.

This operation is intended for linear algebra usage - for general data manipulation see
[`permutedims`](@ref Base.permutedims), which is non-recursive.

# Examples
```jldoctest
julia> A = [3+2im 9+2im; 8+7im  4+6im]
2×2 Array{Complex{Int64},2}:
 3+2im  9+2im
 8+7im  4+6im

julia> transpose(A)
2×2 QuasiTranspose{Complex{Int64},Array{Complex{Int64},2}}:
 3+2im  8+7im
 9+2im  4+6im
```
"""
transpose(A::AbstractQuasiVecOrMat) = QuasiTranspose(A)

# unwrapping lowercase quasi-constructors
adjoint(A::QuasiAdjoint) = A.parent
transpose(A::QuasiTranspose) = A.parent
adjoint(A::QuasiTranspose{<:Real}) = A.parent
transpose(A::QuasiAdjoint{<:Real}) = A.parent


# some aliases for internal convenience use
const AdjOrTrans{T,S} = Union{QuasiAdjoint{T,S},QuasiTranspose{T,S}} where {T,S}
const QuasiAdjointAbsVec{T} = QuasiAdjoint{T,<:AbstractQuasiVector}
const QuasiTransposeAbsVec{T} = QuasiTranspose{T,<:AbstractQuasiVector}
const AdjOrTransAbsVec{T} = AdjOrTrans{T,<:AbstractQuasiVector}
const AdjOrTransAbsMat{T} = AdjOrTrans{T,<:AbstractQuasiMatrix}

# for internal use below
wrapperop(A::QuasiAdjoint) = adjoint
wrapperop(A::QuasiTranspose) = transpose

# AbstractQuasiArray interface, basic definitions
length(A::AdjOrTrans) = length(A.parent)
size(v::AdjOrTransAbsVec) = (1, length(v.parent))
size(A::AdjOrTransAbsMat) = reverse(size(A.parent))
axes(v::AdjOrTransAbsVec) = (Base.OneTo(1), axes(v.parent)...)
axes(A::AdjOrTransAbsMat) = reverse(axes(A.parent))
IndexStyle(::Type{<:AdjOrTransAbsVec}) = IndexCartesian()
IndexStyle(::Type{<:AdjOrTransAbsMat}) = IndexCartesian()
@propagate_inbounds function _getindex(::Type{IND}, A::AdjOrTransAbsVec, (i,j)::IND) where IND
    @boundscheck i == 1 || throw(BoundsError(A,i,j))
    wrapperop(A)(A.parent[j])
end
@propagate_inbounds _getindex(::Type{IND}, A::AdjOrTransAbsMat, (i,j)::IND) where IND = wrapperop(A)(A.parent[j, i])
@propagate_inbounds function _setindex!(::Type{IND}, A::AdjOrTransAbsVec, x,  (i,j)::IND) where IND
    @boundscheck i == 1 || throw(BoundsError(A,i,j))
    (setindex!(A.parent, wrapperop(A)(x), j); A)
end
@propagate_inbounds _setindex!(::Type{IND}, A::AdjOrTransAbsMat, x,  (i,j)::IND) where IND = (setindex!(A.parent, wrapperop(A)(x), j, i); A)
# AbstractQuasiArray interface, additional definitions to retain wrapper over vectors where appropriate
@propagate_inbounds _getindex(::Type{Tuple{IND1,IND2}}, v::AdjOrTransAbsVec, (i,j)::Tuple{Colon,AbstractArray{IND2}}) where {IND1,IND2} = wrapperop(v)(v.parent[j])
@propagate_inbounds _getindex(v::AdjOrTransAbsVec, ::Colon, ::Colon) = wrapperop(v)(v.parent[:])

# conversion of underlying storage
convert(::Type{QuasiAdjoint{T,S}}, A::QuasiAdjoint) where {T,S} = QuasiAdjoint{T,S}(convert(S, A.parent))
convert(::Type{QuasiTranspose{T,S}}, A::QuasiTranspose) where {T,S} = QuasiTranspose{T,S}(convert(S, A.parent))

# for vectors, the semantics of the wrapped and unwrapped types differ
# so attempt to maintain both the parent and wrapper type insofar as possible
similar(A::AdjOrTransAbsVec) = wrapperop(A)(similar(A.parent))
similar(A::AdjOrTransAbsVec, ::Type{T}) where {T} = wrapperop(A)(similar(A.parent, Base.promote_op(wrapperop(A), T)))
# for matrices, the semantics of the wrapped and unwrapped types are generally the same
# and as you are allocating with similar anyway, you might as well get something unwrapped
similar(A::AdjOrTrans) = similar(A.parent, eltype(A), axes(A))
similar(A::AdjOrTrans, ::Type{T}) where {T} = similar(A.parent, T, axes(A))
similar(A::AdjOrTrans, ::Type{T}, dims::Dims{N}) where {T,N} = similar(A.parent, T, dims)

# sundry basic definitions
parent(A::AdjOrTrans) = A.parent
vec(v::AdjOrTransAbsVec) = v.parent

cmp(A::AdjOrTransAbsVec, B::AdjOrTransAbsVec) = cmp(parent(A), parent(B))
isless(A::AdjOrTransAbsVec, B::AdjOrTransAbsVec) = isless(parent(A), parent(B))

### concatenation
# preserve QuasiAdjoint/QuasiTranspose wrapper around vectors
# to retain the associated semantics post-concatenation
hcat(avs::Union{Number,QuasiAdjointAbsVec}...) = _adjoint_hcat(avs...)
hcat(tvs::Union{Number,QuasiTransposeAbsVec}...) = _transpose_hcat(tvs...)
_adjoint_hcat(avs::Union{Number,QuasiAdjointAbsVec}...) = adjoint(vcat(map(adjoint, avs)...))
_transpose_hcat(tvs::Union{Number,QuasiTransposeAbsVec}...) = transpose(vcat(map(transpose, tvs)...))
typed_hcat(::Type{T}, avs::Union{Number,QuasiAdjointAbsVec}...) where {T} = adjoint(typed_vcat(T, map(adjoint, avs)...))
typed_hcat(::Type{T}, tvs::Union{Number,QuasiTransposeAbsVec}...) where {T} = transpose(typed_vcat(T, map(transpose, tvs)...))
# otherwise-redundant definitions necessary to prevent hitting the concat methods in sparse/sparsevector.jl
hcat(avs::QuasiAdjoint{<:Any,<:Vector}...) = _adjoint_hcat(avs...)
hcat(tvs::QuasiTranspose{<:Any,<:Vector}...) = _transpose_hcat(tvs...)
hcat(avs::QuasiAdjoint{T,Vector{T}}...) where {T} = _adjoint_hcat(avs...)
hcat(tvs::QuasiTranspose{T,Vector{T}}...) where {T} = _transpose_hcat(tvs...)
# TODO unify and allow mixed combinations


### higher order functions
# preserve QuasiAdjoint/QuasiTranspose wrapper around vectors
# to retain the associated semantics post-map/broadcast
#
# note that the caller's operation f operates in the domain of the wrapped vectors' entries.
# hence the adjoint->f->adjoint shenanigans applied to the parent vectors' entries.
map(f, avs::QuasiAdjointAbsVec...) = adjoint(map((xs...) -> adjoint(f(adjoint.(xs)...)), parent.(avs)...))
map(f, tvs::QuasiTransposeAbsVec...) = transpose(map((xs...) -> transpose(f(transpose.(xs)...)), parent.(tvs)...))


### linear algebra

(-)(A::QuasiAdjoint)   = QuasiAdjoint(  -A.parent)
(-)(A::QuasiTranspose) = QuasiTranspose(-A.parent)

## multiplication *

# QuasiAdjoint/QuasiTranspose-vector * vector
dot(a::AbstractQuasiArray, b::AbstractQuasiArray) = ArrayLayouts.dot(a, b)
@inline copy(d::Dot{<:Any,<:Any,<:AbstractQuasiArray,<:AbstractQuasiArray}) = dot_size(size(d.A,1), d.A, d.B)
dot_size(sz, a, b) = Base.invoke(dot, NTuple{2,Any}, a, b)


*(u::QuasiAdjointAbsVec, v::AbstractQuasiVector) = dot(u.parent, v)
*(u::QuasiTransposeAbsVec{T}, v::AbstractQuasiVector{T}) where {T<:Real} = dot(u.parent, v)
function *(u::QuasiTransposeAbsVec, v::AbstractQuasiVector)
    @boundscheck axes(u,2) == axes(v,1) || throw(DimensionMismatch())
    return sum(@inbounds(u.parent[k]*v[k]) for k in axes(v,1))
end
# vector * QuasiAdjoint/QuasiTranspose-vector
*(u::AbstractQuasiVector, v::AdjOrTransAbsVec) = broadcast(*, u, v)
# QuasiAdjoint/QuasiTranspose-vector * QuasiAdjoint/QuasiTranspose-vector
# (necessary for disambiguation with fallback methods in linalg/matmul)
*(u::QuasiAdjointAbsVec, v::QuasiAdjointAbsVec) = throw(MethodError(*, (u, v)))
*(u::QuasiTransposeAbsVec, v::QuasiTransposeAbsVec) = throw(MethodError(*, (u, v)))

# AdjOrTransAbsVec{<:Any,<:AdjOrTransAbsVec} is a lazy conj vectors
# We need to expand the combinations to avoid ambiguities
(*)(u::QuasiTransposeAbsVec, v::QuasiAdjointAbsVec{<:Any,<:QuasiTransposeAbsVec}) =
    sum(uu*vv for (uu, vv) in zip(u, v))
(*)(u::QuasiAdjointAbsVec,   v::QuasiAdjointAbsVec{<:Any,<:QuasiTransposeAbsVec}) =
    sum(uu*vv for (uu, vv) in zip(u, v))
(*)(u::QuasiTransposeAbsVec, v::QuasiTransposeAbsVec{<:Any,<:QuasiAdjointAbsVec}) =
    sum(uu*vv for (uu, vv) in zip(u, v))
(*)(u::QuasiAdjointAbsVec,   v::QuasiTransposeAbsVec{<:Any,<:QuasiAdjointAbsVec}) =
    sum(uu*vv for (uu, vv) in zip(u, v))

# Views of QuasiAdjoint/QuasiTranspose of quasi-matrices, e.g. rows of quasi-matrices, are arrays.
# Send * through mul. Otherwise LinearAlgebra's generic * allocates the result with similar
# before calling mul!, which never finishes for infinite arrays.
const SubAdjOrTransQuasiVector{T} = SubArray{T,1,<:AdjOrTransAbsMat}
const SubAdjOrTransQuasiMatrix{T} = SubArray{T,2,<:AdjOrTransAbsMat}

*(A::AbstractMatrix, B::SubAdjOrTransQuasiVector) = mul(A, B)
*(A::AbstractMatrix, B::SubAdjOrTransQuasiMatrix) = mul(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::AbstractVector) = mul(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::AbstractMatrix) = mul(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::SubAdjOrTransQuasiVector) = mul(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::SubAdjOrTransQuasiMatrix) = mul(A, B)

# disambiguation with ArrayLayouts, LinearAlgebra, FillArrays and StaticArrays
for Typ in (:LayoutMatrix, :(Adjoint{<:Any,<:LayoutMatrix}), :(Transpose{<:Any,<:LayoutMatrix}),
            :(Symmetric{<:Any,<:LayoutMatrix}), :(Hermitian{<:Any,<:LayoutMatrix}),
            :(SubArray{<:Any,2,<:LinearAlgebra.AdjOrTrans{<:Any,<:LayoutMatrix}}), :(Diagonal{<:Any,<:LayoutVector}))
    @eval begin
        *(A::$Typ, B::SubAdjOrTransQuasiVector) = mul(A, B)
        *(A::$Typ, B::SubAdjOrTransQuasiMatrix) = mul(A, B)
        *(A::SubAdjOrTransQuasiMatrix, B::$Typ) = mul(A, B)
    end
end
*(A::SubAdjOrTransQuasiMatrix, B::LayoutVector) = mul(A, B)
for Typ in (:Diagonal, :(LinearAlgebra.AbstractTriangular), :(FillArrays.AbstractFill{<:Any,2}), :(StaticArrays.StaticMatrix))
    @eval *(A::$Typ, B::SubAdjOrTransQuasiVector) = mul(A, B)
end

*(A::FillArrays.AbstractZeros{<:Any,2}, B::SubAdjOrTransQuasiVector) = FillArrays.mult_zeros(A, B)
*(A::FillArrays.AbstractZeros{<:Any,2}, B::SubAdjOrTransQuasiMatrix) = FillArrays.mult_zeros(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::FillArrays.AbstractZeros{<:Any,1}) = FillArrays.mult_zeros(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::FillArrays.AbstractZeros{<:Any,2}) = FillArrays.mult_zeros(A, B)
*(A::SubAdjOrTransQuasiMatrix, B::LinearAlgebra.AdjOrTrans{<:Any,<:FillArrays.AbstractZeros{<:Any,1}}) = A * permutedims(parent(B))
*(A::LinearAlgebra.AdjointAbsVec{<:Any,<:FillArrays.AbstractZeros{<:Any,1}}, B::SubAdjOrTransQuasiMatrix) = (B' * A')'
*(A::LinearAlgebra.TransposeAbsVec{<:Any,<:FillArrays.AbstractZeros{<:Any,1}}, B::SubAdjOrTransQuasiMatrix) = transpose(transpose(B) * transpose(A))

# row vector times view
*(A::LinearAlgebra.AdjOrTransAbsVec, B::SubAdjOrTransQuasiVector) = mul(A, B)
*(A::LinearAlgebra.AdjointAbsVec{<:Number}, B::SubAdjOrTransQuasiVector{<:Number}) = mul(A, B)
*(A::LinearAlgebra.TransposeAbsVec{T}, B::SubAdjOrTransQuasiVector{T}) where T<:Real = mul(A, B)
*(A::LinearAlgebra.AdjointAbsVec, B::SubAdjOrTransQuasiMatrix) = mul(A, B)
*(A::LinearAlgebra.TransposeAbsVec, B::SubAdjOrTransQuasiMatrix) = mul(A, B)
for Mod in (:Adjoint, :Transpose)
    @eval begin
        *(A::$Mod{<:Any,<:LayoutVector}, B::SubAdjOrTransQuasiVector) = mul(A, B)
        *(A::$Mod{<:Number,<:LayoutVector}, B::SubAdjOrTransQuasiVector{<:Number}) = mul(A, B)
        *(A::$Mod{<:Any,<:LayoutVector}, B::SubAdjOrTransQuasiMatrix) = mul(A, B)
    end
end
*(A::Transpose{T,<:LayoutVector}, B::SubAdjOrTransQuasiVector{T}) where T<:Real = mul(A, B)
*(A::Transpose{T,<:LayoutVector{T}}, B::SubAdjOrTransQuasiVector{T}) where T<:Real = mul(A, B)

## pseudoinversion
pinv(v::QuasiAdjointAbsVec, tol::Number = 0) = pinv(v.parent, tol).parent
pinv(v::QuasiTransposeAbsVec, tol::Number = 0) = pinv(conj(v.parent)).parent


## left-division \
\(u::AdjOrTransAbsVec, v::AdjOrTransAbsVec) = pinv(u) * v


## right-division \
/(u::QuasiAdjointAbsVec, A::AbstractQuasiMatrix) = adjoint(adjoint(A) \ u.parent)
/(u::QuasiTransposeAbsVec, A::AbstractQuasiMatrix) = transpose(transpose(A) \ u.parent)
/(u::QuasiAdjointAbsVec, A::QuasiTranspose{<:Any,<:AbstractQuasiMatrix}) = adjoint(conj(A.parent) \ u.parent) # technically should be adjoint(copy(adjoint(copy(A))) \ u.parent)
/(u::QuasiTransposeAbsVec, A::QuasiAdjoint{<:Any,<:AbstractQuasiMatrix}) = transpose(conj(A.parent) \ u.parent) # technically should be transpose(copy(transpose(copy(A))) \ u.parent)


function adjoint(M::Mul)
    Mul(reverse(adjoint.(M.args))...)
end

==(A::QuasiAdjoint, B::QuasiAdjoint) = parent(A) == parent(B)


adjointlayout(::Type, ::QuasiArrayLayout) = QuasiArrayLayout()
transposelayout(::QuasiArrayLayout) = QuasiArrayLayout()

MemoryLayout(::Type{QuasiTranspose{T,P}}) where {T,P} = transposelayout(MemoryLayout(P))
MemoryLayout(::Type{QuasiAdjoint{T,P}}) where {T,P} = adjointlayout(T, MemoryLayout(P))

call(::ApplyLayout{typeof(*)}, V::QuasiAdjoint) = *
call(::ApplyLayout{typeof(*)}, V::QuasiTranspose) = *
arguments(LAY::ApplyLayout{typeof(*)}, V::QuasiAdjoint) = reverse(adjoint.(arguments(LAY, V')))
arguments(LAY::ApplyLayout{typeof(*)}, V::QuasiTranspose) = reverse(transpose.(arguments(LAY, V')))

call(lay::BroadcastLayout, At::QuasiTranspose) = call(lay, transpose(At))
call(lay::BroadcastLayout, At::QuasiAdjoint{<:Real}) = call(lay, At')


# This is used in ContinuumArrays.jl to ensure x' is lazy
BroadcastStyle(::Type{<:QuasiAdjoint{<:Any,<:Inclusion}}) = LazyQuasiArrayStyle{2}()
BroadcastStyle(::Type{<:QuasiTranspose{<:Any,<:Inclusion}}) = LazyQuasiArrayStyle{2}()



###
# broadcast support
###

arguments(b::BroadcastLayout, A::QuasiAdjoint) = map(_adjoint, arguments(b, parent(A)))
arguments(b::BroadcastLayout, A::QuasiTranspose) = map(_transpose, arguments(b, parent(A)))


###
# adjoint concat support
###

arguments(::ApplyLayout{typeof(vcat)}, A::QuasiAdjoint) = map(adjoint, arguments(ApplyLayout{typeof(hcat)}(), parent(A)))
arguments(::ApplyLayout{typeof(hcat)}, A::QuasiAdjoint) = map(adjoint, arguments(ApplyLayout{typeof(vcat)}(), parent(A)))
arguments(::ApplyLayout{typeof(vcat)}, A::QuasiTranspose) = map(transpose, arguments(ApplyLayout{typeof(hcat)}(), parent(A)))
arguments(::ApplyLayout{typeof(hcat)}, A::QuasiTranspose) = map(transpose, arguments(ApplyLayout{typeof(vcat)}(), parent(A)))


copy(M::Mul{ApplyLayout{typeof(vcat)},QuasiArrayLayout}) = vcat((arguments(vcat, M.A) .* Ref(M.B))...)


###
# show/summary
###

for shw in (:show, :summary)
    @eval begin
        function $shw(io::IO, Ac::QuasiAdjoint)
            print(io, "adjoint(")
            $shw(io, parent(Ac))
            print(io, ")")
        end
        function $shw(io::IO, Ac::QuasiTranspose)
            print(io, "transpose(")
            $shw(io, parent(Ac))
            print(io, ")")
        end
    end
end