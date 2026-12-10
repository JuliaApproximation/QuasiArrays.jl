vec_layout(lay, _) = error("overload vec_layout(::$(typeof(lay)), _)")


"""
    vec(a::AbstractQuasiMatrix)

reshapes a quasi-matrix into quasi-vector. The axes of the resulting
quasi-vector depends on the axes of the quasi-matrix: if the axes are
`(ax, Base.OneTo(1))` or `(Base.OneTo(1), ax)` then the unary dimension is dropped.
If the axes are both continuous then it may form a quasi-vector defined on the rectangle,
if MultivariateOrthogonalPolynomials.jl is loaded.
"""
vec(a::AbstractQuasiMatrix) = vec_layout(MemoryLayout(a), a)


reshape(parent::AbstractQuasiArray{T,N}, ndims::Val{N}) where {T,N} = parent
function reshape(parent::AbstractQuasiArray, ndims::Val{N}) where N
    reshape(parent, rdims(Val(N), axes(parent)))
end


reshape_layout(lay, a, dims...) = error("overload reshape_layout(::$(typeof(lay)), _, dims...)")


"""
   reshape(a::AbstractQuasiVector)

will reshape a quasi-vector defined on a rectangle to a quasi-matrix.
"""
reshape(a::AbstractQuasiArray, dims...) = reshape_layout(MemoryLayout(a), a, dims...)

struct ReshapedQuasiArray{T,N,P<:AbstractQuasiArray{T},AX<:Tuple,I<:AbstractArray{<:CartesianIndex,N}} <: AbstractQuasiArray{T,N}
    parent::P
    axes::AX
    parentindices::I
end

reshape(A::AbstractQuasiArray, dim::Int, dims::Int...) = reshape(A, (dim, dims...))

function reshape_layout(_, A::AbstractQuasiArray, dims::Dims)
    any(<(0), dims) && throw(ArgumentError("dimensions must be nonnegative, got $dims"))
    dims == size(A) && return A
    indices = reshape(CartesianIndices(size(A)), dims)
    ReshapedQuasiArray(A, _reshape_axes(A, dims), indices)
end

_reshape_axes(A::AbstractQuasiArray, dims::Dims) = map(OneTo, dims)

function _reshape_axes(v::AbstractQuasiVector, dims::Dims{N}) where N
    # Keep the vector's axis when a dimension retains its length.
    d = findlast(==(length(v)), dims)
    ntuple(i -> i == d ? axes(v, 1) : OneTo(dims[i]), Val(N))
end

parent(A::ReshapedQuasiArray) = A.parent
axes(A::ReshapedQuasiArray) = A.axes
size(A::ReshapedQuasiArray) = size(A.parentindices)
dataids(A::ReshapedQuasiArray) = dataids(parent(A))
unaliascopy(A::ReshapedQuasiArray) = ReshapedQuasiArray(unaliascopy(parent(A)), axes(A), A.parentindices)

_reshape_position(ax::AbstractUnitRange, i) = Int(i - first(ax)) + 1
function _reshape_position(ax, i)
    labels = convert(AbstractVector, ax)
    findfirst(isequal(i), labels) - firstindex(labels) + 1
end

_reshape_coordinate(ax::AbstractUnitRange, i) = first(ax) + i - 1
@inline function _reshape_coordinate(ax, i)
    labels = convert(AbstractVector, ax)
    @inbounds labels[firstindex(labels) + i - 1]
end

@inline _reshape_parent_indices(A::ReshapedQuasiArray, I::CartesianIndex) =
    map(_reshape_coordinate, axes(parent(A)), Tuple(I))

@inline function _reshape_parent_indices(A::ReshapedQuasiArray, I::Tuple)
    positions = map(_reshape_position, axes(A), I)
    @inbounds _reshape_parent_indices(A, A.parentindices[positions...])
end

@propagate_inbounds function getindex(A::ReshapedQuasiArray{<:Any,N}, i::Int) where N
    N == 1 && return _getindex(indextype(A), A, (i,))
    index = A.parentindices[i]
    @inbounds parent(A)[_reshape_parent_indices(A, index)...]
end

@propagate_inbounds function setindex!(A::ReshapedQuasiArray{<:Any,N}, value, i::Int) where N
    N == 1 && return _setindex!(indextype(A), A, value, (i,))
    index = A.parentindices[i]
    @inbounds parent(A)[_reshape_parent_indices(A, index)...] = value
    A
end

@propagate_inbounds function _getindex(::Type{IND}, A::ReshapedQuasiArray, I::IND) where IND
    @boundscheck checkbounds(A, I...)
    @inbounds parent(A)[_reshape_parent_indices(A, I)...]
end

@propagate_inbounds function _setindex!(::Type{IND}, A::ReshapedQuasiArray, value, I::IND) where IND
    @boundscheck checkbounds(A, I...)
    @inbounds parent(A)[_reshape_parent_indices(A, I)...] = value
    A
end
