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

struct ReshapedQuasiRow{T,V<:AbstractQuasiVector{T}} <: AbstractQuasiMatrix{T}
    parent::V
end

function reshape_layout(_, v::AbstractQuasiVector, dims::Dims{2})
    rowdims = (1, length(v))
    dims == rowdims || throw(DimensionMismatch("expected row dimensions $rowdims, got $dims"))
    ReshapedQuasiRow(v)
end

parent(A::ReshapedQuasiRow) = A.parent
axes(A::ReshapedQuasiRow) = (OneTo(1), axes(parent(A), 1))
dataids(A::ReshapedQuasiRow) = dataids(parent(A))

@propagate_inbounds function _getindex(::Type{IND}, A::ReshapedQuasiRow, I::IND) where IND
    @boundscheck checkbounds(A, I...)
    @inbounds parent(A)[I[2]]
end

@propagate_inbounds function _setindex!(::Type{IND}, A::ReshapedQuasiRow, value, I::IND) where IND
    @boundscheck checkbounds(A, I...)
    @inbounds parent(A)[I[2]] = value
    A
end
