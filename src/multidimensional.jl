### Multidimensional iterators
module QuasiIteratorsMD
    import Base: eltype, length, size, first, last, in, getindex,
                 setindex!, IndexStyle, min, max, zero, oneunit, isless, eachindex,
                 ndims, IteratorSize, convert, show, iterate, promote_rule

    import Base: +, -, *, (:), Tuple
    import Base: simd_outer_range, simd_inner_length, simd_index
    using Base: IndexLinear, IndexCartesian, AbstractCartesianIndex, fill_to_length, tail
    using Base.Iterators: Reverse
    import Base.IteratorsMD: split
    import QuasiArrays: AbstractQuasiArray, AbstractQuasiVector, domain, AbstractQuasiOrVector
    import StaticArrays: StaticArray

    export QuasiCartesianIndex, QuasiCartesianIndices

    function _QuasiCartesianIndex end

    """
        QuasiCartesianIndex(i, j, k...)

    Combine coordinates from multiple axes into one index. On a quasi-array
    `A`, `A[QuasiCartesianIndex(i, j)]` accesses the same entry as `A[i, j]`.
    Use `Tuple(I)` to recover the coordinates.

    # Examples
    ```jldoctest
    julia> using QuasiArrays: QuasiCartesianIndex

    julia> A = QuasiMatrix([1 2; 3 4], [0.0, 0.5], [10, 30]);

    julia> I = QuasiCartesianIndex(0.5, 30);

    julia> (Tuple(I), A[I])
    ((0.5, 30), 4)
    ```
    """
    struct QuasiCartesianIndex{N,II<:Tuple} <: AbstractCartesianIndex{N}
        I::II
        global _QuasiCartesianIndex(index::NTuple{N,Any}) where N = new{N,typeof(index)}(index)
    end
    QuasiCartesianIndex(index...) = _QuasiCartesianIndex(flatten(index))
    QuasiCartesianIndex{N}(index::Vararg{Any,N}) where {N} = _QuasiCartesianIndex(index)
    # Allow passing tuples smaller than N
    QuasiCartesianIndex{N}(index...) where {N} = _QuasiCartesianIndex(fill_to_length(index, 1, Val(N)))
    QuasiCartesianIndex{N}() where {N} = _QuasiCartesianIndex(fill_to_length((), 1, Val(N)))
    QuasiCartesianIndex{N,II}(index...) where {N,II<:NTuple{N,Any}} = _QuasiCartesianIndex(convert(II, index))
    flatten(I::Tuple{}) = I
    flatten(I::Tuple{Any}) = I
    flatten(I::Tuple{<:QuasiCartesianIndex}) = I[1].I
    @inline flatten(I) = _flatten(I...)
    @inline _flatten() = ()
    @inline _flatten(i, I...)                 = (i, _flatten(I...)...)
    @inline _flatten(i::QuasiCartesianIndex, I...) = (i.I..., _flatten(I...)...)
    show(io::IO, i::QuasiCartesianIndex) = (print(io, "QuasiCartesianIndex"); show(io, i.I))

    Base.convert(::Type{QuasiCartesianIndex{N,II}}, Q::QuasiCartesianIndex) where {N,II<:Tuple} =
        QuasiCartesianIndex{N,II}(Q.I...)
    Base.convert(::Type{QuasiCartesianIndex{N,II}}, Q::QuasiCartesianIndex{1}) where {N,II<:Tuple} =
        QuasiCartesianIndex{N,II}(Q.I...)

    # length
    length(::QuasiCartesianIndex{N}) where {N} = N
    length(::Type{<:QuasiCartesianIndex{N}}) where {N} = N

    # indexing
    getindex(index::QuasiCartesianIndex, i::Integer) = index.I[i]
    Base.get(A::AbstractQuasiArray, I::QuasiCartesianIndex, default) = get(A, I.I, default)
    eltype(::Type{T}) where {T<:QuasiCartesianIndex} = eltype(fieldtype(T, :I))

    # access to index tuple
    Tuple(index::QuasiCartesianIndex) = index.I

    # equality
    Base.:(==)(a::QuasiCartesianIndex{N}, b::QuasiCartesianIndex{N}) where N = a.I == b.I

    # zeros and ones
    zero(::QuasiCartesianIndex{N}) where {N} = zero(QuasiCartesianIndex{N})
    zero(::Type{QuasiCartesianIndex{N}}) where {N} = _QuasiCartesianIndex(ntuple(x -> 0, Val(N)))
    oneunit(::QuasiCartesianIndex{N}) where {N} = oneunit(QuasiCartesianIndex{N})
    oneunit(::Type{QuasiCartesianIndex{N}}) where {N} = _QuasiCartesianIndex(ntuple(x -> 1, Val(N)))

    # arithmetic, min/max
    @inline (-)(index::QuasiCartesianIndex{N}) where {N} =
        _QuasiCartesianIndex(map(-, index.I))
    @inline (+)(index1::QuasiCartesianIndex{N}, index2::QuasiCartesianIndex{N}) where {N} =
        _QuasiCartesianIndex(map(+, index1.I, index2.I))
    @inline (-)(index1::QuasiCartesianIndex{N}, index2::QuasiCartesianIndex{N}) where {N} =
        _QuasiCartesianIndex(map(-, index1.I, index2.I))
    @inline min(index1::QuasiCartesianIndex{N}, index2::QuasiCartesianIndex{N}) where {N} =
        _QuasiCartesianIndex(map(min, index1.I, index2.I))
    @inline max(index1::QuasiCartesianIndex{N}, index2::QuasiCartesianIndex{N}) where {N} =
        _QuasiCartesianIndex(map(max, index1.I, index2.I))

    @inline (*)(a::Number, index::QuasiCartesianIndex) = _QuasiCartesianIndex(map(x->a*x, index.I))
    @inline (*)(index::QuasiCartesianIndex, a::Number) = *(a,index)

    # comparison
    @inline isless(I1::QuasiCartesianIndex{N}, I2::QuasiCartesianIndex{N}) where {N} = _isless(0, I1.I, I2.I)
    @inline function _isless(ret, I1::NTuple{N,Any}, I2::NTuple{N,Any}) where N
        newret = ifelse(ret==0, icmp(I1[N], I2[N]), ret)
        _isless(newret, Base.front(I1), Base.front(I2))
    end
    _isless(ret, ::Tuple{}, ::Tuple{}) = ifelse(ret==1, true, false)
    icmp(a, b) = ifelse(isless(a,b), 1, ifelse(a==b, 0, -1))

    # conversions
    convert(::Type{T}, index::QuasiCartesianIndex{1}) where {T} = convert(T, index[1])
    convert(::Type{T}, index::QuasiCartesianIndex) where {T<:Tuple} = convert(T, index.I)
    convert(::Type{T}, index::QuasiCartesianIndex{1}) where {T<:Tuple} = convert(T, index.I)
    convert(::Type{Any}, index::QuasiCartesianIndex{1}) = index

    # hashing
    const cartindexhash_seed = UInt == UInt64 ? 0xd60ca92f8284b8b0 : 0xf2ea7c2e
    function Base.hash(ci::QuasiCartesianIndex, h::UInt)
        h += cartindexhash_seed
        for i in ci.I
            h = hash(i, h)
        end
        return h
    end

    # nextind and prevind with QuasiCartesianIndex
    function Base.nextind(a::AbstractQuasiArray{<:Any,N}, i::QuasiCartesianIndex{N}) where {N}
        iter = QuasiCartesianIndices(axes(a))
        # might overflow
        I = inc(i.I, first(iter).I, last(iter).I)
        return I
    end
    function Base.prevind(a::AbstractQuasiArray{<:Any,N}, i::QuasiCartesianIndex{N}) where {N}
        iter = QuasiCartesianIndices(axes(a))
        # might underflow
        I = dec(i.I, last(iter).I, first(iter).I)
        return I
    end

    # Iteration over the elements of QuasiCartesianIndex cannot be supported until its length can be inferred,
    # see #23719
    Base.iterate(::QuasiCartesianIndex) =
        error("iteration is deliberately unsupported for QuasiCartesianIndex. Use `I` rather than `I...`, or use `Tuple(I)...`")

    # Iteration
    """
        QuasiCartesianIndices(A::AbstractQuasiArray)
        QuasiCartesianIndices(axes::Tuple)
        QuasiCartesianIndices(size::Dims)

    Iterate over the combinations of coordinates in a finite quasi-array or a
    tuple of axes. The first dimension varies fastest. When constructed with
    dimensions, each axis consists of the integers from one to its length.

    # Examples
    ```jldoctest
    julia> using QuasiArrays: QuasiCartesianIndices

    julia> A = QuasiMatrix([1 2; 3 4], [0.0, 0.5], [10, 30]);

    julia> indices = QuasiCartesianIndices(A);

    julia> Tuple(indices[2, 1])
    (0.5, 10)

    julia> Tuple(indices[3])
    (0.0, 30)
    ```
    """
    struct QuasiCartesianIndices{N,R<:NTuple{N,AbstractQuasiOrVector},RR<:NTuple{N,Any}} <: AbstractArray{QuasiCartesianIndex{N,RR},N}
        indices::R
    end
    QuasiCartesianIndices(nd::NTuple{N,AbstractVector}) where N =
        QuasiCartesianIndices{N,typeof(nd),Tuple{map(eltype,nd)...}}(nd)
    QuasiCartesianIndices(nd::NTuple{N,AbstractQuasiOrVector}) where N =
        QuasiCartesianIndices(convert.(AbstractArray,nd))

    QuasiCartesianIndices(::Tuple{}) = QuasiCartesianIndices{0,Tuple{},Tuple{}}(())

    QuasiCartesianIndices(index::QuasiCartesianIndex) = QuasiCartesianIndices(index.I)
    QuasiCartesianIndices(sz::NTuple{N,Any}) where {N} = QuasiCartesianIndices(map(oneto, sz))

    QuasiCartesianIndices(A::AbstractQuasiArray) = QuasiCartesianIndices(axes(A))

    """
        I:J

    Construct a [`QuasiCartesianIndices`](@ref) region from the
    coordinate-wise ranges between `I` and `J`.

    # Examples
    ```jldoctest
    julia> using QuasiArrays: QuasiCartesianIndex

    julia> I = QuasiCartesianIndex(2, 1); J = QuasiCartesianIndex(3, 3);

    julia> size(I:J)
    (2, 3)
    ```
    """
    (:)(I::QuasiCartesianIndex{N}, J::QuasiCartesianIndex{N}) where N =
        QuasiCartesianIndices(map((i,j) -> i:j, Tuple(I), Tuple(J)))

    promote_rule(::Type{QuasiCartesianIndices{N,R1}}, ::Type{QuasiCartesianIndices{N,R2}}) where {N,R1,R2} =
        QuasiCartesianIndices{N,Base.indices_promote_type(R1,R2)}

    convert(::Type{Tuple{}}, R::QuasiCartesianIndices{0}) = ()
    convert(::Type{NTuple{N,AbstractUnitRange{Int}}}, R::QuasiCartesianIndices{N}) where {N} =
        R.indices
    convert(::Type{NTuple{N,AbstractUnitRange}}, R::QuasiCartesianIndices{N}) where {N} =
        convert(NTuple{N,AbstractUnitRange{Int}}, R)
    convert(::Type{NTuple{N,UnitRange{Int}}}, R::QuasiCartesianIndices{N}) where {N} =
        UnitRange{Int}.(convert(NTuple{N,AbstractUnitRange}, R))
    convert(::Type{NTuple{N,UnitRange}}, R::QuasiCartesianIndices{N}) where {N} =
        UnitRange.(convert(NTuple{N,AbstractUnitRange}, R))
    convert(::Type{Tuple{Vararg{AbstractUnitRange{Int}}}}, R::QuasiCartesianIndices{N}) where {N} =
        convert(NTuple{N,AbstractUnitRange{Int}}, R)
    convert(::Type{Tuple{Vararg{AbstractUnitRange}}}, R::QuasiCartesianIndices) =
        convert(Tuple{Vararg{AbstractUnitRange{Int}}}, R)
    convert(::Type{Tuple{Vararg{UnitRange{Int}}}}, R::QuasiCartesianIndices{N}) where {N} =
        convert(NTuple{N,UnitRange{Int}}, R)
    convert(::Type{Tuple{Vararg{UnitRange}}}, R::QuasiCartesianIndices) =
        convert(Tuple{Vararg{UnitRange{Int}}}, R)

    convert(::Type{QuasiCartesianIndices{N,R}}, inds::QuasiCartesianIndices{N}) where {N,R} =
        QuasiCartesianIndices(convert(R, inds.indices))

    # AbstractQuasiArray implementation
    Base.axes(iter::QuasiCartesianIndices{N,R}) where {N,R} = map(Base.axes1, iter.indices)
    Base.IndexStyle(::Type{QuasiCartesianIndices{N,R}}) where {N,R} = IndexCartesian()
    @inline function Base.getindex(iter::QuasiCartesianIndices{N,R}, I::Vararg{Int, N}) where {N,R}
        @boundscheck checkbounds(iter, I...)
        _QuasiCartesianIndex(getindex.(iter.indices, I))
    end

    ndims(R::QuasiCartesianIndices) = ndims(typeof(R))
    ndims(::Type{QuasiCartesianIndices{N}}) where {N} = N
    ndims(::Type{QuasiCartesianIndices{N,TT}}) where {N,TT} = N

    eachindex(::IndexCartesian, A::AbstractQuasiArray) = QuasiCartesianIndices(axes(A))

    @inline function eachindex(::IndexCartesian, A::AbstractQuasiArray, B::AbstractQuasiArray...)
        axsA = axes(A)
        all(X -> axes(X) == axsA, B) || throw(DimensionMismatch("axes must match"))
        QuasiCartesianIndices(axsA)
    end

    eltype(::Type{QuasiCartesianIndices{N}}) where {N} = QuasiCartesianIndex{N}
    eltype(::Type{QuasiCartesianIndices{N,TT}}) where {N,TT} = QuasiCartesianIndex{N}
    eltype(::Type{QuasiCartesianIndices{N,TT,RR}}) where {N,TT,RR} = QuasiCartesianIndex{N,RR}
    IteratorSize(::Type{<:QuasiCartesianIndices{N}}) where {N} = Base.HasShape{N}()

    size(iter::QuasiCartesianIndices) = map(length, iter.indices)
    length(iter::QuasiCartesianIndices) = prod(size(iter))

    first(iter::QuasiCartesianIndices) = _QuasiCartesianIndex(map(first, iter.indices))
    last(iter::QuasiCartesianIndices)  = _QuasiCartesianIndex(map(last, iter.indices))

    @inline function split(I::QuasiCartesianIndex, V::Val)
        i, j = split(I.I, V)
        _QuasiCartesianIndex(i), _QuasiCartesianIndex(j)
    end
    function split(R::QuasiCartesianIndices, V::Val)
        i, j = split(R.indices, V)
        QuasiCartesianIndices(i), QuasiCartesianIndices(j)
    end

    function Base._collect_indices(indsA::Tuple{AbstractQuasiVector,Vararg{Any}}, A)
        B = Array{eltype(A)}(undef, length.(indsA))
        copyto!(B, QuasiCartesianIndices(axes(B)))
    end
end  # IteratorsMD


using .QuasiIteratorsMD

## Bounds-checking with QuasiCartesianIndex
# Disallow linear indexing with QuasiCartesianIndex
function checkbounds(::Type{Bool}, A::AbstractQuasiArray, i::Union{QuasiCartesianIndex, AbstractArray{<:QuasiCartesianIndex}})
    @_inline_meta
    checkbounds_indices(Bool, axes(A), (i,))
end

@inline checkbounds_indices(::Type{Bool}, ::Tuple{}, I::Tuple{QuasiCartesianIndex,Vararg{Any}}) =
    checkbounds_indices(Bool, (), (I[1].I..., tail(I)...))
@inline checkbounds_indices(::Type{Bool}, IA::Tuple{Any}, I::Tuple{QuasiCartesianIndex,Vararg{Any}}) =
    checkbounds_indices(Bool, IA, (I[1].I..., tail(I)...))
@inline checkbounds_indices(::Type{Bool}, IA::Tuple, I::Tuple{QuasiCartesianIndex,Vararg{Any}}) =
    checkbounds_indices(Bool, IA, (I[1].I..., tail(I)...))

# Support indexing with an array of QuasiCartesianIndex{N}s
# Here we try to consume N of the indices (if there are that many available)
# The first two simply handle ambiguities
@inline function checkbounds_indices(::Type{Bool}, ::Tuple{},
        I::Tuple{AbstractArray{QuasiCartesianIndex{N}},Vararg{Any}}) where N
    checkindex(Bool, (), I[1]) & checkbounds_indices(Bool, (), tail(I))
end
@inline function checkbounds_indices(::Type{Bool}, IA::Tuple{Any},
        I::Tuple{AbstractArray{QuasiCartesianIndex{0}},Vararg{Any}})
    checkbounds_indices(Bool, IA, tail(I))
end
@inline function checkbounds_indices(::Type{Bool}, IA::Tuple{Any},
        I::Tuple{AbstractArray{QuasiCartesianIndex{N}},Vararg{Any}}) where N
    checkindex(Bool, IA, I[1]) & checkbounds_indices(Bool, (), tail(I))
end
@inline function checkbounds_indices(::Type{Bool}, IA::Tuple,
        I::Tuple{AbstractArray{QuasiCartesianIndex{N}},Vararg{Any}}) where N
    IA1, IArest = IteratorsMD.split(IA, Val(N))
    checkindex(Bool, IA1, I[1]) & checkbounds_indices(Bool, IArest, tail(I))
end

function checkindex(::Type{Bool}, inds::Tuple, I::AbstractArray{<:QuasiCartesianIndex})
    b = true
    for i in I
        b &= checkbounds_indices(Bool, inds, (i,))
    end
    b
end

# combined count of all indices, including QuasiCartesianIndex and
# AbstractArray{QuasiCartesianIndex}
# rather than returning N, it returns an NTuple{N,Bool} so the result is inferrable
@inline function index_ndims(i1::QuasiCartesianIndex, I...)
    (map(x->true, i1.I)..., index_ndims(I...)...)
end
@inline function index_ndims(i1::AbstractArray{QuasiCartesianIndex{N}}, I...) where N
    (ntuple(x->true, Val(N))..., index_ndims(I...)...)
end

# In simple cases, we know that we don't need to use axes(A). Optimize those
# until Julia gets smart enough to elide the call on its own:
@inline to_indices(A::AbstractQuasiArray, I::Tuple{Vararg{Union{Any, QuasiCartesianIndex}}}) = to_indices(A, axes(A), I)
to_indices(::AbstractQuasiArray{<:Any,0}, I::Tuple{}) = I
to_indices(A::AbstractQuasiArray, I::Tuple{Any}) = (@_inline_meta; to_indices(A, axes(A), I))
# But some index types require more context spanning multiple indices
# QuasiCartesianIndexes are simple; they just splat out
@inline to_indices(A, inds, I::Tuple{QuasiCartesianIndex, Vararg{Any}}) = to_indices(A, inds, (I[1].I..., tail(I)...))
@inline to_indices(A::AbstractQuasiArray, inds, I::Tuple{QuasiCartesianIndex, Vararg{Any}}) = to_indices(A, inds, (I[1].I..., tail(I)...))
@inline to_indices(A::AbstractQuasiArray, I::Tuple{Vararg{Union{Integer, CartesianIndex}}}) = to_indices(A, axes(A), I)
@inline to_indices(A::AbstractQuasiArray, I::Tuple{Vararg{Integer}}) = to_indices(A, axes(A), I)
@inline to_indices(A::AbstractQuasiArray, I::Tuple{Vararg{Int}}) = to_indices(A, axes(A), I)
# But for arrays of QuasiCartesianIndex, we just skip the appropriate number of inds
@inline function to_indices(A::AbstractQuasiArray, inds, I::Tuple{AbstractArray{QuasiCartesianIndex{N}}, Vararg{Any}}) where N
    _, indstail = IteratorsMD.split(inds, Val(N))
    (to_index(A, I[1]), to_indices(A, indstail, tail(I))...)
end
@inline function to_indices(A, inds, I::Tuple{AbstractArray{QuasiCartesianIndex{N}}, Vararg{Any}}) where N
    _, indstail = IteratorsMD.split(inds, Val(N))
    (to_index(A, I[1]), to_indices(A, indstail, tail(I))...)
end
Base.to_indices(A::AbstractQuasiArray, I::Tuple{Vararg{Union{Integer, CartesianIndex, StaticArray{<:Tuple,Int}}}}) =
    to_indices(A, axes(A), I)

@inline index_shape(A::AbstractQuasiArray, rest...) = (axes(A)..., index_shape(rest...)...)

### From abstractarray.jl: Internal multidimensional indexing definitions ###

@inline index_dimsum(::AbstractQuasiArray{Bool}, I...) = (true, index_dimsum(I...)...)
@inline function index_dimsum(::AbstractQuasiArray{<:Any,N}, I...) where N
    (ntuple(x->true, Val(N))..., index_dimsum(I...)...)
end

Slice(d::AbstractQuasiVector) = Inclusion(d)

function fill!(A::AbstractQuasiArray{T}, x) where T
    xT = convert(T, x)
    for I in eachindex(A)
        @inbounds A[I] = xT
    end
    A
end
