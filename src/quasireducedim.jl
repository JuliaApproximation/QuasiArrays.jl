# This file is based on a part of Julia. License is MIT: https://julialang.org/license

_mapreduce(f, op, ::IndexCartesian, A::AbstractQuasiArray) = mapfoldl(f, op, A)

## Functions to compute the reduced shape

# This differs from Arrays in that we always have Base.OneTo
reduced_index(i::Inclusion) = Base.OneTo(1)
reduced_indices(a::AbstractQuasiArray, region) = reduced_indices(axes(a), region)


function reduced_indices(inds::NTuple{N,Any}, d::Int) where N
    d < 1 && throw(ArgumentError("dimension must be ≥ 1, got $d"))
    if d == 1
        return (reduced_index(inds[1]), tail(inds)...)
    elseif 1 < d <= N
        return tuple(inds[1:d-1]..., reduced_index(inds[d]), inds[d+1:N]...)
    else
        return inds
    end
end



###### Generic reduction functions #####

# reducedim_initarray is called by
reducedim_initarray(A::AbstractQuasiArray, region, init, ::Type{R}) where {R} = fill!(similar(A,R,reduced_indices(A,region)), init)
reducedim_initarray(A::AbstractQuasiArray, region, init::T) where {T} = reducedim_initarray(A, region, init, T)


# function reducedim_init(f, op::Union{typeof(+),typeof(add_sum)}, A::AbstractQuasiArray, region)
#     _reducedim_init(f, op, zero, sum, A, region)
# end
# function reducedim_init(f, op::Union{typeof(*),typeof(mul_prod)}, A::AbstractQuasiArray, region)
#     _reducedim_init(f, op, one, prod, A, region)
# end

# # initialization when computing minima and maxima requires a little care
# for (f1, f2, initval, typeextreme) in ((:min, :max, :Inf, :typemax), (:max, :min, :(-Inf), :typemin))
#     @eval function reducedim_init(f, op::typeof($f1), A::AbstractQuasiArray, region)
#         # First compute the reduce indices. This will throw an ArgumentError
#         # if any region is invalid
#         ri = reduced_indices(A, region)

#         # Next, throw if reduction is over a region with length zero
#         any(i -> isempty(axes(A, i)), region) && _empty_reduce_error()

#         # Make a view of the first slice of the region
#         A1 = view(A, ri...)

#         if isempty(A1)
#             # If the slice is empty just return non-view version as the initial array
#             return copy(A1)
#         else
#             # otherwise use the min/max of the first slice as initial value
#             v0 = mapreduce(f, $f2, A1)

#             T = _realtype(f, promote_union(eltype(A)))
#             Tr = v0 isa T ? T : typeof(v0)

#             # but NaNs and missing need to be avoided as initial values
#             if (v0 == v0) === false
#                 # v0 is NaN
#                 v0 = $initval
#             elseif isunordered(v0)
#                 # v0 is missing or a third-party unordered value
#                 Tnm = nonmissingtype(Tr)
#                 # TODO: Some types, like BigInt, don't support typemin/typemax.
#                 # So a Matrix{Union{BigInt, Missing}} can still error here.
#                 v0 = $typeextreme(Tnm)
#             end
#             # v0 may have changed type.
#             Tr = v0 isa T ? T : typeof(v0)

#             return reducedim_initarray(A, region, v0, Tr)
#         end
#     end
# end
# reducedim_init(f::Union{typeof(abs),typeof(abs2)}, op::typeof(max), A::AbstractQuasiArray{T}, region) where {T} =
#     reducedim_initarray(A, region, zero(f(zero(T))), _realtype(f, T))

reducedim_init(f, op::typeof(&), A::AbstractQuasiArray, region) = reducedim_initarray(A, region, true)
reducedim_init(f, op::typeof(|), A::AbstractQuasiArray, region) = reducedim_initarray(A, region, false)

if isdefined(Base, :and_all) && isdefined(Base, :or_any)
    reducedim_init(f, op::typeof(Base.and_all), A::AbstractQuasiArray, region) = reducedim_initarray(A, region, true)
    reducedim_init(f, op::typeof(Base.or_any), A::AbstractQuasiArray, region) = reducedim_initarray(A, region, false)
end

# specialize to make initialization more efficient for common cases

let
    BitIntFloat = Union{BitInteger, IEEEFloat}
    T = Union{
        [AbstractQuasiArray{t} for t in uniontypes(BitIntFloat)]...,
        [AbstractQuasiArray{Complex{t}} for t in uniontypes(BitIntFloat)]...}

    global function reducedim_init(f, op::Union{typeof(+),typeof(add_sum)}, A::T, region)
        z = zero(f(zero(eltype(A))))
        reducedim_initarray(A, region, op(z, z))
    end
    global function reducedim_init(f, op::Union{typeof(*),typeof(mul_prod)}, A::T, region)
        u = one(f(one(eltype(A))))
        reducedim_initarray(A, region, op(u, u))
    end
end

## generic (map)reduction

function _mapreducedim!(f, op, R::AbstractQuasiArray, A::AbstractQuasiArray)
    lsiz = check_reducedims(R,A)
    isempty(A) && return R

    indsAt, indsRt = safe_tail(axes(A)), safe_tail(axes(R)) # handle d=1 manually
    keep, Idefault = Broadcast.shapeindexer(indsRt)
    if reducedim1(R, A)
        # keep the accumulator as a local variable when reducing along the first dimension
        i1 = first(axes1(R))
        @inbounds for IA in QuasiCartesianIndices(indsAt)
            IR = Broadcast.newindex(IA, keep, Idefault)
            r = R[i1,IR]
            for i in axes(A, 1)
                r = op(r, f(A[i, IA]))
            end
            R[i1,IR] = r
        end
    else
        @inbounds for IA in QuasiCartesianIndices(indsAt)
            IR = Broadcast.newindex(IA, keep, Idefault)
            for i in axes(A, 1)
                R[i,IR] = op(R[i,IR], f(A[i,IA]))
            end
        end
    end
    return R
end

mapreducedim!(f, op, R::AbstractQuasiArray, A::AbstractQuasiArray) =
    (_mapreducedim!(f, op, R, A); R)

reducedim!(op, R::AbstractQuasiArray{RT}, A::AbstractQuasiArray) where {RT} =
    mapreducedim!(identity, op, R, A)

mapreduce(f, op, A::AbstractQuasiArray; dims=:, init=_InitialValue()) =
    _mapreduce_dim(f, op, init, A, dims)
mapreduce(f, op, A::AbstractQuasiArray...; kw...) =
    reduce(op, map(f, A...); kw...)

_mapreduce_dim(f, op, nt, A::AbstractQuasiArray, ::Colon) =
    mapfoldl_impl(f, op, nt, A)

_mapreduce_dim(f, op, ::_InitialValue, A::AbstractQuasiArray, ::Colon) =
    _mapreduce(f, op, IndexStyle(A), A)

_mapreduce_dim(f, op, nt, A::AbstractQuasiArray, dims) =
    mapreducedim!(f, op, reducedim_initarray(A, dims, nt), A)

_mapreduce_dim(f, op, ::_InitialValue, A::AbstractQuasiArray, dims) =
    mapreducedim!(f, op, reducedim_init(f, op, A, dims), A)

count(A::AbstractQuasiArray; dims=:, init=0) = count(identity, A; dims, init)
count(f, A::AbstractQuasiArray; dims=:, init=0) = _count(f, A, dims, init)

_count(f, A::AbstractQuasiArray, dims::Colon, init) = _simple_count(f, A, init)
_count(f, A::AbstractQuasiArray, dims, init) = mapreduce(_bool(f), add_sum, A; dims, init)

count!(r::AbstractQuasiArray, A::AbstractQuasiArray; init::Bool=true) = count!(identity, r, A; init=init)
function count!(f, r::AbstractQuasiArray, A::AbstractQuasiArray; init::Bool=true)
    init && fill!(r, zero(eltype(r)))
    mapreducedim!(_bool(f), add_sum, r, A)
end


for (fname, _fname, op) in [(:sum,     :_sum,     :add_sum), (:prod,    :_prod,    :mul_prod),
                            (:maximum, :_maximum, :max),     (:minimum, :_minimum, :min)]
    fname_layout = Symbol(string(fname) * "_layout")
    fname_size = Symbol(string(fname) * "_size")
    @eval begin
        # User-facing methods with keyword arguments
        @inline ($fname)(a::AbstractQuasiArray; dims=:, kw...) = ($_fname)(a, dims; kw...)
        @inline ($fname)(f, a::AbstractQuasiArray; dims=:, kw...) = ($_fname)(f, a, dims; kw...)
        @inline $_fname(a::AbstractQuasiArray, dims::Colon) = $fname_layout(MemoryLayout(a), a, dims)
        @inline $_fname(a::AbstractQuasiArray, dims) = $fname_layout(MemoryLayout(a), a, dims)
        @inline $_fname(f, a::AbstractQuasiArray, dims::Colon) = $fname_layout(MemoryLayout(a), f, a, dims)
        @inline $_fname(f, a::AbstractQuasiArray, dims) = $fname_layout(MemoryLayout(a), f, a, dims)
        @inline $fname_layout(lay, A, dims; kw...) = $fname_size(size(A), A, dims; kw...)
        @inline $fname_layout(lay, f, A, dims; kw...) = $fname_size(size(A), f, A, dims; kw...) 
        @inline $fname_size(lay, A, dims; kw...) = mapreduce(identity, $(op), A; dims=dims, kw...)
        @inline $fname_size(lay, f, A, dims; kw...) = mapreduce(f, $(op), A; dims=dims, kw...)
    end
end

extrema(f::AbstractQuasiVector) = extrema_layout(MemoryLayout(f), f)



any(a::AbstractQuasiArray; dims=:)              = _any(a, dims)
any(f::Function, a::AbstractQuasiArray; dims=:) = _any(f, a, dims)
all(a::AbstractQuasiArray; dims=:)              = _all(a, dims)
all(f::Function, a::AbstractQuasiArray; dims=:) = _all(f, a, dims)

for (fname, op) in [(:sum, :add_sum), (:prod, :mul_prod),
                    (:maximum, :max), (:minimum, :min),
                    (:all, :&),       (:any, :|)]
    fname! = Symbol(fname, '!')
    _fname = Symbol('_', fname)
    @eval begin
        $(fname!)(f::Function, r::AbstractQuasiArray, A::AbstractQuasiArray; init::Bool=true) =
            mapreducedim!(f, $(op), initarray!(r, $(op), init, A), A)
        $(fname!)(r::AbstractQuasiArray, A::AbstractQuasiArray; init::Bool=true) = $(fname!)(identity, r, A; init=init)
    end
end

# ##### findmin & findmax #####
# # The initial values of Rval are not used if the corresponding indices in Rind are 0.
# #
# function findminmax!(f, Rval, Rind, A::AbstractQuasiArray{T,N}) where {T,N}
#     (isempty(Rval) || isempty(A)) && return Rval, Rind
#     lsiz = check_reducedims(Rval, A)
#     for i = 1:N
#         axes(Rval, i) == axes(Rind, i) || throw(DimensionMismatch("Find-reduction: outputs must have the same indices"))
#     end
#     # If we're reducing along dimension 1, for efficiency we can make use of a temporary.
#     # Otherwise, keep the result in Rval/Rind so that we traverse A in storage order.
#     indsAt, indsRt = safe_tail(axes(A)), safe_tail(axes(Rval))
#     keep, Idefault = Broadcast.shapeindexer(indsRt)
#     ks = keys(A)
#     y = iterate(ks)
#     zi = zero(eltype(ks))
#     if reducedim1(Rval, A)
#         i1 = first(axes1(Rval))
#         @inbounds for IA in CartesianIndices(indsAt)
#             IR = Broadcast.newindex(IA, keep, Idefault)
#             tmpRv = Rval[i1,IR]
#             tmpRi = Rind[i1,IR]
#             for i in axes(A,1)
#                 k, kss = y::Tuple
#                 tmpAv = A[i,IA]
#                 if tmpRi == zi || f(tmpRv, tmpAv)
#                     tmpRv = tmpAv
#                     tmpRi = k
#                 end
#                 y = iterate(ks, kss)
#             end
#             Rval[i1,IR] = tmpRv
#             Rind[i1,IR] = tmpRi
#         end
#     else
#         @inbounds for IA in CartesianIndices(indsAt)
#             IR = Broadcast.newindex(IA, keep, Idefault)
#             for i in axes(A, 1)
#                 k, kss = y::Tuple
#                 tmpAv = A[i,IA]
#                 tmpRv = Rval[i,IR]
#                 tmpRi = Rind[i,IR]
#                 if tmpRi == zi || f(tmpRv, tmpAv)
#                     Rval[i,IR] = tmpAv
#                     Rind[i,IR] = k
#                 end
#                 y = iterate(ks, kss)
#             end
#         end
#     end
#     Rval, Rind
# end

# function findmin!(rval::AbstractQuasiArray, rind::AbstractQuasiArray, A::AbstractQuasiArray;
#                   init::Bool=true)
#     findminmax!(isgreater, init && !isempty(A) ? fill!(rval, first(A)) : rval, fill!(rind,zero(eltype(keys(A)))), A)
# end

# findmin(A::AbstractQuasiArray; dims=:) = _findmin(A, dims)

# function findmax!(rval::AbstractQuasiArray, rind::AbstractQuasiArray, A::AbstractQuasiArray;
#                   init::Bool=true)
#     findminmax!(isless, init && !isempty(A) ? fill!(rval, first(A)) : rval, fill!(rind,zero(eltype(keys(A)))), A)
# end
# findmax(A::AbstractQuasiArray; dims=:) = _findmax(A, dims)
# argmin(A::AbstractQuasiArray; dims=:) = findmin(A; dims=dims)[2]
# argmax(A::AbstractQuasiArray; dims=:) = findmax(A; dims=dims)[2]




####
# generators
####

# Axiom of Choice: choose a point in the set
choice(x::Inclusion) = choice(x.domain)
const pointchoice = choice

chooseeltype(g) = typeof(g.f(choice(g.iter)))
collect(g::Base.Generator{<:AbstractQuasiVector}) = BroadcastQuasiVector{chooseeltype(g)}(g.f, g.iter)
collect(g::Base.Generator{<:Domain}) = collect(Base.Generator(g.f, Inclusion(g.iter)))
collect(g::Base.Generator{<:Base.Iterators.ProductIterator{<:Tuple{AbstractQuasiVector,AbstractQuasiVector}}}) = broadcast(function(x...) g.f(x) end, g.iter.iterators[1], g.iter.iterators[2]')
collect(g::Base.Generator{<:Base.Iterators.ProductIterator{<:Tuple{Vararg{AbstractQuasiVector}}}}) = error("not implemented")
collect(g::Base.Generator{<:Base.Iterators.ProductIterator{<:Tuple{Vararg{Union{AbstractQuasiVector,Domain}}}}}) = collect(Base.Generator(g.f, Base.Iterators.ProductIterator(map(AbstractQuasiVector, g.iter.iterators))))



for op in (:maximum, :minimum, :sum)
    @eval begin
        $op(g::Base.Generator{<:Union{Inclusion,Domain}}; kwds...) = $op(collect(g); kwds...)
        $op(g::Base.Generator{<:Base.Iterators.ProductIterator{<:Tuple{Vararg{Domain}}}}; kwds...) = $op(Base.Generator(g.f, cartesianproduct(g.iter.iterators...)); kwds...)
    end
end
