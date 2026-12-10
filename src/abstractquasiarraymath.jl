# This file is a part of Julia. License is MIT: https://julialang.org/license

 ## Basic functions ##

isreal(x::AbstractQuasiArray) = all(isreal,x)
iszero(x::AbstractQuasiArray) = all(iszero,x)
isreal(x::AbstractQuasiArray{<:Real}) = true
all(::typeof(isinteger), ::AbstractQuasiArray{<:Integer}) = true

## Unary operators ##

conj(x::AbstractQuasiArray{<:Real}) = x
conj!(x::AbstractQuasiArray{<:Real}) = x

real(x::AbstractQuasiArray{<:Real}) = x
imag(x::AbstractQuasiArray{<:Real}) = zero(x)

+(x::AbstractQuasiArray{<:Number}) = x
*(x::AbstractQuasiArray{<:Number,2}) = x

# index A[:,:,...,i,:,:,...] where "i" is in dimension "d"


@inline selectdim(A::AbstractQuasiArray, d::Integer, i) = _selectdim(A, d, i, setindex(map(Slice, axes(A)), i, d))
@noinline function _selectdim(A, d, i, idxs)
    d >= 1 || throw(ArgumentError("dimension must be ≥ 1"))
    nd = ndims(A)
    d > nd && (i == 1 || throw(BoundsError(A, (ntuple(k->Colon(),d-1)..., i))))
    return view(A, idxs...)
end
