# API reference

```@meta
CurrentModule = QuasiArrays
```

## Arrays and indices

```@docs
AbstractQuasiArray
QuasiArray
QuasiVector
QuasiMatrix
Inclusion
QuasiArrays.QuasiCartesianIndex
QuasiArrays.QuasiCartesianIndices
PermutedDimsQuasiArray
```

## Structured and lazy arrays

```@docs
QuasiDiagonal(::AbstractQuasiVector)
QuasiDiagonal(::AbstractQuasiMatrix)
QuasiFill
QuasiZeros
QuasiOnes
QuasiEye
ApplyQuasiArray
BroadcastQuasiArray
UnionVcat
QuasiKron
```

## Axis operations

```@docs
permutedims(::AbstractQuasiArray, ::Any)
permutedims(::AbstractQuasiVector)
```

## Index

```@index
```
