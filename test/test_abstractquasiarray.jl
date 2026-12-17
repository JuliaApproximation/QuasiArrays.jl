using QuasiArrays, LinearAlgebra, IntervalSets, Test
import QuasiArrays: QuasiCartesianIndex
import DomainSets: Ball, UnionDomain, UnitDisk
import StaticArrays: SVector

# has a specialised getindex for a point and a vector of indices, which returns -1s so it can be distinguished
struct SpecialisedIndexing <: AbstractQuasiMatrix{Float64} end
Base.axes(::SpecialisedIndexing) = (Inclusion(0:0.5:1), Base.OneTo(3))
Base.getindex(A::SpecialisedIndexing, x::Float64, j::Int) = (@boundscheck checkbounds(A, x, j); x + j)
Base.getindex(A::SpecialisedIndexing, x::Float64, jr::AbstractVector{Int}) = (@boundscheck checkbounds(A, x, jr); fill(-1.0, length(jr)))

@testset "AbstractQuasiArray" begin
    A = QuasiArray(rand(5,4,3), (range(0;stop=1,length=5), Base.OneTo(4), [2,3,6]))

    @testset "Convert" begin
        @test convert(typeof(A),A) === convert(AbstractQuasiArray{Float64},A) ===
                convert(AbstractQuasiArray{Float64,3},A) === A
        @test Array(A) == Array{Float64}(A) == Array{Float64,3}(A) ==
                convert(Array,A) == convert(Array{Float64},A) ==
                convert(Array{Float64,3},A) ==
                convert(AbstractArray,A) == convert(AbstractArray{Float64},A) ==
                convert(AbstractArray{Float64,3},A) == parent(A)
        @test QuasiArray(A) == QuasiArray{Float64}(A) == QuasiArray{Float64,3}(A) ==
                QuasiArray{Float64,3,typeof(A.axes)}(A) == copy(A) == A                
        v = QuasiArray(1:5, (range(0;stop=1,length=5),))
        @test Vector(v) == convert(AbstractVector,v) == Vector{Int}(v) ==
                    convert(AbstractVector{Int},v) == parent(v)
        @test QuasiVector(v) == v                    
        M = QuasiArray(rand(5,4), (range(0;stop=1,length=5), Base.OneTo(4)))
        @test Matrix(M) == convert(AbstractMatrix, M) == Matrix{Float64}(M) ==
                convert(AbstractMatrix{Float64}, M) == parent(M)
        @test QuasiMatrix(M) == M
        @test AbstractArray{Float32}(A) == Float32.(parent(A))
        @test AbstractVector(v) == convert(Vector, v) == parent(v)
        @test AbstractVector{Float32}(v) == Float32.(parent(v))
        @test AbstractMatrix(M) == convert(Matrix, M) == parent(M)
        @test AbstractMatrix{Float32}(M) == Float32.(convert(Matrix, M))

        @test parent(QuasiArray{Int}(parent(v), v.axes)) === parent(v)
        v32 = QuasiArray{Float32}(parent(v), v.axes...)
        @test axes(v32) == axes(v)
        @test parent(v32) == Float32.(parent(v))
        @test eltype(v32) === Float32
    end

    @testset "QuasiArray basics" begin
        @test_throws ArgumentError QuasiArray(rand(5,4,3), (range(0;stop=1,length=6), Base.OneTo(4), [1,3,4]))
        @test_throws ArgumentError QuasiArray(rand(5,4,3), Inclusion.((range(0;stop=1,length=6), Base.OneTo(4), [1,3,4])))
        @test axes(A) == (Inclusion(range(0;stop=1,length=5)), Base.OneTo(4), Inclusion([2,3,6]))
        @test A[0.25,2,6] == A.parent[2,2,3]
        @test_throws BoundsError A[0.1,2,6]
    end

    @testset "Allocation and axis conversion" begin
        data = [1 2; 3 4]
        labels = [-0.5, 1.5]
        M = QuasiMatrix{Float32}(data, labels, labels)
        @test eltype(M) === Float32
        @test Array(M) == data
        @test AbstractQuasiArray{Float64}(M) == M
        @test eltype(convert(AbstractQuasiArray{Float64}, M)) === Float64
        @test firstindex(M, 1) == -0.5
        @test axes(similar(M, axes(M))) == axes(M)
        @test axes(similar(M, axes(M)...)) == axes(M)
        B = similar(M, Float64, axes(M)...)
        @test axes(B) == axes(M)
        @test eltype(B) === Float64
        @test similar(M, (2, 3)) isa Matrix{Float32}
        @test similar(M, 3) isa Vector{Float32}
        @test QuasiArray(data) == data
        @test data == QuasiArray(data)
        @test checkbounds(Bool, M, QuasiMatrix([true false; false true], labels, labels))
        @test !checkbounds(Bool, M, QuasiMatrix([true false; false true], labels, 1:2))
    end

    @testset "Inclusion and shifted storage axes" begin
        labels = [-0.5, 1.5]
        axis = Inclusion(labels)
        @test Array(axis) == Vector(axis) == labels
        @test Array{Float32}(axis) == Vector{Float32}(axis) == Float32.(labels)
        @test AbstractArray(axis) === AbstractVector(axis) === labels
        @test AbstractArray{Float32}(axis) == AbstractVector{Float32}(axis) == Float32.(labels)
        @test axis[:] === axis
        @test axis ⊆ axis
        @test axis ⊆ [-0.5, 0.0, 1.5]
        @test Base.checkindex(Bool, axis, :)
        @test Base.checkindex(Bool, axis, Inclusion([1.5]))
        @test !Base.checkindex(Bool, axis, Inclusion([0.0, 1.5]))
        @test_throws BoundsError axis[Inclusion([0.0, 1.5])]
        @test_throws BoundsError axis[Inclusion(0..1)]
        restricted = Inclusion{Float64}(0:4)[Inclusion(1:2)]
        @test restricted == Inclusion(1:2)
        @test restricted[1] === 1.0
        joined = union(Inclusion(-1..0), Inclusion(0..1))
        @test joined[Inclusion(-1..0)] == Inclusion(-1..0)
        @test joined[Inclusion(-0.5..0.5)] == Inclusion(-0.5..0.5)
        separated = union(Inclusion(-1..0), Inclusion(1..2))
        @test_throws BoundsError separated[Inclusion(0..1)]
        disk = UnitDisk()
        other = Ball(1.0, SVector(3.0, 0.0))
        far = Ball(1.0, SVector(6.0, 0.0))
        disks = Inclusion(UnionDomain(disk, other, far))
        @test disks[Inclusion(disk)] == Inclusion(disk)
        @test disks[Inclusion(UnionDomain(disk, far))] == Inclusion(UnionDomain(disk, far))
        @test_throws BoundsError Inclusion(UnionDomain(disk, other))[Inclusion(far)]
        @test Inclusion(Base.Slice(3:4)) == Inclusion(3:4)
        @test Inclusion{Float32}(Base.Slice(3:4))[3.0f0] === 3.0f0

        B = QuasiMatrix([1 2; 3 4], Base.OneTo(2), Base.IdentityUnitRange(3:4))
        @test B[2, 4] == 4
        B[1, 3] = -1
        @test parent(B) == [-1 2; 3 4]
        @test parent(fill!(B, 0)) == zeros(Int, 2, 2)
        @test_throws BoundsError B[1, 2]

        @test IndexStyle(B, B) isa IndexCartesian
        @test IndexStyle(B, parent(B)) isa IndexCartesian
        @test IndexStyle(parent(B), B) isa IndexCartesian
        @test IndexStyle(B, B, B) isa IndexCartesian
        @test IndexStyle(B, parent(B), parent(B)) isa IndexCartesian
    end

    @testset "Assigned entries" begin
        axis = [0.25, 1.5]
        v = QuasiVector{String}(Vector{String}(undef, 2), axis)
        @test !isassigned(v, 0.25)
        v[0.25] = "value"
        @test isassigned(v, 0.25)
        @test !isassigned(v, 1.5)
        @test !isassigned(v, 2.0)
    end

    @testset "first" begin
        @test first(A) == A[0,1,2] == A.parent[1]
        v = QuasiArray([3,4,5], (0:0.5:1,))
        @test first(v) ≡ 3
    end

    @testset "Bounds checking" begin
        @test QuasiArrays.checkbounds(Bool, A, 0, 1, 2) == QuasiArrays.checkbounds(Bool, A, 0.0, 1, 2) == true
        @test QuasiArrays.checkbounds(Bool, A, 1, 4, 3) == true
        @test QuasiArrays.checkbounds(Bool, A, -1, 1, 1) == false
        @test QuasiArrays.checkbounds(Bool, A, 1, -1, 1) == false
        @test QuasiArrays.checkbounds(Bool, A, 1, 1, -1) == false
        @test QuasiArrays.checkbounds(Bool, A, 6, 4, 3) == false
        @test QuasiArrays.checkbounds(Bool, A, 5, 5, 3) == false
        @test QuasiArrays.checkbounds(Bool, A, 5, 4, 4) == false
        @test QuasiArrays.checkbounds(Bool, A, 0, 2, 2, 1) == true  # extra indices
        @test QuasiArrays.checkbounds(Bool, A, 2, 2, 2, 2) == false
        @test QuasiArrays.checkbounds(Bool, A, 1, 1)  == false
        @test QuasiArrays.checkbounds(Bool, A, 1, 12) == false
        @test QuasiArrays.checkbounds(Bool, A, 5, 12) == false
        @test QuasiArrays.checkbounds(Bool, A, 1, 13) == false
        @test QuasiArrays.checkbounds(Bool, A, 6, 12) == false
    end

    @testset "vector indices" begin
        @test QuasiArrays.checkbounds(Bool, A, 0:0.25:1, 1:4, [2,3,6]) == true
        @test QuasiArrays.checkbounds(Bool, A, 0:5, 1:4, 1:3) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 0:4, 1:3) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:4, 0:3) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:6, 1:4, 1:3) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:5, 1:3) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:4, 1:4) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:61) == false
        @test QuasiArrays.checkbounds(Bool, A, 0.25, 2, 2, 1:1) == true  # extra indices
        @test QuasiArrays.checkbounds(Bool, A, 2, 2, 2, 1:2) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:4) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:12) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:5, 1:13) == false
        @test QuasiArrays.checkbounds(Bool, A, 1:6, 1:12) == false
    end

    @testset "inferred axes/size" begin
        @inferred axes(A)
        @test @inferred(size(A)) == (5,4,3)
        @test @inferred(size(A, 2)) == 4
    end

    @testset "isinteger and isreal" begin
        v = QuasiArray(1:5, (range(0;stop=1,length=5),))
        @test all(isinteger, QuasiDiagonal(v))
        @test isreal(QuasiDiagonal(v))
    end

    @testset "unary ops" begin
        A = QuasiDiagonal(QuasiArray(1:5, (range(0;stop=1,length=5),)))
        @test +(A) == A
        @test *(A) == A
    end

    @testset "ndims and friends" begin
        A = QuasiDiagonal(QuasiArray(1:5, (range(0;stop=1,length=5),)))
        @test ndims(A) == 2
        @test ndims(QuasiDiagonal{Float64}) == 2
    end

    @testset "empty" begin
        v = QuasiArray([1, 2, 3],(2:4,))
        v2 = empty(v)
        v3 = empty(v, Float64)
        @test !isempty(v)
    end

    @testset "QuasiArray indexing" begin
        v = QuasiArray([1, 2, 3],(0:0.5:1,))
        @test axes(v) == axes(v[:]) == axes(v[Inclusion(0:0.5:1)]) == (Inclusion(0:0.5:1),)
        @test v[0.5] == v[:][0.5] == v[Inclusion(0:0.5:1)][0.5] == 2

        A = QuasiArray(rand(3,2), (0:0.5:1,[1,3]))
        @test A[1,[1,3]] == A[:,[1,3]][1,:]
    end

    @testset "Vec indexing" begin
        A = QuasiArray(rand(2), ([[1,2],[3,4]],))
        @test @inferred(indextype(A)) == Tuple{Vector{Int}}
        @test QuasiArrays.checkbounds(Bool, A, [1,2])
        @test A[[1,2]] == parent(A)[1]
        @test_throws BoundsError A[[1,2,3]]
        @test A[[[1,2],[3,4]]] == parent(A)

        @test Base.to_indices(A,(QuasiCartesianIndex([1,2]),)) == ([1,2],)
        @test A[QuasiCartesianIndex([1,2])] == A[[1,2]]

        A = QuasiArray(rand(2,2), ([[1,2],[3,4]],[[5,6],[7,8]]))
        @test A[[1,2], [5,6]] == parent(A)[1]
        @test_throws BoundsError A[[1,2]]
        V = view(A,[[1,2],[3,4]],[[5,6],[7,8]])
        @test A[[[1,2],[3,4]],[[5,6],[7,8]]] == V == parent(A)
        V = view(A,[1,2], [[5,6],[7,8]])
        @test axes(V) == (Base.OneTo(2),)
        @test V == parent(A)[1,:]

        A = QuasiArray(rand(2), ([[1.0,2],[3.0,4]],))
        @test Base.to_indices(A, axes(A), ([1,2],)) isa Tuple{Vector{Float64}}
        @test parentindices(view(A,[1,2])) isa Tuple{Vector{Float64}}
        @test A[[1,2]] == A[[1.0,2.0]] == parent(A)[1] 
    end

    @testset "converted points use specialised getindex" begin
        A = SpecialisedIndexing()
        @test A[1.0, 2] == A[1, 2] == 3.0
        @test A[1.0, 1:2] == fill(-1.0, 2)
        # the point 1 is converted to 1.0, after which the specialised method is used
        @test @inferred(A[1, 1:2]) == A[1, [1,2]] == fill(-1.0, 2)
        @test @inferred(A[0.5, :]) == A[0.5,1:3] == fill(-1,3)
        @test_throws BoundsError A[2, 1]
        @test_throws BoundsError A[1, 1:4]
        @test_throws BoundsError A[2, 1:2]
    end

    @testset "convert" begin
        A = QuasiArray([1,3], ([[1,2],[3,4]],))
        @test convert(typeof(A), A) ≡ convert(QuasiVector{Int}, A) ≡ convert(QuasiArray{Int}, A) ≡ convert(AbstractQuasiVector{Int}, A) ≡ convert(AbstractQuasiArray{Int}, A) ≡ A
        @test convert(QuasiVector{Float64}, A) isa QuasiVector{Float64}
        @test convert(QuasiArray{Float64}, A) isa QuasiVector{Float64}
        @test convert(AbstractQuasiVector{Float64}, A) isa QuasiVector{Float64}
        @test convert(AbstractQuasiArray{Float64}, A) isa QuasiVector{Float64}
    end

    @testset "copy_oftype" begin
        A = QuasiArray([1,3], ([[1,2],[3,4]],))
        @test LinearAlgebra.copy_oftype(A, Int) isa QuasiArray{Int}
        @test LinearAlgebra.copy_oftype(A, Float64) isa QuasiArray{Float64}
        @test A == LinearAlgebra.copy_oftype(A, Int) == LinearAlgebra.copy_oftype(A, Float64)
    end
end
