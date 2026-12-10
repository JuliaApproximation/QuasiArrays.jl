using QuasiArrays, Test
import QuasiArrays: QuasiCartesianIndex, QuasiCartesianIndices

@testset "QuasiCartesianIndex" begin
    i = QuasiCartesianIndex(-0.5, 3)
    j = QuasiCartesianIndex(1.5, 4)
    @test length(i) == length(typeof(i)) == 2
    @test i[1] === -0.5
    @test Tuple(i) === (-0.5, 3)
    @test Tuple(QuasiCartesianIndex{3}(-0.5, 3)) === (-0.5, 3, 1)
    @test Tuple(QuasiCartesianIndex{2}()) === (1, 1)
    @test QuasiCartesianIndex(i) === i
    @test QuasiCartesianIndex(i, 5) === QuasiCartesianIndex(-0.5, 3, 5)
    @test QuasiCartesianIndex([1, 2], 3)[1] == [1, 2]
    @test convert(QuasiCartesianIndex{2,Tuple{Float32,Int}}, i) === QuasiCartesianIndex(-0.5f0, 3)
    @test convert(Tuple{Float64,Float64}, i) === (-0.5, 3.0)
    @test convert(Float64, QuasiCartesianIndex(3)) === 3.0
    @test convert(Tuple{Float64}, QuasiCartesianIndex(3)) === (3.0,)
    @test convert(QuasiCartesianIndex{1,Tuple{Float64}}, QuasiCartesianIndex(3)) === QuasiCartesianIndex(3.0)
    @test convert(Any, QuasiCartesianIndex(3)) === QuasiCartesianIndex(3)
    @test startswith(sprint(show, i), "QuasiCartesianIndex")
    @test Dict(i => :first, j => :last)[QuasiCartesianIndex(-0.5, 3)] === :first
    @test_throws ErrorException iterate(i)

    @test zero(i) === QuasiCartesianIndex(0, 0)
    @test oneunit(i) === QuasiCartesianIndex(1, 1)
    @test -i === QuasiCartesianIndex(0.5, -3)
    @test i + j === QuasiCartesianIndex(1.0, 7)
    @test j - i === QuasiCartesianIndex(2.0, 1)
    @test min(i, j) === i
    @test max(i, j) === j
    @test 2i === i * 2 === QuasiCartesianIndex(-1.0, 6)
    @test isless(i, j)
    @test sort([QuasiCartesianIndex(1, 2), QuasiCartesianIndex(4, 1), QuasiCartesianIndex(2, 2)]) ==
          [QuasiCartesianIndex(4, 1), QuasiCartesianIndex(1, 2), QuasiCartesianIndex(2, 2)]
end

@testset "QuasiCartesianIndices" begin
    A = QuasiMatrix([1 2; 3 4], [-0.5, 1.5], [3, 4])
    inds = QuasiCartesianIndices(A)
    @test size(inds) == (2, 2)
    @test ndims(inds) == ndims(typeof(inds)) == 2
    @test eltype(inds) === typeof(QuasiCartesianIndex(-0.5, 3))
    @test first(inds) === QuasiCartesianIndex(-0.5, 3)
    @test last(inds) === QuasiCartesianIndex(1.5, 4)
    @test [A[i] for i in inds] == parent(A)
    @test collect(eachindex(A, A, A)) == collect(inds)
    @test collect(eachindex(A, A)) == collect(inds)
    @test_throws DimensionMismatch eachindex(A, A, QuasiMatrix(zeros(2, 2)))
    @test eachindex(IndexLinear(), A, A) == Base.OneTo(4)
    @test_throws DimensionMismatch eachindex(IndexLinear(), A, QuasiVector([1, 2], [2, 4]))

    i, j = QuasiCartesianIndex(2, 3), QuasiCartesianIndex(3, 4)
    rectangle = i:j
    @test first(rectangle) === i
    @test last(rectangle) === j
    @test collect(rectangle .+ i) == collect(i .+ rectangle) ==
          [QuasiCartesianIndex(4, 6) QuasiCartesianIndex(4, 7); QuasiCartesianIndex(5, 6) QuasiCartesianIndex(5, 7)]
    @test collect(rectangle .- i) == collect(i .- rectangle) .*-1
    @test Tuple(Base.IteratorsMD.split(j, Val(1))[1]) === (3,)
    left, right = Base.IteratorsMD.split(rectangle, Val(1))
    @test collect(left) == [QuasiCartesianIndex(2), QuasiCartesianIndex(3)]
    @test collect(right) == [QuasiCartesianIndex(3), QuasiCartesianIndex(4)]
    @test only(QuasiCartesianIndices(())) === QuasiCartesianIndex()

    @test checkbounds(Bool, A, QuasiCartesianIndex(1.5, 3))
    @test !checkbounds(Bool, A, QuasiCartesianIndex(1.5, 5))
    v = QuasiVector([1, 2], [-0.5, 1.5])
    @test v[[QuasiCartesianIndex(1.5)]] == [2]
    @test A[-0.5, CartesianIndex(3)] == A[-0.5, 3]
end
