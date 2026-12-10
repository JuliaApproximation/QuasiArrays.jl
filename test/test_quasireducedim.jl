using QuasiArrays, Test

@testset "reducedim" begin
    A = QuasiArray(randn(2,3), (0:0.5:0.5, 1:0.5:2))

    @test prod(A) ≈ prod(A.parent)
    @test prod(A; dims=1) ≈ QuasiArray(prod(A.parent; dims=1), (1:1, 1:0.5:2))
    @test prod(A; dims=2) ≈ QuasiArray(prod(A.parent; dims=2), (0:0.5:0.5, 1:1))

    @test any(isreal,A) ≈ any(isreal,A.parent)
    @test any(isreal,A; dims=1) ≈ QuasiArray(any(isreal,A.parent; dims=1), (1:1, 1:0.5:2))
    @test any(isreal,A; dims=2) ≈ QuasiArray(any(isreal,A.parent; dims=2), (0:0.5:0.5, 1:1))

    @test all(isreal,A) ≈ all(isreal,A.parent)
    @test all(isreal,A; dims=1) ≈ QuasiArray(all(isreal,A.parent; dims=1), (1:1, 1:0.5:2))
    @test all(isreal,A; dims=2) ≈ QuasiArray(all(isreal,A.parent; dims=2), (0:0.5:0.5, 1:1))

    @test minimum(A) ≈ minimum(A.parent)
    @test_broken minimum(A; dims=1) ≈ QuasiArray(minimum(A.parent; dims=1), (1:1, 1:0.5:2))
    @test_broken minimum(A; dims=2) ≈ QuasiArray(minimum(A.parent; dims=2), (0:0.5:0.5, 1:1))

    @testset "Counts and initialized reductions" begin
        values = [1 3 4; 0 2 -1]
        A = QuasiMatrix(values, [0.25, 1.5], 3:5)
        flags = A .> 0
        @test count(flags) == 4
        @test any(flags; dims=1) == QuasiMatrix(any(values .> 0; dims=1), Base.OneTo(1), 3:5)
        for d in (1, 2)
            hits = count(>(0), A; dims=d, init=2)
            @test parent(hits) == count(>(0), values; dims=d, init=2)
            @test axes(hits, 3 - d) == axes(A, 3 - d)
            @test Base.count!(>(0), hits, A) === hits
            @test parent(hits) == count(>(0), values; dims=d)
            @test Base.count!(hits, flags; init=false) === hits
            @test parent(hits) == 2 .* count(>(0), values; dims=d)
            @test parent(mapreduce(identity, +, A; dims=d, init=5)) ==
                  mapreduce(identity, +, values; dims=d, init=5)
        end
        @test mapreduce(*, +, A, A) == sum(abs2, values)
        @test sum(A; dims=3) == A
    end

    @testset "minimum/maximum/extrema" begin
        v = QuasiVector([1,0,2,3,0], 0:0.5:2)
        @test minimum(v) == 0
        @test maximum(v) == 3
        @test extrema(v) == (0,3)
    end

    @testset "collect" begin
        @test [exp(t) for t in Inclusion(0:0.5:1)][0.5] ≈ exp(0.5)
        @test [exp(x*cos(y)) for x in Inclusion(0:0.5:1), y in Inclusion(1:0.5:2)][0.5,1.5] ≈ exp(0.5*cos(1.5))
        v = [[exp(t),cos(t)] for t in Inclusion(0:0.5:1)]
        @test eltype(v) == Vector{Float64}
        @test v[0.5] ≈ [exp(0.5),cos(0.5)]
    end

end
