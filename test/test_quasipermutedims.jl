using QuasiArrays, LinearAlgebra, Test


@testset "permutedims" begin
    A = QuasiArray(randn(5,2), (0:0.5:2, [1,4]))
    P = permutedims(A)
    @test P isa PermutedDimsQuasiArray
    @test size(P) == reverse(size(A))
    @test axes(P) == reverse(axes(A))
    @test P[4,0.5] == A[0.5,4]
    @test similar(P) isa QuasiArray
    @test similar(P, Float32, (2, 3)) isa Matrix{Float32}
    @test size(similar(P, Float32, (2, 3))) == (2, 3)
    P[4,0.5] = 2
    @test A[0.5,4] ≡ 2.0

    @testset "Explicit permutations" begin
        cube = QuasiArray(reshape(1:12, 2, 3, 2), (0:0.5:0.5, [1, 3, 4], [2, 4]))
        perm = [3, 1, 2]
        permuted = PermutedDimsQuasiArray(cube, perm)
        @test axes(permuted) == (axes(cube, 3), axes(cube, 1), axes(cube, 2))
        @test Array(permuted) == permutedims(parent(cube), perm)
        @test_throws ArgumentError PermutedDimsQuasiArray(cube, (2, 1))
        @test_throws ArgumentError PermutedDimsQuasiArray(cube, (1, 1, 3))

        for order in (perm, Tuple(perm))
            reordered = permutedims(cube, order)
            @test axes(reordered) == axes(permuted)
            @test Array(reordered) == permutedims(parent(cube), perm)
            reordered[4, 0.5, 3] = -1
            @test permuted[4, 0.5, 3] == cube[0.5, 3, 4] == 10
        end
        @test_throws ArgumentError permutedims(cube, (2, 1))
        @test_throws ArgumentError permutedims(cube, (1, 1, 3))

        scalar = QuasiArray(fill("scalar"), ())
        reordered = permutedims(scalar, ())
        @test axes(reordered) == ()
        @test reordered[] == "scalar"
        reordered[] = "changed"
        @test scalar[] == "scalar"
    end

    @testset "Diag of view" begin
        # this is used in ContinuumArrays
        D = Diagonal(view(A, 0.0, [1,4]))
        @test permutedims(D) ≡ D
    end

    @testset "vec" begin
        a = QuasiVector(randn(3),[0,2,3])
        @test permutedims(a) == a'
        @test permutedims(a .+ im) == transpose(a .+ im)
    end

    @testset "Nonnumeric rows" begin
        labels = QuasiVector(["left", "right"], [-0.5, 1.5])
        row = permutedims(labels)
        @test row isa QuasiArrays.ReshapedQuasiArray
        @test parent(row) === labels
        @test axes(row) == (Base.OneTo(1), axes(labels, 1))
        @test Array(row) == ["left" "right"]
        @test reshape(labels, (1, 2)) == row
        @test_throws DimensionMismatch reshape(labels, (1, 3))
        @test Base.mightalias(row, labels)
        row[1, 1.5] = "second"
        @test labels[1.5] == "second"
        labels[-0.5] = "first"
        @test row[1, -0.5] == "first"
        @test_throws BoundsError row[2, -0.5]
        @test_throws BoundsError row[1, 0.0] = "outside"

        blocks = QuasiVector([[1 2; 3 4]], [0.25])
        @test permutedims(blocks)[1, 0.25] === blocks[0.25]
        @test size(permutedims(QuasiVector(String[]))) == (1, 0)
    end
end
