using QuasiArrays, Test
import QuasiArrays: ReshapedQuasiArray

@testset "quasireshapedarray" begin
    A = QuasiArray(randn(2,3), (0:0.5:0.5, 1:0.5:2))
    @test_throws ErrorException vec(A)
    @test_throws ErrorException reshape(A)

    @testset "Shared reshaping" begin
        A = QuasiArray(reshape(1:6, 2, 3), ([0.25, 1.5], 3:5))
        B = reshape(A, 3, 2)
        @test B isa ReshapedQuasiArray
        @test parent(B) === A
        @test Base.mightalias(A, B)
        @test Array(B) == reshape(parent(A), 3, 2)
        @test B[5] == 5
        B[2, 2] = -5
        @test A[0.25, 5] == -5
        B[6] = -6
        @test A[1.5, 5] == -6
        @test_throws BoundsError B[7]
        @test_throws BoundsError B[4, 1]
        @test_throws DimensionMismatch reshape(A, (2, 4))
        @test_throws ArgumentError reshape(A, (-2, -3))

        C = Base.unalias(A, B)
        @test C isa ReshapedQuasiArray
        @test !Base.mightalias(A, C)
        C[2, 2] = 5
        @test A[0.25, 5] == -5

        v = reshape(A, 6)
        @test v[5] == -5
        v[6] = 6
        @test A[1.5, 5] == 6

        r = Inclusion(2:6)
        row = reshape(r, 1, 5)
        @test parent(row) === r
        @test axes(row) == (Base.OneTo(1), axes(r, 1))
        @test Array(row) == permutedims(2:6)
        @test row[1, 2] == 2
        @test row[1] == 2
        @test axes(reshape(r, 1, 5, 1)) == (Base.OneTo(1), axes(r, 1), Base.OneTo(1))

        single = QuasiVector(["only"], [0.25])
        scalar = reshape(single, ())
        @test scalar[] == "only"
        scalar[] = "changed"
        @test single[0.25] == "changed"
    end
end
