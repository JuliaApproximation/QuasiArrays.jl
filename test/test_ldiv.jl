using QuasiArrays, LinearAlgebra, LazyArrays, Test

@testset "ldiv" begin
    A = QuasiArray(randn(5,5), (0:0.5:2, 1:0.5:3))
    b = QuasiArray(randn(5), (0:0.5:2,))
    L = Ldiv(A, b)
    @test axes(L) == (axes(A,2),)
    @test similar(L) isa QuasiVector
    @test A\b == copy(L) == QuasiArray(parent(A)\parent(b), (1:0.5:3,))

    B = QuasiArray(randn(5,3), (0:0.5:2,Base.OneTo(3)))
    L = Ldiv(A, B)
    @test axes(L) == (axes(A,2),axes(B,2))
    @test similar(L) isa QuasiMatrix
    @test A\B == copy(L) == QuasiArray(parent(A)\parent(B), (1:0.5:3,Base.OneTo(3)))


    A = QuasiArray(randn(5,5), (Base.OneTo(5), 0:0.5:2))
    v = randn(5)
    @test A\v == QuasiArray(parent(A)\v, (0:0.5:2,))
    @test A' \ b == parent(A)' \ parent(b)

    @testset "mixed ordinary and quasi axes" begin
        a = [2.0 1; 0 4]
        b = [5.0, 8]
        rhs = [5.0 7; 8 12]
        rowaxis = Base.OneTo(2)
        colaxis = [0.25, 1.5]
        A = QuasiMatrix(a, rowaxis, colaxis)
        B = QuasiMatrix(rhs, rowaxis, colaxis)

        X = a \ B
        @test axes(X) == (rowaxis, axes(B, 2))
        @test Array(X) ≈ a \ rhs

        L = Ldiv(A, B)
        @test axes(similar(L)) == (axes(A, 2), axes(B, 2))
        @test Array(copy(L)) ≈ a \ rhs

        @test a \ QuasiVector(b, rowaxis) ≈ a \ b
        @test QuasiMatrix(a) \ b ≈ a \ b
    end
end
