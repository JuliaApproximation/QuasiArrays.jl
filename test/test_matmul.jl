using QuasiArrays, ArrayLayouts, LinearAlgebra, Test
import QuasiArrays: apply

@testset "Multiplication" begin
    @testset "Diag * Inclusion" begin
        A = QuasiDiagonal(Inclusion(0:0.1:1))
        @test rowsupport(A,0.1) == colsupport(A,0.1) == 0.1
        b = Inclusion(0:0.1:1)
        Ab = A*b
        @test Ab[0.1] ≈ 0.1^2
        @test_throws DimensionMismatch A*Inclusion(1:2)

        @test A*A isa QuasiDiagonal
        @test (A*A)[0.1,0.1] ≈ A[0.1,0.1]^2
    end
    @testset "Quasi * Quasi" begin
        A = QuasiArray(rand(3,3),(0:0.5:1,0:0.5:1))
        @test *(A) == A
        @test A*A isa QuasiArray
        @test QuasiArray(A*A) == QuasiArray(A.parent*A.parent,A.axes)
    end
    @testset "Quasi * Array" begin
        A = QuasiArray(rand(3,3),(0:0.5:1,Base.OneTo(3)))
        B = rand(3,3)
        @test A*B isa QuasiArray
        @test QuasiArray(A*B) ≈ QuasiArray(A.parent*B,A.axes)
        @test B*A' isa QuasiArray
        @test (A*B)[0.5,1] ≈ (Array(A)*B)[2,1]
    end

    @testset "Triple" begin
        A = QuasiArray(rand(3,3),(0:0.5:1,0:0.5:1))
        @test A isa QuasiArray
        @test Array(A*A) ≈ Array(A)^2
        @test Array(A*A*A) ≈ Array(A)^3
    end

    @testset "absvec" begin
        a = QuasiArray(rand(3),(0:0.5:1,))
        c = QuasiArray(rand(3) .+ im .* randn(3),(0:0.5:1,))
        @test a'a ≈ transpose(a)a ≈ dot(a,a)
        @test c'c ≈ dot(c,c)
        @test transpose(c)c ≈ transpose(c.parent)*c.parent
    end
end

@testset "QuasiDiagonal operations" begin
    ax = [1, 3, 5]
    d = QuasiVector([2.0, 3.0, 5.0], ax)
    D = QuasiDiagonal(d)
    @test size(D, 1) == size(D, 2) == 3
    @test size(D, 3) == 1
    @test_throws ArgumentError size(D, 0)
    @test tr(D) == 10
    @test factorize(D) === D

    z = [1 + 2im, -3im, 4 - im]
    Z = QuasiDiagonal(QuasiVector(z, ax))
    @test parent(adjoint(Z)) == QuasiVector(conj.(z), ax)
    @test parent(real(Z)) == QuasiVector(real.(z), ax)
    @test parent(imag(Z)) == QuasiVector(imag.(z), ax)
    @test iszero(QuasiDiagonal(QuasiVector(zeros(3), ax)))
    @test isone(QuasiDiagonal(QuasiVector(ones(3), ax)))

    dest = similar(D, Float32)
    @test copyto!(dest, D) === dest
    @test dest == D
    @test eltype(dest) === Float32
    @test_throws ArgumentError D[1, 3] = 1
    D[1, 3] = 0
    D[3, 3] = 7
    @test d[3] == 7

    blocks = QuasiDiagonal(QuasiVector([ones(2, 1), ones(1, 3)], [1, 3]))
    @test blocks[1, 3] == zeros(2, 3)
    @test blocks[3, 1] == zeros(1, 1)

    @test size(D) == (3, 3)
    @test QuasiDiagonal{Float64}(D) === D
    @test convert(QuasiDiagonal{Float64}, D) === D
    @test transpose(D) === D
    @test parent(-D) == -d
    @test parent(D + D) == 2d
    @test iszero(D - D)
    @test parent(D / 2) == d / 2
    @test parent(exp(D)) ≈ exp.(d)
    @test parent(transpose(blocks))[1] == transpose(parent(blocks)[1])
    @test parent(adjoint(blocks))[3] == adjoint(parent(blocks)[3])
end
