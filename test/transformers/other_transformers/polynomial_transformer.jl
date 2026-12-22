using MLJTransforms
import MLJBase
using Test
import DataFrames.DataFrame
using Combinatorics

@testset "PolynomialTransformer" begin
    @testset "helper functions" begin
        @test collect(Combinatorics.with_replacement_combinations((:x, :y, :z), 2)) ==
            [[:x, :x], [:x, :y], [:x, :z], [:y, :y], [:y, :z], [:z, :z]]
        @test MLJTransforms.premonomials(
            (:x, :y, :z),
            3,
            MLJTransforms.WithoutRepetitions(),
        ) == [[:x, :y], [:x, :z], [:y, :z], [:x, :y, :z]]
        @test MLJTransforms.premonomials(
            (:x, :y, :z),
            3,
            MLJTransforms.WithRepetitions(),
        ) == [[:x, :x], [:x, :y], [:x, :z], [:y, :y], [:y, :z], [:z, :z], [:x, :x, :x],
              [:x, :x, :y], [:x, :x, :z], [:x, :y, :y], [:x, :y, :z], [:x, :z, :z],
              [:y, :y, :y], [:y, :y, :z], [:y, :z, :z], [:z, :z, :z]]
    end


    # # INTERACTIONS ONLY

    @testset "interactions only" begin
        # Check constructor sanity checks:
        @test_logs(
            (:warn, MLJTransforms.WARN_DEGREE),
            PolynomialTransformer(interactions_only=true, degree = 0),
        )

        X = (A = [1, 2, 3], B = [4, 5, 6], C = [7, 8, 9])
        # Default degree=2, features=nothing, i.e., all columns
        Xt = MLJBase.transform(PolynomialTransformer(interactions_only=true), nothing, X)
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54]
        )
        # degree=3, features=nothing, ie all columns
        Xt = MLJBase.transform(
            PolynomialTransformer(interactions_only=true,degree=3),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54],
            A_B_C = [28, 80, 162]
        )
        # degree=2, features=[:A, :B], ie all columns
        Xt = MLJBase.transform(
            PolynomialTransformer(interactions_only=true, degree=2, features=[:A, :B]),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            A_B = [4, 10, 18]
        )
        # degree=3, features=[:A, :B, :C], some non continuous columns
        X = merge(X, (D = ["x₁", "x₂", "x₃"],))
        Xt = MLJBase.transform(
            PolynomialTransformer(interactions_only=true, degree=3, features=[:A, :B, :C]),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            D = ["x₁", "x₂", "x₃"],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54],
            A_B_C = [28, 80, 162]
        )
        # degree=2, features=nothing, only continuous columns are dealt with
        Xt = MLJBase.transform(
            PolynomialTransformer(interactions_only=true, degree=2),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            D = ["x₁", "x₂", "x₃"],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54],
        )
    end

    @testset "all terms" begin
        # Check constructor sanity checks:
        @test_logs(
            (:warn, MLJTransforms.WARN_DEGREE),
            PolynomialTransformer(degree = 0),
        )

        X = (A = [1, 2, 3], B = [4, 5, 6])
        # Default degree=2, features=nothing, i.e., all columns
        Xt = MLJBase.transform(PolynomialTransformer(), nothing, X)
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            A_A = [1, 4, 9],
            A_B = [4, 10, 18],
            B_B = [16, 25, 36],
        )

        # degree=3, features=nothing, ie all columns
        Xt = MLJBase.transform(
            PolynomialTransformer(degree=3),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            A_A = [1, 4, 9],
            A_B = [4, 10, 18],
            B_B = [16, 25, 36],
            A_A_A = [1, 8, 27],
            A_A_B = [4, 20, 54],
            A_B_B = [16, 50, 108],
            B_B_B = [64, 125, 216],
        )

        # degree=2, some non continuous columns
        X = merge(X, (D = ["x₁", "x₂", "x₃"],))
        Xt = MLJBase.transform(
            PolynomialTransformer(degree=2),
            nothing,
            X,
        )
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            D = ["x₁", "x₂", "x₃"],
            A_A = [1, 4, 9],
            A_B = [4, 10, 18],
            B_B = [16, 25, 36],
        )
    end

    @testset "name conflicts" begin
        # https://github.com/JuliaAI/MLJTransforms.jl/issues/120

        # "external" conflict:
        X = (A = [1.0, 2.0, 3.0], B = [4.0, 5.0, 6.0], A_B = [100.0, 200.0, 300.0])
        Xt = MLJBase.transform(
            machine(PolynomialTransformer(degree=2, features=[:A, :B])),
            X,
        )
        @test Xt == (
            A = [1.0, 2.0, 3.0],
            B = [4.0, 5.0, 6.0],
            A_B = [100.0, 200.0, 300.0],
            A!_A! = [1.0, 4.0, 9.0],
            A!_B! = [4.0, 10.0, 18.0],
            B!_B! = [16.0, 25.0, 36.0],
        )

        # "internal" conflict:
        Z = (a = [1.0, 2.0], b_c = [3.0, 4.0], a_b = [5.0, 6.0], c = [7.0, 8.0])
        Xt = MLJBase.transform(machine(PolynomialTransformer(interactions_only=true)), Z)
        @test Xt == (
            a = [1.0, 2.0],
            b_c = [3.0, 4.0],
            a_b = [5.0, 6.0],
            c = [7.0, 8.0],
            a!_b_c! = [3.0, 8.0],
            a!_a_b! = [5.0, 12.0],
            a!_c! = [7.0, 16.0],
            b_c!_a_b! = [15.0, 24.0],
            b_c!_c! = [21.0, 32.0],
            a_b!_c! = [35.0, 48.0],
        )

        # composing polynomial transformations:
        Z = (A = [1.0, 2.0, 3.0], B = [4.0, 5.0, 6.0])
        poly = PolynomialTransformer(interactions_only=true, degree=2)
        Zt = MLJBase.transform(machine(poly), Z)
        Ztt = MLJBase.transform(machine(poly), Zt)
        @test Ztt == (
            A = [1.0, 2.0, 3.0], B = [4.0, 5.0, 6.0],
            A_B = [4.0, 10.0, 18.0],
            A!_B! = [4.0, 10.0, 18.0],
            A!_A_B! = [4.0, 20.0, 54.0],
            B!_A_B! = [16.0, 50.0, 108.0],
        )
    end

    @testset "non-native table types" begin
        X = (A = [1, 2, 3], B = [4, 5, 6], C = [7, 8, 9]) |> DataFrame
        Xt = MLJBase.transform(PolynomialTransformer(interactions_only=true), nothing, X)
        @test Xt == DataFrame((
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54]
        ))
    end

    @testset "all-missing (Vector{Missing}) column is ignored" begin
        X = (a = [1.0, 2.0, 3.0], empty_col = fill(missing, 3))
        Xt = MLJBase.transform(PolynomialTransformer(), nothing, X)
        @test Tables.columnnames(Xt) == (:a, :empty_col, :a_a)
        @test Xt.a_a == [1.0, 4.0, 9.0]
        @test all(ismissing, Xt.empty_col)
        @test_throws MLJTransforms.ERR_FEATURE_SCITYPE(:empty_col) MLJBase.transform(
            PolynomialTransformer(features=[:a, :empty_col]),
            nothing,
            X,
        )
    end

    @testset "row table types" begin
        X = (A = [1, 2, 3], B = [4, 5, 6], C = [7, 8, 9]) |> Tables.rowtable
        Xt = MLJBase.transform(PolynomialTransformer(interactions_only=true), nothing, X)
        @test Xt == (
            A = [1, 2, 3],
            B = [4, 5, 6],
            C = [7, 8, 9],
            A_B = [4, 10, 18],
            A_C = [7, 16, 27],
            B_C = [28, 40, 54]
        ) |> Tables.rowtable
    end
end

true
