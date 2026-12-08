@testset "actualfeatures" begin
    # No column provided, A has scitype Continuous, B has scitype Count
    table = (A = [1., 2., 3.], B = [4, 5, 6], C = ["x₁", "x₂", "x₃"])
    @test MLJTransforms.actualfeatures(nothing, table) == (:A, :B)
    # Column provided
    @test MLJTransforms.actualfeatures([:A, :B], table) == (:A, :B)
    # Column provided, not in table
    @test_throws(
        MLJTransforms.ERR_FEATURE_MISSING([:D,]),
        MLJTransforms.actualfeatures([:A, :D], table),
    )
    # Non Infinite scitype column provided
    @test_throws(
        MLJTransforms.ERR_FEATURE_SCITYPE(:C),
        MLJTransforms.actualfeatures([:A, :C], table),
    )

    table = (
        x = [1.6, 1.7],
        y = [42, missing],
        z = ["cat", "dog"],
        w = ["cat", missing],
    )
    @test MLJTransforms.actualfeatures(nothing, table) == (:x, :y)
end

@testset "new_names" begin

    # no conflicts:

    premonomials = [[:x, :y], [:x, :z], [:y, :z], [:x, :y, :z]]
    existing_names = [:x, :y, :z]
    @test MLJTransforms.new_names(existing_names, premonomials) == (:x_y, :x_z, :y_z, :x_y_z)
    # external conflicts:

    existing_names = [:x_y, :y, :z]
    @test MLJTransforms.new_names(existing_names, premonomials) ==
        (:x!_y!, :x!_z!, :y!_z!, :x!_y!_z!)

    existing_names = [:x_y, :x!_y!, :x, :y, :z]
    @test MLJTransforms.new_names(existing_names, premonomials) == (
        :x!!_y!!,
        :x!!_z!!,
        :y!!_z!!,
        :x!!_y!!_z!!,
    )

    # internal conflicts:

    existing_names =  [:a, :b_c, :a_b, :c]
    premonomials = [[:a, :b_c], [:a_b, :c], [:a, :c]]
    @test MLJTransforms.new_names(existing_names, premonomials) ==
        (:a!_b_c!, :a_b!_c!, :a!_c!)
end

true
