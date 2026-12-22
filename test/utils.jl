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

struct _CustomNonNegInt <: Integer
    val::Int
end
function Base.convert(::Type{_CustomNonNegInt}, x::Integer)
    x < 0 && throw(InexactError(:_CustomNonNegInt, _CustomNonNegInt, x))
    return _CustomNonNegInt(Int(x))
end
Base.:(==)(a::_CustomNonNegInt, b::Integer) = a.val == b
Base.:(==)(a::Integer, b::_CustomNonNegInt) = a == b.val

@testset "new_level_type" begin
    # kept when the new level converts exactly:
    @test MLJTransforms.new_level_type(String, "missing") == String
    @test MLJTransforms.new_level_type(Char, 'm') == Char
    @test MLJTransforms.new_level_type(Float64, -1) == Float64
    @test MLJTransforms.new_level_type(Float32, 0.5f0) == Float32
    @test MLJTransforms.new_level_type(Int32, Int64(-1)) == Int32
    @test MLJTransforms.new_level_type(UInt8, 4) == UInt8
    # widened otherwise:
    @test MLJTransforms.new_level_type(Bool, -1) == Int
    @test MLJTransforms.new_level_type(UInt8, -1) == Int
    @test MLJTransforms.new_level_type(Int8, -129) == Int
    @test MLJTransforms.new_level_type(Int, 0.5) == Float64
    @test MLJTransforms.new_level_type(Float32, 0.1) == Float64
    # categorical levels are treated as the values they wrap:
    @test MLJTransforms.new_level_type(Char, categorical(["a"])[1]) == Any
    @test MLJTransforms.new_level_type(Char, categorical(['a'])[1]) == Char
    @test MLJTransforms.new_level_type(Int, categorical([1, 2])[1]) == Int
    @test MLJTransforms.new_level_type(String, SubString("missing", 1, 3)) == String
    @test MLJTransforms.new_level_type(BigInt, -0.0) == BigFloat
    @test MLJTransforms.new_level_type(BigInt, -4.0) == BigInt
    # custom Integer subtypes without typemin/typemax:
    @test MLJTransforms.new_level_type(_CustomNonNegInt, 3) == _CustomNonNegInt
    @test MLJTransforms.new_level_type(_CustomNonNegInt, -1) ==
        promote_type(_CustomNonNegInt, Int)
    @test MLJTransforms.new_level_type(_CustomNonNegInt, 0.5) ==
        promote_type(_CustomNonNegInt, Float64)
end
