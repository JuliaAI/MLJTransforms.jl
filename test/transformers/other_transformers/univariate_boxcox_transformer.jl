
@testset "U-boxcox" begin
    # create skewed non-negative vector with a zero value:
    Random.seed!(1551)
    v = abs.(randn(1000))
    v = v .- minimum(v)

    t  = UnivariateBoxCoxTransformer(shift=true)
    f, = MLJBase.fit(t, 2, v)

    e = v - MLJBase.inverse_transform(t, f, MLJBase.transform(t, f, v))
    @test sum(abs, e) <= 5000*eps()

    # infos = MLJTransforms.info_dict(t)

    # @test infos[:name] == "UnivariateBoxCoxTransformer"
    # @test infos[:input_scitype] == AbstractVector{MLJBase.Continuous}
    # @test infos[:output_scitype] == AbstractVector{MLJBase.Continuous}
end

# vector type that counts how many times its elements are read:
struct CountingVector{T} <: AbstractVector{T}
    data::Vector{T}
    reads::Base.RefValue{Int}
end
CountingVector(data) = CountingVector(data, Ref(0))
Base.size(v::CountingVector) = size(v.data)
Base.IndexStyle(::Type{<:CountingVector}) = IndexLinear()
function Base.getindex(v::CountingVector, i::Int)
    v.reads[] += 1
    return v.data[i]
end

@testset "U-boxcox: standardize is linear in length (#122)" begin
    rng = StableRNGs.StableRNG(122)
    v = exp.(randn(rng, 1000))

    # same values as the naive formula:
    z = MLJTransforms.standardize(v)
    @test z ≈ (v .- mean(v)) ./ std(v)
    @test mean(z) ≈ 0 atol = 1e-12
    @test std(z) ≈ 1

    # mean and std are computed once, not once per element, so the
    # number of element reads is a small multiple of `length(v)`
    # (previously it was of order `length(v)^2`):
    cv = CountingVector(v)
    @test MLJTransforms.standardize(cv) ≈ z
    @test cv.reads[] <= 5 * length(v)
end
