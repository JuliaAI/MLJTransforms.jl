using MLJTransforms
using Test
using MLJBase
using StableRNGs

@testset "UnivariateBoxCox" begin
    # create some normal data:
    rng = StableRNG(123)
    u = 3*randn(rng, 1000)
    u = u .- minimum(u) .+ eps()

    # check `normality` function:
    @test 1 - MLJTransforms.normality(u) < 1e-3

    # create log-normal data:
    w = exp.(u)

    # fit with n=18, to ensure λ = 0 is one of the values evaluated:
    t  = UnivariateBoxCoxTransformer(n=18)
    f, = MLJBase.fit(t, 0, w)
    λ, c = MLJBase.fitted_params(t, f)
    @test λ == 0
    @test c == 0

    # since λ=0, the input domain is open on the left:
        @test_throws(
            MLJTransforms.ERR_BOX_COX_DOMAIN_STRONG(-c, c),
            MLJBase.transform(t, f, [-c,],),
    )
    # just inside the domain is okay:
    x = -c + eps()
    MLJBase.transform(t, f, x)

    # create skewed non-negative vector with a zero value:
    v = abs.(randn(rng, 1000))
    v = v .- minimum(v)

    # train, allowing shift:
    t  = UnivariateBoxCoxTransformer(shift=true)
    f, = MLJBase.fit(t, 0, v)
    λ, c = MLJBase.fitted_params(t, f)
    @test c ≈ mean(v)*0.2

    e = v - MLJBase.inverse_transform(t, f, MLJBase.transform(t, f, v))
    @test sum(abs, e) <= 5000*eps()

    # since λ !=0, inputs on the lower boundary of domain are okay:
    MLJBase.transform(t, f, [-c,],)
    # below that is not okay:
    x = -c -eps()
    @test_throws(
        MLJTransforms.ERR_BOX_COX_DOMAIN_WEAK(x, c),
        MLJBase.transform(t, f, [x,],),
    )

    # train, disallowing shift:
    t  = UnivariateBoxCoxTransformer()
    # without shift, the zero value(s) will trip fit!:
    @test_throws MLJTransforms.ERR_BOX_COX_FIT_DOMAIN2 MLJBase.fit(t, 0, v)
    # as will negative values:
    @test_throws MLJTransforms.ERR_BOX_COX_FIT_DOMAIN(-0.1) MLJBase.fit(t, 0, v .- 0.1)
    # as will negative values:
    # shift data slightly to remove zeros, and train:
    v_plus = v .+ eps()
    f, = MLJBase.fit(t, 0, v_plus)
    λ, c = MLJBase.fitted_params(t, f)
    @test c == 0

    # since λ !=0, inputs on the lower boundary of domain are okay:
    MLJBase.transform(t, f, [-c,],)
    # below that is not okay:
    x = -c -eps()
    @test_throws(
        MLJTransforms.ERR_BOX_COX_DOMAIN_WEAK(x, c),
        MLJBase.transform(t, f, [x,],),
    )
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
