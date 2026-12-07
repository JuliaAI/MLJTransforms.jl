using MLJTransforms
using Test
using MLJBase
using StableRNGs

@testset "UnivariateBoxCox" begin
    # create some normal data:
    rng = StableRNG(123)
    u = 3*randn(1000)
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
