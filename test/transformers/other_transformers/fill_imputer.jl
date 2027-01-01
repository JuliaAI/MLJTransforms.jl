
@testset "UnivariateFillImputer" begin
    vpure = rand(stable_rng, 10)
    v = vcat([missing, ], vpure)
    filler = median(vpure)
    imp = MLJTransforms.UnivariateFillImputer()
    f, = MLJBase.fit(imp, 1, v)
    vnew = [missing, 1.0, missing, 2.0, 3.0]
    @test MLJBase.transform(imp, f, vnew) ≈ [filler, 1.0, filler, 2.0, 3.0]

    vpure = MLJBase.coerce(rand(stable_rng, "abc", 100), OrderedFactor);
    v = vcat([missing, ], vpure)
    filler = mode(vpure)
    imp = MLJTransforms.UnivariateFillImputer()
    f, = MLJBase.fit(imp, 1, v)
    vnew = vcat([missing, ], vpure[end-10:end], [missing, ])
    @test MLJBase.transform(imp, f, vnew) ==
        vcat([filler, ], vpure[end-10:end], [filler, ])

    vpure = rand(stable_rng, Int, 10)
    v = vcat([missing, ], vpure)
    filler = round(Int, median(vpure))
    imp = MLJTransforms.UnivariateFillImputer()
    f, = MLJBase.fit(imp, 1, v)
    vnew = [missing, 1, missing, 2, 3]
    @test MLJBase.transform(imp, f, vnew) == [filler, 1, filler, 2, 3]

    @test_throws Exception MLJBase.transform(imp, f, [missing, "1", "2"])

    @test_throws ArgumentError MLJBase.fit(imp, 1, [missing, "1", "2"])

end


@testset "FillImputer" begin
    X = (
        x = [missing,ones(10)...],
        y = [missing,ones(10)...],
        z = [missing,ones(10)...]
        )

    imp = FillImputer()
    f,  = MLJBase.fit(imp, 1, X)

    fp = MLJBase.fitted_params(imp, f)
    @test fp.features_seen_in_fit == [:x, :y, :z]
    @test fp.univariate_transformer == MLJTransforms.UnivariateFillImputer()
    @test fp.filler_given_feature[:x] ≈ 1.0
    @test fp.filler_given_feature[:x] ≈ 1.0
    @test fp.filler_given_feature[:x] ≈ 1.0

    Xnew = MLJBase.selectrows(X, 1:5)
    Xt  = MLJBase.transform(imp, f, Xnew)
    @test all(.!ismissing.(Xt.x))
    @test Xt.x isa Vector{Float64} # no missing
    @test all(Xt.x .== 1.0)

    imp = FillImputer(features=[:x,:y])
    f,  = MLJBase.fit(imp, 1, X)
    Xt = MLJBase.transform(imp, f, Xnew)
    @test all(Xt.x .== 1.0)
    @test all(Xt.y .== 1.0)
    @test ismissing(Xt.z[1])

    # adding a new feature not seen in fit:
    Xnew = (x = X.x, y=X.y, a=X.x)
    @test_throws ArgumentError  MLJBase.transform(imp, f, Xnew)

    # mixture of features:
    X = (x = categorical([missing, missing, missing, missing,
                          "Old", "Young", "Middle", "Young",
                          "Old", "Young", "Middle", "Young"]),
         y = [missing, ones(11)...],
         z = [missing, missing, 1,1,1,1,1,5,1,1,1,1],
         a = rand("abc", 12))

    imp = FillImputer()
    f, = MLJBase.fit(imp, 1, X)
    Xnew = MLJBase.selectrows(X, 1:4)
    Xt = MLJBase.transform(imp, f, Xnew)

    @test all(.!ismissing.(Xt.x))
    @test all(.!ismissing.(Xt.y))
    @test all(.!ismissing.(Xt.z))
    @test all(.!ismissing.(Xt.a))

    @test Xt.x[1] == mode(skipmissing(X.x))
    @test Xt.y[1] == 1
    @test Xt.z[1] == 1

    # user specifies a feature explicitly that's not supported:
    imp = FillImputer(features=[:x, :a]) # :a of Unknown scitype not supported
    @test_logs (:info, r"Feature a will not") MLJBase.fit(imp, 1, X)

end

@testset "FillImputer on categorical new data with a different pool" begin
    # training column has three levels
    x = categorical(["a", "b", "c", "a", "b", "a", missing])
    imp = MLJTransforms.UnivariateFillImputer()
    f, = MLJBase.fit(imp, 0, x)
    filler = f.filler
    @test filler == "a"

    # new data built separately, only "a" and "b" occur, so its pool has two levels
    xnew = categorical(["b", "a", missing, "b"])
    @test length(levels(xnew)) == 2
    w = MLJBase.transform(imp, f, xnew)
    @test unwrap.(w) == ["b", "a", filler, "b"]
    @test !any(ismissing, w)

    # same pool as in fit, as before
    xnew_same_pool = categorical(["b", "a", missing, "b"])
    levels!(xnew_same_pool, ["a", "b", "c"])
    @test unwrap.(MLJBase.transform(imp, f, xnew_same_pool)) == ["b", "a", filler, "b"]

    # subset of the levels and no missing values: nothing to impute
    @test unwrap.(MLJBase.transform(imp, f, categorical(["b", "a"]))) == ["b", "a"]

    # new data with only missing values
    @test unwrap.(MLJBase.transform(imp, f, categorical(Union{Missing, String}[missing, missing]))) ==
        [filler, filler]

    # a level not seen in fit is still rejected
    @test_throws Exception MLJBase.transform(imp, f, categorical(["a", "b", "d", missing]))
    xsup = categorical(["a", "b", missing])
    levels!(xsup, ["a", "b", "c", "d"])
    @test_throws Exception MLJBase.transform(imp, f, xsup)

    # integer levels
    xi = categorical([1, 2, 3, 1, 2, 1, missing])
    fi, = MLJBase.fit(imp, 0, xi)
    @test unwrap.(MLJBase.transform(imp, fi, categorical(Union{Missing, Int}[2, missing]))) ==
        [2, fi.filler]

    # ordered factors: a subset of the levels is fine, and the result stays ordered
    xo = categorical(["low", "mid", "high", "low", "mid", "low", missing], ordered=true)
    fo, = MLJBase.fit(imp, 0, xo)
    wo = MLJBase.transform(imp, fo, categorical(["low", "mid", missing], ordered=true))
    @test unwrap.(wo) == ["low", "mid", fo.filler]
    @test isordered(wo)

    # ordered and unordered categorical data are still not mixed
    @test_throws Exception MLJBase.transform(imp, fo, categorical(["low", "mid", "high", missing]))
    @test_throws Exception MLJBase.transform(imp, f, categorical(["a", "b", "c", missing], ordered=true))

    # the table imputer goes through the same univariate transform
    X = (g = x, y = [1.0, 2, 3, 4, 5, 6, 7])
    timp = FillImputer()
    ft, = MLJBase.fit(timp, 0, X)
    Xt = MLJBase.transform(timp, ft, (g = xnew, y = [1.0, 2, 3, 4]))
    @test unwrap.(Xt.g) == ["b", "a", filler, "b"]
    @test Xt.y == [1.0, 2, 3, 4]
end

@testset "FillImputer and UnivariateFillImputer on all-missing (Vector{Missing}) data" begin
    v = fill(missing, 3)
    @test_throws ArgumentError MLJBase.fit(UnivariateFillImputer(), 0, v)

    X = (a = [1.0, missing, 3.0], empty_col = fill(missing, 3))
    imp = FillImputer()
    f, _, _ = MLJBase.fit(imp, 0, X)
    @test collect(keys(f.fitresult_given_feature)) == [:a]
    Xt = MLJBase.transform(imp, f, X)
    @test Xt.a == [1.0, 2.0, 3.0]
    @test all(ismissing, Xt.empty_col)

    imp_explicit = FillImputer(features=[:a, :empty_col])
    f2, _, _ = @test_logs(
        (:info, r"Feature empty_col will not be imputed .*Missing"),
        MLJBase.fit(imp_explicit, 1, X),
    )
    @test collect(keys(f2.fitresult_given_feature)) == [:a]
end

@testset "FillImputer preserves ordering and level order for OrderedFactor" begin
    # Training data with explicit custom level order; mode is "low"
    xo = categorical(["low", "low", "mid", "high", missing], ordered=true)
    levels!(xo, ["low", "mid", "high"])
    imp = MLJTransforms.UnivariateFillImputer()
    fo, = MLJBase.fit(imp, 0, xo)
    @test fo.filler == "low"

    # New data whose pool omits the filler ("low")
    xnew = categorical(["mid", "high", missing], ordered=true)
    levels!(xnew, ["mid", "high"])
    w = MLJBase.transform(imp, fo, xnew)
    @test unwrap.(w) == ["mid", "high", "low"]
    @test isordered(w)
    @test elscitype(w) == OrderedFactor{3}
    @test unwrap.(levels(w)) == ["low", "mid", "high"]
    # Input vector is not mutated
    @test unwrap.(levels(xnew)) == ["mid", "high"]
    @test isordered(xnew)

    # New data with Union{Missing, ...} eltype, no actual missing values, omitting filler
    xnew_nomiss = categorical(Union{Missing, String}["mid", "high"], ordered=true)
    levels!(xnew_nomiss, ["mid", "high"])
    w_nomiss = MLJBase.transform(imp, fo, xnew_nomiss)
    @test unwrap.(w_nomiss) == ["mid", "high"]
    @test isordered(w_nomiss)
    @test elscitype(w_nomiss) == OrderedFactor{3}
    @test unwrap.(levels(w_nomiss)) == ["low", "mid", "high"]

    # New data with all missing values
    xnew_allmiss = categorical(Union{Missing, String}[missing, missing], ordered=true)
    w_allmiss = MLJBase.transform(imp, fo, xnew_allmiss)
    @test unwrap.(w_allmiss) == ["low", "low"]
    @test isordered(w_allmiss)
    @test elscitype(w_allmiss) == OrderedFactor{3}
    @test unwrap.(levels(w_allmiss)) == ["low", "mid", "high"]

    # View input
    w_view = MLJBase.transform(imp, fo, @view xnew[1:3])
    @test unwrap.(w_view) == ["mid", "high", "low"]
    @test isordered(w_view)
    @test unwrap.(levels(w_view)) == ["low", "mid", "high"]

    # Table-level FillImputer and downstream ContinuousEncoder pipeline
    X_train = (grade = xo, x = [1.0, 2.0, 3.0, 4.0, 5.0])
    X_test  = (grade = xnew, x = [1.0, 2.0, 3.0])
    timp = FillImputer()
    ft, = MLJBase.fit(timp, 0, X_train)
    Xt = MLJBase.transform(timp, ft, X_test)
    @test isordered(Xt.grade)
    @test elscitype(Xt.grade) == OrderedFactor{3}
    @test unwrap.(levels(Xt.grade)) == ["low", "mid", "high"]

    pipe = FillImputer() |> ContinuousEncoder()
    mach = MLJBase.fit!(MLJBase.machine(pipe, X_train), verbosity=0)
    W_test = MLJBase.transform(mach, X_test)
    @test elscitype(W_test.grade) == Continuous
    @test W_test.grade == [2.0, 3.0, 1.0]
end

unwrap_callable_test(v) = [_get_callable_test(x) for x in v]
_get_callable_test(x) = ismissing(x) ? missing : (x isa CategoricalValue ? _get(x) : x)
isordered_callable_test(v::AbstractVector) = v isa CategoricalArray ? isordered(v) : false

struct CallableTestFill{T}
    value::T
end
(f::CallableTestFill)(x) = f.value

@testset "FillImputer and UnivariateFillImputer accept callable structs" begin
    c = categorical(Union{Missing,String}["a", "b", missing, "a"])
    o = categorical(Union{Missing,String}["low", "high", missing, "low"]; ordered=true)
    cases = (
        (:continuous_fill, Union{Missing,Float64}[1.0, 3.0, missing, 1.0], 0.0),
        (:count_fill, Union{Missing,Int}[1, 3, missing, 1], 0),
        (:finite_fill, c, c[2]),
        (:finite_fill, o, o[2]),
    )
    for (field, v, value) in cases, use_struct in (false, true)
        filler = use_struct ? CallableTestFill(value) : (x -> value)
        uni = UnivariateFillImputer(; (field => filler,)...)
        @test getproperty(uni, field) === filler
        fu, = MLJBase.fit(uni, 0, v)
        outu = MLJBase.transform(uni, fu, v)
        @test isequal(unwrap_callable_test(outu),
                  unwrap_callable_test(replace(v, missing => value)))

        table = FillImputer(; (field => filler,)...)
        @test getproperty(table, field) === filler
        ft, = MLJBase.fit(table, 0, (x=v,))
        out = MLJBase.transform(table, ft, (x=v,)).x
        @test out == outu
        @test MLJBase.fitted_params(table, ft) |> (p -> p.filler_given_feature[:x]) == value
        if isordered_callable_test(v)
            @test isordered(out)
            @test rawlevels(out) == rawlevels(v)
        end
        @test ismissing(v[3])
    end

    # Default imputation is unchanged.
    X = (continuous=Union{Missing,Float64}[1.0, 3.0, missing, 5.0],
         count=Union{Missing,Int}[1, 3, missing, 5],
         categorical=c)
    for model in (UnivariateFillImputer(), FillImputer())
        @test model.continuous_fill === MLJTransforms._median
        @test model.count_fill === MLJTransforms._round_median
        @test model.finite_fill === MLJTransforms._mode
        @test isempty(MLJBase.MLJModelInterface.clean!(model))
    end
    default = FillImputer()
    fd, = MLJBase.fit(default, 0, X)
    Y = MLJBase.transform(default, fd, X)
    @test Y.continuous == [1.0, 3.0, 3.0, 5.0]
    @test Y.count == [1, 3, 3, 5]
    @test _get(Y.categorical[3]) == "a"

    # Fields remain mutable and existing functions still work.
    mutable_model = FillImputer(continuous_fill=CallableTestFill(0.0))
    closure = x -> 2.0
    mutable_model.continuous_fill = closure
    @test mutable_model.continuous_fill === closure
    mutable_model.continuous_fill = CallableTestFill(4.0)
    fm, = MLJBase.fit(mutable_model, 0, X)
    @test MLJBase.transform(mutable_model, fm, X).continuous == [1.0, 3.0, 4.0, 5.0]

    # The compatibility check on imputed values is still enforced.
    bad = UnivariateFillImputer(continuous_fill=CallableTestFill("not a number"))
    @test_throws ErrorException begin
        fb, = MLJBase.fit(bad, 0, X.continuous)
        MLJBase.transform(bad, fb, X.continuous)
    end
end
