
@testset "standardization" begin 

    # UnivariateStandardizer:
    stand = UnivariateStandardizer()
    f,    = MLJBase.fit(stand, 1, [0, 2, 4])
    @test round.(Int, MLJBase.transform(stand, f, [0,4,8])) == [-1.0,1.0,3.0]
    @test round.(Int, MLJBase.inverse_transform(stand, f, [-1, 1, 3])) ==
        [0, 4, 8]
    # infos = MLJTransforms.info_dict(stand)

    N = 5
    rand_char = rand("abcefgh", N)
    while length(unique(rand_char)) < 2
        rand_char = rand("abcefgh", N)
    end
    X = (OverallQual  = rand(UInt8, N),
         GrLivArea    = rand(N),
         Neighborhood = categorical(rand_char, ordered=true),
         x1stFlrSF    = sample(1:10, N, replace=false),
         TotalBsmtSF  = rand(N))

    # introduce a field of type `Char`:
    x1 = categorical(map(Char, (X.OverallQual |> collect)))

    X = (x1=x1, x2=X[2], x3=X[3], x4=X[4], x5=X[5])

    stand = Standardizer()
    f,    = MLJBase.fit(stand, 1, X)
    Xnew  = MLJBase.transform(stand, f, X)

    # test inverse:
    XX = MLJBase.inverse_transform(stand, f, Xnew)
    @test MLJBase.schema(X) == MLJBase.schema(XX)
    @test XX.x1 == X.x1
    @test XX.x2 ≈ X.x2
    @test XX.x3 == X.x3
    @test XX.x4 == X.x4
    @test XX.x5 ≈ X.x5

    # test transformation:
    @test Xnew[1] == X[1]
    @test MLJBase.std(Xnew[2]) ≈ 1.0
    @test Xnew[3] == X[3]
    @test Xnew[4] == X[4]
    @test MLJBase.std(Xnew[5]) ≈ 1.0

    # test feature specification (ignore=false):
    stand.features = [:x1, :x5]
    f,   = MLJBase.fit(stand, 1, X)
    Xnew = MLJBase.transform(stand, f, X)
    @test issubset(Set(keys(f[3])), Set(Tables.schema(X).names[[5,]]))
    Xt = MLJBase.transform(stand, f, X)
    @test Xnew[1] == X[1]
    @test Xnew[2] == X[2]
    @test Xnew[3] == X[3]
    @test Xnew[4] == X[4]
    @test MLJBase.std(Xnew[5]) ≈ 1.0

    # test on ignoring a feature, even if it's listed in the `features`
    stand.ignore = true
    f,   = MLJBase.fit(stand, 1, X)
    Xnew = MLJBase.transform(stand, f, X)
    @test issubset(Set(keys(f[3])), Set(Tables.schema(X).names[[2,]]))
    Xt = MLJBase.transform(stand, f, X)
    @test Xnew[1] == X[1]
    @test MLJBase.std(Xnew[2]) ≈ 1.0
    @test Xnew[3] == X[3]
    @test Xnew[4] == X[4]
    @test Xnew[5] == X[5]

    # test warnings about features not encountered in fit or no
    # features need transforming:
    stand = Standardizer(features=[:x1, :mickey_mouse])
    @test_logs(
        (:warn, r"Some specified"),
        (:warn, r"No features"),
        MLJBase.fit(stand, 1, X)
    )
    stand.ignore = true
    @test_logs (:warn, r"Some specified") MLJBase.fit(stand, 1, X)

    # features must be specified if ignore=true
    @test_throws ArgumentError Standardizer(ignore=true)

    # test count, ordered_factor options:
    stand = Standardizer(features=[:x3, :x4], count=true, ordered_factor=true)
    f,   = MLJBase.fit(stand, 1, X)
    Xnew = MLJBase.transform(stand, f, X)
    @test issubset(Set(keys(f[3])), Set(Tables.schema(X).names[3:4,]))
    Xt = MLJBase.transform(stand, f, X)
    @test_throws Exception MLJBase.inverse_transform(stand, f, Xt)

    @test Xnew[1] == X[1]
    @test Xnew[2] == X[2]
    @test elscitype(X[3]) <: OrderedFactor
    @test elscitype(Xnew[3]) <: Continuous
    @test MLJBase.std(Xnew[3]) ≈ 1.0
    @test elscitype(X[4]) == Count
    @test elscitype(Xnew[4]) <: Continuous
    @test MLJBase.std(Xnew[4]) ≈ 1.0
    @test Xnew[5] == X[5]

    stand = Standardizer(features= x-> x == (:x2))
    f,    = MLJBase.fit(stand, 1, X)
    Xnew  = MLJBase.transform(stand, f, X)

    @test Xnew[1] == X[1]
    @test MLJBase.std(Xnew[2]) ≈ 1.0
    @test Xnew[3] == X[3]
    @test Xnew[4] == X[4]
    @test Xnew[5] == X[5]

    # Test missingness in Standardizer
    X = (
        OverallQual  = [1, 3, missing, 2, missing, 1],
        GrLivArea    = [2., 1., missing, missing, missing],
        Neighborhood = categorical(['1', missing, '2', '3', '3'], ordered=true)
    )
    stand = Standardizer(ordered_factor=true, count=true)
    f,   = MLJBase.fit(stand, 0, X)
    Xt   = MLJBase.transform(stand, f, X)
    for col in values(Xt)
        meanv, stdv = MLJTransforms.get_mean_and_std(col)
        @test meanv ≈ 0 atol=1e-10
        @test stdv ≈ 1 atol=1e-10
    end
    # Test inverse transform when missingness is present
    stand = Standardizer()
    f,   = MLJBase.fit(stand, 0, X)
    Xt   = MLJBase.transform(stand, f, X)
    Xi   = MLJBase.inverse_transform(stand, f, Xt)
    @test isequal(Xi.GrLivArea, X.GrLivArea)

    
    # infos = MLJTransforms.info_dict(stand)

    # @test infos[:name] == "Standardizer"
    # @test infos[:input_scitype] ==
    #     Union{MLJBase.Table, AbstractVector{<:Continuous}}
    # @test infos[:output_scitype] ==
    #     Union{MLJBase.Table, AbstractVector{<:Continuous}}

    # univariate case
    stand = Standardizer()
    f, _, _   = MLJBase.fit(stand, 1, [0, 2, 4])
    @test round.(Int, MLJBase.transform(stand, f, [0,4,8])) == [-1.0,1.0,3.0]
    fp = MLJBase.fitted_params(stand, f)
    @test fp.mean ≈ 2.0
    @test fp.std ≈ 2.0
    # univariate case with missingness
    f, _, _   = MLJBase.fit(stand, 0, [0, 2, 4, missing])
    xt = MLJBase.transform(stand, f, [0,4,8, missing])
    @test isequal(xt, [-1.0,1.0,3.0, missing])
    xi = MLJBase.inverse_transform(stand, f, [-1.0,1.0,3.0, missing])
    @test isequal(xi, [0., 4., 8., missing])
end
@testset "Standardizer ignores all-missing (Vector{Missing}) column" begin
    X = (a = [0.0, 2.0, 4.0], empty_col = fill(missing, 3))
    for stand in (
        Standardizer(),
        Standardizer(features=[:a, :empty_col]),
        Standardizer(features=[:c], ignore=true),
        Standardizer(features=ftr -> true),
        Standardizer(ordered_factor=true, count=true),
    )
        f, _, r = MLJBase.fit(stand, 0, X)
        @test collect(r.features_fit) == [:a]
        Xt = MLJBase.transform(stand, f, X)
        @test Xt.a ≈ [-1.0, 0.0, 1.0]
        @test all(ismissing, Xt.empty_col)
    end
end

@testset "Standardizer OrderedFactor levels on new data" begin
    grade = categorical(["low", "mid", "high", "low", "mid"]; ordered=true)
    levels!(grade, ["low", "mid", "high"])
    X = (grade=grade, score=[1.0, 2.0, 3.0, 4.0, 5.0])
    stand = Standardizer(ordered_factor=true)
    f, _, r = MLJBase.fit(stand, 0, X)
    @test f.ordered_factor_levels == Dict(:grade => ["low", "mid", "high"])
    train = MLJBase.transform(stand, f, X).grade
    @test train ≈ [-0.9561828874675149, 0.23904572186687867, 1.4342743312012722,
                   -0.9561828874675149, 0.23904572186687867]

    # same levels, different pool order:
    Xnew = (
        grade=categorical(["high", "low", "mid"]; ordered=true),
        score=[1.0, 2.0, 3.0],
    )
    @test MLJBase.transform(stand, f, Xnew).grade ≈
        [1.4342743312012722, -0.9561828874675149, 0.23904572186687867]
    # the input is not mutated:
    @test rawlevels(Xnew.grade) == ["high", "low", "mid"]

    # pool containing only some of the fitted levels:
    Xsub = (
        grade=categorical(["mid", "high", "mid"]; ordered=true),
        score=[1.0, 2.0, 3.0],
    )
    @test rawlevels(Xsub.grade) == ["high", "mid"]
    @test MLJBase.transform(stand, f, Xsub).grade ≈
        [0.23904572186687867, 1.4342743312012722, 0.23904572186687867]

    # subset of the training rows after `droplevels!`:
    dropped = droplevels!(grade[[2, 3, 5]])
    @test rawlevels(dropped) == ["mid", "high"]
    @test MLJBase.transform(stand, f, (grade=dropped, score=[2.0, 3.0, 5.0])).grade ≈
        [0.23904572186687867, 1.4342743312012722, 0.23904572186687867]

    # missing values:
    Xmiss = (
        grade=categorical(["high", missing, "low"]; ordered=true),
        score=[1.0, 2.0, 3.0],
    )
    levels!(Xmiss.grade, ["mid", "high", "low"])
    Ymiss = MLJBase.transform(stand, f, Xmiss).grade
    @test isequal(Ymiss, [1.4342743312012722, missing, -0.9561828874675149])
    @test eltype(Ymiss) == Union{Missing, Float64}

    # empty column:
    Xempty = (
        grade=categorical(String[]; ordered=true),
        score=Float64[],
    )
    Yempty = MLJBase.transform(stand, f, Xempty).grade
    @test Yempty == Float64[]

    # unseen level:
    Xunseen = (
        grade=categorical(["low", "huge"]; ordered=true),
        score=[1.0, 2.0],
    )
    @test_throws ArgumentError MLJBase.transform(stand, f, Xunseen)

    # views of a categorical vector:
    parent = categorical(["low", "high", "mid", "low"]; ordered=true)
    levels!(parent, ["mid", "high", "low"])
    Xview = (grade=view(parent, 2:4), score=[1.0, 2.0, 3.0])
    @test MLJBase.transform(stand, f, Xview).grade ≈
        [1.4342743312012722, 0.23904572186687867, -0.9561828874675149]
    @test rawlevels(parent) == ["mid", "high", "low"]

    # DataFrame input and output:
    df = DataFrame(
        grade=categorical(["high", "low", "mid"]; ordered=true),
        score=[1.0, 2.0, 3.0],
    )
    Ydf = MLJBase.transform(stand, f, df)
    @test Ydf isa DataFrame
    @test Ydf.grade ≈ [1.4342743312012722, -0.9561828874675149, 0.23904572186687867]
    @test rawlevels(df.grade) == ["high", "low", "mid"]

    # integer-valued levels:
    ints = categorical([3, 5, 4, 3]; ordered=true)
    fi, = MLJBase.fit(stand, 0, (g=ints,))
    @test fi.ordered_factor_levels == Dict(:g => [3, 4, 5])
    ints_new = categorical([5, 3, 4]; ordered=true)
    levels!(ints_new, [5, 4, 3])
    @test MLJBase.transform(stand, fi, (g=ints_new,)).g ≈
        MLJBase.transform(stand, fi, (g=ints,)).g[[2, 1, 3]]

    # `ordered_factor=false` still leaves OrderedFactor columns unchanged:
    f0, = MLJBase.fit(Standardizer(), 0, X)
    @test isempty(f0.ordered_factor_levels)
    @test MLJBase.transform(Standardizer(), f0, Xnew).grade == Xnew.grade

    # Count columns are still standardized without level alignment:
    counts = (n=[1, 2, 3, 4, 5], grade=categorical(["high", "low", "mid"]; ordered=true))
    fc, = MLJBase.fit(Standardizer(count=true, ordered_factor=true), 0,
                      (n=[1, 2, 3, 4, 5], grade=grade))
    @test collect(keys(fc.ordered_factor_levels)) == [:grade]
    Yc = MLJBase.transform(Standardizer(count=true, ordered_factor=true), fc, counts)
    @test Yc.n ≈ (counts.n .- 3) ./ std(counts.n)
    @test Yc.grade ≈ [1.4342743312012722, -0.9561828874675149, 0.23904572186687867]

    # univariate Standardizer still works:
    fu, = MLJBase.fit(Standardizer(), 0, [0.0, 2.0, 4.0])
    @test MLJBase.transform(Standardizer(), fu, [0.0, 4.0, 8.0]) ≈ [-1.0, 1.0, 3.0]
    @test MLJBase.inverse_transform(Standardizer(), fu, [-1.0, 1.0, 3.0]) ≈ [0.0, 4.0, 8.0]
end
