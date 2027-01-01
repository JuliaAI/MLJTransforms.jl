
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

struct CallableTestSelector
    prefix::String
end
(s::CallableTestSelector)(name) = startswith(String(name), s.prefix)

@testset "Standardizer accepts callable struct feature selectors" begin
    MMI = MLJBase.MLJModelInterface
    X = (num_a=[1.0, 2.0, 3.0], num_b=[2.0, 4.0, 6.0], other=[4.0, 5.0, 6.0])
    selector = CallableTestSelector("num_")
    closure = name -> startswith(String(name), "num_")

    for ignore in (false, true)
        model = Standardizer(features=selector, ignore=ignore)
        reference = Standardizer(features=closure, ignore=ignore)
        @test model.features === selector
        @test isempty(MMI.clean!(model))
        f, = MLJBase.fit(model, 0, X)
        fr, = MLJBase.fit(reference, 0, X)
        Y = MLJBase.transform(model, f, X)
        Yr = MLJBase.transform(reference, fr, X)
        for name in keys(X)
            selected = xor(startswith(String(name), "num_"), ignore)
            @test Y[name] ≈ Yr[name]
            if selected
                @test Y[name] ≈ [-1.0, 0.0, 1.0]
            else
                @test Y[name] == X[name]
            end
        end
        back = MLJBase.inverse_transform(model, f, Y)
        for name in keys(X)
            @test back[name] ≈ X[name]
        end
    end

    positional = Standardizer(selector, false, false, false)
    @test positional.features === selector

    # Defaults, vectors and views retain their previous behavior.
    default = Standardizer()
    @test default.features isa Vector{Symbol}
    @test isempty(default.features)
    fd, = MLJBase.fit(default, 0, X)
    @test Set(keys(fd.fitresult_given_feature)) == Set(keys(X))
    symbols = [:num_a, :other]
    for features in ([:num_a], @view symbols[1:1])
        model = Standardizer(features=features)
        f, = MLJBase.fit(model, 0, X)
        @test collect(keys(f.fitresult_given_feature)) == [:num_a]
        Y = MLJBase.transform(model, f, X)
        @test Y.num_a ≈ [-1.0, 0.0, 1.0]
        @test Y.num_b == X.num_b
    end

    msg = "Features to be ignored must be specified in features field."
    @test_throws ArgumentError Standardizer(ignore=true)
    @test_throws ArgumentError Standardizer(features=Symbol[], ignore=true)
    mutated = Standardizer(features=selector, ignore=true)
    mutated.features = Symbol[]
    @test MMI.clean!(mutated) == msg
end
