
@testset "Distinct one-hot names across features" begin
    X = (
        a = categorical(["b__x", "c", "c"]),
        a__b = categorical(["x", "y", "x"]),
        a__b__x_ = [2.0, 4.0, 6.0],
    )
    for encoder in (OneHotEncoder(), ContinuousEncoder())
        fitresult, _, report = MLJBase.fit(encoder, 0, X)
        expected = [:a__b__x, :a__c, :a__b__x__, :a__b__y, :a__b__x_]
        @test report.new_features == expected
        Xt = MLJBase.transform(encoder, fitresult, X)
        @test collect(keys(Xt)) == expected
        @test Xt.a__b__x == [1, 0, 0]
        @test Xt.a__b__x__ == [1, 0, 1]
        @test Xt.a__b__x_ == X.a__b__x_
    end
end

@testset "One-Hot" begin
    X = (name   = categorical(["Ben", "John", "Mary", "John"], ordered=true),
         height = [1.85, 1.67, 1.5, 1.67],
         favourite_number = categorical([7, 5, 10, 5]),
         age    = [23, 23, 14, 23])

    t  = OneHotEncoder()
    f, _, report = @test_logs((:info, r"Spawning 3"),
                    (:info, r"Spawning 3"), MLJBase.fit(t, 1, X))

    Xt = MLJBase.transform(t, f, X)

    @test Xt.name__John == float.([false, true, false, true])
    @test Xt.height == X.height
    @test Xt.favourite_number__10 == float.([false, false, true, false])
    @test Xt.age == X.age
    @test MLJBase.schema(Xt).names == (:name__Ben, :name__John, :name__Mary,
                               :height, :favourite_number__5,
                               :favourite_number__7, :favourite_number__10,
                               :age)

    @test report.new_features == collect(MLJBase.schema(Xt).names)

    # test that *entire* pool of categoricals is used in fit, including
    # unseen levels:
    f, = @test_logs((:info, r"Spawning 3"), (:info, r"Spawning 3"),
                          MLJBase.fit(t, 1, MLJBase.selectrows(X,1:2)))
    Xtsmall = MLJBase.transform(t, f, X)
    @test Xt == Xtsmall

    # test that transform can be applied to subset of the data:
    @test MLJBase.transform(t, f, MLJBase.selectcols(X, [:name, :age])) ==
        MLJBase.selectcols(MLJBase.transform(t, f, X),
                           [:name__Ben, :name__John, :name__Mary, :age])

    # test ignore
    t = OneHotEncoder(features=[:name,], ignore=true)
    f, = MLJBase.fit(t, 0, X)
    Xt = MLJBase.transform(t, f, X)
    @test MLJBase.schema(Xt).names == (:name, :height, :favourite_number__5,
                               :favourite_number__7, :favourite_number__10,
                               :age)

    # test exclusion of ordered factors:
    t  = OneHotEncoder(ordered_factor=false)
    f, = MLJBase.fit(t, 0, X)
    Xt = MLJBase.transform(t, f, X)
    @test keys(Xt) == (:name, :height, :favourite_number__5,
                       :favourite_number__7, :favourite_number__10, :age)

    @test :name in Tables.schema(Xt).names
    @test :favourite_number__5 in Tables.schema(Xt).names
    @test MLJBase.schema(Xt).scitypes == (OrderedFactor{3}, Continuous,
                                          Continuous, Continuous,
                                          Continuous, Count)

    # test that one may not add new columns:
    X = (name = categorical(["Ben", "John", "Mary", "John"], ordered=true),
         height     = [1.85, 1.67, 1.5, 1.67],
         favourite_number = categorical([7, 5, 10, 5]),
         age        = [23, 23, 14, 23],
         gender     = categorical(['M', 'M', 'F', 'M']))
    @test_throws Exception MLJBase.transform(t, f, X)

    # test to throw exception when category level mismatch is found
    X = (name   = categorical(["Ben", "John", "Mary", "John"], ordered=true),
         height = [1.85, 1.67, 1.5, 1.67],
         favourite_number = categorical([7, 5, 10, 5]),
         age    = [23, 23, 14, 23])
    Xmiss = (name   = categorical(["John", "Mary", "John"], ordered=true),
             height = X.height,
             favourite_number = X.favourite_number,
             age    = X.age)
    t  = OneHotEncoder()
    f, = MLJBase.fit(t, 0, X)
    @test_throws Exception MLJBase.transform(t, f, Xmiss)

#     infos = MLJTransforms.info_dict(t)

#     @test infos[:name] == "OneHotEncoder"
#     @test infos[:input_scitype] == MLJBase.Table
#     @test infos[:output_scitype] == MLJBase.Table

    # test the work on missing values
    X = (name   = categorical(["Ben", "John", "Mary", "John", missing], ordered=true),
         height = [1.85, 1.67, 1.5, 1.67, 1.56],
         favourite_number = categorical([7, 5, 10, missing, 5]),
         age    = [23, 23, 14, 23, 21])

    t  = OneHotEncoder()
    f, _, report = @test_logs((:info, r"Spawning 3"),
                         (:info, r"Spawning 3"), MLJBase.fit(t, 1, X))

    Xt = MLJBase.transform(t, f, X)

    @test length(Xt.name__John) == 5
    @test collect(skipmissing(Xt.name__John)) == float.([false, true, false, true])
    @test ismissing(Xt.name__John[5])
    @test Xt.height == X.height
    @test length(Xt.favourite_number__10) == 5
    @test collect(skipmissing(Xt.favourite_number__10)) == float.([false, false, true, false])
    @test ismissing(Xt.favourite_number__10[4])
    @test Xt.age == X.age
    @test MLJBase.schema(Xt).names == (:name__Ben, :name__John, :name__Mary,
                               :height, :favourite_number__5,
                               :favourite_number__7, :favourite_number__10,
                               :age)

    @test report.new_features == collect(MLJBase.schema(Xt).names)

    # test the work on missing values with drop_last = true

    X = (name   = categorical(["Ben", "John", "Mary", "John", missing], ordered=true),
         height = [1.85, 1.67, 1.5, 1.67, 1.56],
         favourite_number = categorical([7, 5, 10, missing, 5]),
         age    = [23, 23, 14, 23, 21])

    t  = OneHotEncoder(drop_last = true)
    f, _, report = @test_logs((:info, r"Spawning 2"),
                        (:info, r"Spawning 2"), MLJBase.fit(t, 1, X))

    Xt = MLJBase.transform(t, f, X)

    @test length(Xt.name__John) == 5
    @test collect(skipmissing(Xt.name__John)) == float.([false, true, false, true])
    @test ismissing(Xt.name__John[5])
    @test Xt.height == X.height
    @test ismissing(Xt.favourite_number__5[4])
    @test collect(skipmissing(Xt.favourite_number__5)) == float.([false, true, false, true])
    @test ismissing(Xt.favourite_number__5[4])
    @test Xt.age == X.age
    @test MLJBase.schema(Xt).names == (:name__Ben, :name__John,
                            :height, :favourite_number__5,
                            :favourite_number__7,
                            :age)

    @test_throws Exception Xt.favourite_number__10
    @test_throws Exception Xt.name__Mary
    @test report.new_features == collect(MLJBase.schema(Xt).names)

    # Test when the first value is missing
    X = (name=categorical([missing, "John", "Mary", "John"]),)
    t  = OneHotEncoder()
    f, _, _ = MLJBase.fit(t, 0, X)
    Xt = MLJBase.transform(t, f, X)
    @test Xt.name__John[1] === Xt.name__Mary[1] === missing
    @test Xt.name__John[2:end] == Union{Missing, Float64}[1.0, 0.0, 1.0]
    @test Xt.name__Mary[2:end] == Union{Missing, Float64}[0.0, 1.0, 0.0]

end

@testset "One-Hot: same levels in a different order" begin
    # `transform` should match levels by value, not by their position in the pool
    X = (name = categorical(["Ben", "John", "Mary", "John"]),
         grade = categorical(["low", "high", "medium", "low"], ordered=true),
         age = [23, 23, 14, 23])
    Xnew = (name = categorical(["Ben", "John", "Mary", "John"],
                               levels=["Mary", "Ben", "John"]),
            grade = categorical(["low", "high", "medium", "low"],
                                levels=["low", "medium", "high"], ordered=true),
            age = X.age)
    @test levels(Xnew.name) != levels(X.name)
    @test levels(Xnew.grade) != levels(X.grade)

    for drop_last in (false, true)
        t = OneHotEncoder(; drop_last)
        f, = MLJBase.fit(t, 0, X)
        Xt = MLJBase.transform(t, f, X)
        Xtnew = MLJBase.transform(t, f, Xnew)
        @test Xtnew == Xt
        @test Xtnew.name__Ben == [1.0, 0.0, 0.0, 0.0]
        @test Xtnew.name__John == [0.0, 1.0, 0.0, 1.0]
        @test Xtnew.grade__high == [0.0, 1.0, 0.0, 0.0]
        @test Xtnew.grade__low == [1.0, 0.0, 0.0, 1.0]
    end

    # levels added with `levels!` in a non-sorted order (data missing a level):
    t = OneHotEncoder()
    f, = MLJBase.fit(t, 0, X)
    Xprod = (name = categorical(["John", "John"]), grade = X.grade[1:2], age = [30, 40])
    @test_throws Exception MLJBase.transform(t, f, Xprod)
    levels!(Xprod.name, ["Mary", "John", "Ben"])
    Xtprod = MLJBase.transform(t, f, Xprod)
    @test Xtprod.name__Ben == [0.0, 0.0]
    @test Xtprod.name__John == [1.0, 1.0]
    @test Xtprod.name__Mary == [0.0, 0.0]

    # with missing values:
    Xm = (name = categorical(["Ben", missing, "Mary"]),)
    Xmnew = (name = categorical(["Ben", missing, "Mary"], levels=["Mary", "Ben"]),)
    f, = MLJBase.fit(t, 0, Xm)
    Xtm = MLJBase.transform(t, f, Xmnew)
    @test isequal(Xtm.name__Ben, [1.0, missing, 0.0])
    @test isequal(Xtm.name__Mary, [0.0, missing, 1.0])

    # `ContinuousEncoder` goes through `OneHotEncoder`:
    t = ContinuousEncoder(one_hot_ordered_factors=true)
    f, = MLJBase.fit(t, 0, X)
    @test MLJBase.transform(t, f, Xnew) == MLJBase.transform(t, f, X)
    @test MLJBase.transform(t, f, Xnew).name__Mary == [0.0, 0.0, 1.0, 0.0]
end

@testset "OneHotEncoder ignores all-missing (Vector{Missing}) column" begin
    X = (
        a = [1.0, 2.0, 3.0],
        c = categorical(["x", "y", "x"]),
        empty_col = fill(missing, 3),
    )
    t = OneHotEncoder()
    f, _, r = MLJBase.fit(t, 0, X)
    @test r.features_to_be_encoded == [:c]
    @test r.new_features == [:a, :c__x, :c__y, :empty_col]
    Xt = MLJBase.transform(t, f, X)
    @test Tables.columnnames(Xt) == (:a, :c__x, :c__y, :empty_col)
    @test all(ismissing, Xt.empty_col)
    @test Xt.c__x == [1.0, 0.0, 1.0]
    @test Xt.c__y == [0.0, 1.0, 0.0]
end

@testset "OneHotEncoder fitted levels are independent of training data" begin
    cases = (
        (OneHotEncoder(), ["red", "blue", "red"], false, ["blue", "red"], "green"),
        (OneHotEncoder(drop_last=true), ["red", "blue", "red"], false, ["blue", "red"], "green"),
        (OneHotEncoder(), ["red", "blue", "red"], true, ["red", "blue"], "green"),
        (OneHotEncoder(ordered_factor=false, drop_last=true),
         ["red", "blue", "red"], false, ["red", "blue"], "green"),
        (OneHotEncoder(), Union{Missing,String}["red", missing, "blue"],
         false, ["blue", "red"], "green"),
        (OneHotEncoder(), [2, 1, 2], false, [1, 2], 3),
        (OneHotEncoder(ordered_factor=false), ['b', 'a', 'b'], false, ['a', 'b'], 'c'),
    )
    for (t, values, ordered, initial, newlevel) in cases
        col = categorical(values; levels=initial, ordered)
        X = (color=col,)
        f, = MLJBase.fit(t, 0, X)
        fitted = f.fitted_levels_given_feature[:color]
        separate = (color=categorical(values; levels=initial, ordered),)
        expected = Tables.columntable(MLJBase.transform(t, f, separate))

        @test isequal(unwrap.(fitted), initial)
        @test CategoricalArrays.isordered(fitted) == CategoricalArrays.isordered(levels(col))
        @test typeof(fitted) == typeof(levels(col))

        # Adding an already known category does not change the encoding:
        push!(col, initial[1])
        @test isequal(Tables.columntable(MLJBase.transform(t, f, separate)), expected)

        push!(col, newlevel)
        @test newlevel in unwrap.(levels(col))
        @test isequal(unwrap.(fitted), initial)
        @test CategoricalArrays.isordered(fitted) == CategoricalArrays.isordered(levels(separate.color))

        unseen = (color=categorical(vcat(collect(values), [newlevel]);
                                    levels=vcat(initial, [newlevel]), ordered),)
        @test_throws ErrorException MLJBase.transform(t, f, X)
        @test_throws ErrorException MLJBase.transform(t, f, unseen)
        @test isequal(Tables.columntable(MLJBase.transform(t, f, separate)), expected)
    end

    # Mutating the stored fitted levels must not change the training data either:
    X = (color=categorical(["red", "blue", "red"]),)
    t = OneHotEncoder()
    f, = MLJBase.fit(t, 0, X)
    push!(f.fitted_levels_given_feature[:color], "green")
    @test unwrap.(levels(X.color)) == ["blue", "red"]
    @test unwrap.(X.color) == ["red", "blue", "red"]

    # DataFrame rows and ContinuousEncoder:
    for t in (OneHotEncoder(), OneHotEncoder(drop_last=true),
              ContinuousEncoder(), ContinuousEncoder(one_hot_ordered_factors=true))
        X = DataFrame(color=categorical(["red", "blue", "red"]),
                      grade=categorical(["low", "high", "low"], ordered=true))
        mach = fit!(machine(t, X); verbosity=0)
        separate = DataFrame(color=categorical(["red", "blue"]),
                             grade=categorical(["low", "high"], ordered=true))
        before = Tables.columntable(MLJBase.transform(mach, separate))
        push!(X, (color="green", grade="high"))
        @test_throws ErrorException MLJBase.transform(mach, X)
        @test Tables.columntable(MLJBase.transform(mach, separate)) == before
        if t isa OneHotEncoder
            @test unwrap.(fitted_params(mach).fitted_levels_given_feature[:color]) == ["blue", "red"]
        end
    end
end
