@testset "Continuous encoder" begin

    @test !MLJTransforms.isconvertible(Missing)
    @test MLJTransforms.isconvertible(OrderedFactor)
    @test MLJTransforms.isconvertible(Multiclass{3})
    @test MLJTransforms.isconvertible(Continuous)
    @test MLJTransforms.isconvertible(Count)
    @test !MLJTransforms.isconvertible(String)

    X = (
        name  = categorical(["Ben", "John", "Mary", "John"], ordered=true),
        height = [1.85, 1.67, 1.5, 1.67],
        rubbish = ["a", "b", "c", "a"],
        favourite_number = categorical([7, 5, 10, 5]),
        age    = [23, 23, 14, 23],
        Name  = categorical(["Ben", missing, "Mary", "John"], ordered=true),
        Height = [1.85, missing, 1.5, 1.67],
        FavouriteNumber = categorical([7, missing, 10, 5]),
        Age    = [23, missing, 14, 23],
        edge = fill(missing, 4),
    )

    t  = ContinuousEncoder()
    f, _,rprt = @test_logs(
        (:info, MLJTransforms.INFO_DROPPED([:rubbish, :edge])),
        MLJBase.fit(t, 1, X),
    )
    # By default `transform` complains about missing values:
    Xt = @test_logs(
        (:info, r"^Trying"),
        (:info, r"^Trying"),
        MLJBase.transform(t, f, X),
    );
    @test scitype(Xt) <: MLJBase.Table(Union{MLJBase.Continuous,Missing})
    s = MLJBase.schema(Xt)
    @test s.names == (
        :name,
        :height,
        :favourite_number__5,
        :favourite_number__7,
        :favourite_number__10,
        :age,
        :Name,
        :Height,
        :FavouriteNumber__5,
        :FavouriteNumber__7,
        :FavouriteNumber__10,
        :Age,
    )
    @test rprt.new_features == collect(s.names)
    @test Set(rprt.features_to_keep) == Set(setdiff(schema(X).names, [:rubbish, :edge]))

    t  = ContinuousEncoder(
        drop_last=true,
        one_hot_ordered_factors=true,
        transform_silently=true,
    )
    f, _, r = @test_logs MLJBase.fit(t, 0, X)
    Xt = MLJBase.transform(t, f, X)
    @test scitype(Xt) <: MLJBase.Table(Union{MLJBase.Continuous,Missing})
    s = MLJBase.schema(Xt)
    @test s.names == (
        :name__Ben,
        :name__John,
        :height,
        :favourite_number__5,
        :favourite_number__7,
        :age,
        :Name__Ben,
        :Name__John,
        :Height,
        :FavouriteNumber__5,
        :FavouriteNumber__7,
        :Age,
    )

    @testset "OrderedFactor levels on new data" begin
        grade = categorical(["low", "mid", "high", "low", "mid"]; ordered=true)
        levels!(grade, ["low", "mid", "high"])
        X = (grade=grade, score=[1.0, 2.0, 3.0, 4.0, 5.0])
        t = ContinuousEncoder(transform_silently=true)
        f, _, r = MLJBase.fit(t, 0, X)
        @test f.ordered_factor_levels == Dict(:grade => ["low", "mid", "high"])
        @test MLJBase.transform(t, f, X).grade == [1.0, 2.0, 3.0, 1.0, 2.0]

        # same levels, different pool order:
        Xnew = (
            grade=categorical(["high", "low", "mid"]; ordered=true),
            score=[1.0, 2.0, 3.0],
        )
        @test MLJBase.transform(t, f, Xnew).grade == [3.0, 1.0, 2.0]
        # the input is not mutated:
        @test rawlevels(Xnew.grade) == ["high", "low", "mid"]

        # pool containing only some of the fitted levels:
        Xsub = (
            grade=categorical(["mid", "high", "mid"]; ordered=true),
            score=[1.0, 2.0, 3.0],
        )
        @test rawlevels(Xsub.grade) == ["high", "mid"]
        @test MLJBase.transform(t, f, Xsub).grade == [2.0, 3.0, 2.0]

        # subset of the training rows after `droplevels!`:
        dropped = droplevels!(grade[[2, 3, 5]])
        @test rawlevels(dropped) == ["mid", "high"]
        @test MLJBase.transform(t, f, (grade=dropped, score=[2.0, 3.0, 5.0])).grade ==
            [2.0, 3.0, 2.0]

        # missing values:
        Xmiss = (
            grade=categorical(["high", missing, "low"]; ordered=true),
            score=[1.0, 2.0, 3.0],
        )
        levels!(Xmiss.grade, ["mid", "high", "low"])
        Ymiss = MLJBase.transform(t, f, Xmiss).grade
        @test isequal(Ymiss, [3.0, missing, 1.0])
        @test eltype(Ymiss) == Union{Missing, Float64}

        # empty column:
        Xempty = (
            grade=categorical(String[]; ordered=true),
            score=Float64[],
        )
        Yempty = MLJBase.transform(t, f, Xempty).grade
        @test Yempty == Float64[]

        # unseen level:
        Xunseen = (
            grade=categorical(["low", "huge"]; ordered=true),
            score=[1.0, 2.0],
        )
        @test_throws ArgumentError MLJBase.transform(t, f, Xunseen)

        # views of a categorical vector:
        parent = categorical(["low", "high", "mid", "low"]; ordered=true)
        levels!(parent, ["mid", "high", "low"])
        Xview = (grade=view(parent, 2:4), score=[1.0, 2.0, 3.0])
        @test MLJBase.transform(t, f, Xview).grade == [3.0, 2.0, 1.0]
        @test rawlevels(parent) == ["mid", "high", "low"]
        @test parent == categorical(
            ["low", "high", "mid", "low"]; ordered=true, levels=["mid", "high", "low"],
        )

        # DataFrame input and output:
        df = DataFrame(
            grade=categorical(["high", "low", "mid"]; ordered=true),
            score=[1.0, 2.0, 3.0],
        )
        Ydf = MLJBase.transform(t, f, df)
        @test Ydf isa DataFrame
        @test Ydf.grade == [3.0, 1.0, 2.0]
        @test rawlevels(df.grade) == ["high", "low", "mid"]

        # integer-valued levels:
        ints = categorical([3, 5, 4, 3]; ordered=true)
        fi, = MLJBase.fit(t, 0, (g=ints,))
        @test MLJBase.transform(t, fi, (g=ints,)).g == [1.0, 3.0, 2.0, 1.0]
        ints_new = categorical([5, 3, 4]; ordered=true)
        levels!(ints_new, [5, 4, 3])
        @test MLJBase.transform(t, fi, (g=ints_new,)).g == [3.0, 1.0, 2.0]

        # `one_hot_ordered_factors=true` keeps going through `OneHotEncoder`:
        th = ContinuousEncoder(one_hot_ordered_factors=true, transform_silently=true)
        fh, = MLJBase.fit(th, 0, X)
        @test isempty(fh.ordered_factor_levels)
        Yh = MLJBase.transform(th, fh, Xnew)
        @test Yh.grade__low == [0.0, 1.0, 0.0]
        @test Yh.grade__mid == [0.0, 0.0, 1.0]
        @test Yh.grade__high == [1.0, 0.0, 0.0]
        @test_throws Exception MLJBase.transform(th, fh, Xsub)
    end

    @testset "New data with only missing categorical values" begin
        Xmiss = (
            city=categorical(Union{Missing,String}["Paris", "Rome", missing, missing]),
            grade=categorical(
                Union{Missing,String}["low", "high", missing, missing];
                levels=["low", "high"],
                ordered=true,
            ),
            age=[20.0, 30.0, 40.0, 50.0],
        )
        for drop_last in (false, true), one_hot_ordered_factors in (false, true)
            t = ContinuousEncoder(;
                drop_last=drop_last,
                one_hot_ordered_factors=one_hot_ordered_factors,
                transform_silently=true,
            )
            f, = MLJBase.fit(t, 0, Xmiss)
            full = Tables.columntable(MLJBase.transform(t, f, Xmiss))

            for rows in ([1, 3], [3], [3, 4]), convert_table in (identity, DataFrame)
                ft, = MLJBase.fit(t, 0, convert_table(Xmiss))
                data = convert_table(map(c -> c[rows], Xmiss))
                @testset "rows=$rows" begin
                    Yraw = MLJBase.transform(t, ft, data)
                    Y = Tables.columntable(Yraw)
                    @test keys(Y) == keys(full)
                    for nm in keys(full)
                        @test isequal(collect(Y[nm]), collect(full[nm][rows]))
                        @test eltype(Y[nm]) == eltype(full[nm])
                    end
                    if data isa DataFrame
                        @test Yraw isa DataFrame
                    else
                        @test Yraw isa NamedTuple
                    end
                end
            end
        end

        t = ContinuousEncoder(transform_silently=true)
        f, = MLJBase.fit(t, 0, Xmiss)

        # the input data is unchanged:
        @test isequal(
            [ismissing(v) ? missing : _get(v) for v in Xmiss.city],
            ["Paris", "Rome", missing, missing],
        )
        @test rawlevels(Xmiss.city) == ["Paris", "Rome"]
        @test rawlevels(Xmiss.grade) == ["low", "high"]

        # through a machine, as in the reported example:
        @testset "Machine with a single observation" begin
            mach = fit!(machine(ContinuousEncoder(transform_silently=true), DataFrame(Xmiss));
                        verbosity=0)
            Yone = MLJBase.transform(mach, DataFrame(Xmiss)[3:3, :])
            @test Yone isa DataFrame
            @test isequal(Yone.city__Paris, [missing])
            @test isequal(Yone.city__Rome, [missing])
            @test eltype(Yone.city__Paris) == Union{Missing,Float64}
            @test Yone.age == [40.0]
        end

        # an empty table still transforms:
        Yempty = MLJBase.transform(t, f, map(c -> c[Int[]], Xmiss))
        @test all(isempty, Yempty)

        # unseen levels are still rejected alongside missing values:
        unseen = (
            city=categorical(
                Union{Missing,String}[missing, "London"];
                levels=["London", "Paris", "Rome"],
            ),
            grade=Xmiss.grade[3:4],
            age=[40.0, 50.0],
        )
        @test_throws ErrorException MLJBase.transform(t, f, unseen)
    end

end
