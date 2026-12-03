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
end
