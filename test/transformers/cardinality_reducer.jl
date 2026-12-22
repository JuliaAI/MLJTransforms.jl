using MLJTransforms: cardinality_reducer_fit, cardinality_reducer_transform


@testset "Cardinality Reducer Error Handling" begin
    # Test COLLISION_NEW_VAL error - when label_for_infrequent value already exists in data
    @test_throws MLJTransforms.COLLISION_NEW_VAL('X') begin
        X = generate_high_cardinality_table(1000; obj = false, special_cat = 'X')
        cache = cardinality_reducer_fit(
            X;
            label_for_infrequent = Dict(AbstractString => "Other", Char => 'X'),
        )
    end

    # Test VALID_TYPES_NEW_VAL error - when label_for_infrequent key is not a supported type
    @test_throws MLJTransforms.VALID_TYPES_NEW_VAL(Bool) begin
        X = generate_high_cardinality_table(1000; obj = false, special_cat = 'O')
        cache = cardinality_reducer_fit(
            X;
            label_for_infrequent = Dict(AbstractString => "Other", Bool => 'X'),
        )
    end

    # Test UNSPECIFIED_COL_TYPE error - when column type isn't in label_for_infrequent
    @test_throws MLJTransforms.UNSPECIFIED_COL_TYPE(Char, Dict(AbstractString => "X")) begin
        X = generate_high_cardinality_table(1000)
        cache = cardinality_reducer_fit(
            X;
            min_frequency = 30,
            label_for_infrequent = Dict(AbstractString => "X"),
            # Missing Char type in label_for_infrequent, which should be present in X
        )
    end

end


@testset "Collision with a level not observed in the training rows" begin
    # "Other" is a level of the feature but is absent from the rows used for fitting:
    city = categorical(["Pune", "Pune", "Pune", "Surat", "Surat", "Surat", "Rajkot", "Other"])
    X = (city = city,)
    @test_throws MLJTransforms.COLLISION_NEW_VAL("Other") cardinality_reducer_fit(
        (city = city[1:7],);
        min_frequency = 2,
    )
    mach = machine(CardinalityReducer(min_frequency = 2), X)
    @test_logs (:error, r"Problem fitting") match_mode=:any begin
        @test_throws ArgumentError fit!(mach, rows = 1:7, verbosity = 0)
    end

    # Same for `Char` and `Number` features with user-specified labels:
    letters = categorical(['A', 'A', 'B', 'C', 'X'])
    @test_throws MLJTransforms.COLLISION_NEW_VAL('X') cardinality_reducer_fit(
        (letters = letters[1:4],);
        min_frequency = 2,
        label_for_infrequent = Dict(AbstractString => "Other", Char => 'X'),
    )
    numbers = categorical([1, 1, 2, 3, -90])
    @test_throws MLJTransforms.COLLISION_NEW_VAL(-90) cardinality_reducer_fit(
        (numbers = numbers[1:4],);
        min_frequency = 2,
        label_for_infrequent = Dict(AbstractString => "Other", Char => 'O', Number => -90),
    )

    # Without a collision, unobserved levels are still left as they are:
    city2 = categorical(["Pune", "Pune", "Pune", "Surat", "Surat", "Surat", "Rajkot", "Vapi"])
    cache = cardinality_reducer_fit((city = city2[1:7],); min_frequency = 2)
    @test cache.new_cat_given_col_val[:city] == Dict("Rajkot" => "Other")
    X_tr = cardinality_reducer_transform((city = city2,), cache)
    @test unwrap.(X_tr.city) ==
          ["Pune", "Pune", "Pune", "Surat", "Surat", "Surat", "Other", "Vapi"]
end


@testset "Default for Numbers Set Correctly" begin
    X = generate_high_cardinality_table(1000)
    cache = cardinality_reducer_fit(X; min_frequency = 0.2)
    new_cat_given_col_val = cache.new_cat_given_col_val

    @test minimum(values(new_cat_given_col_val[:HighCardFeature1])) ==
          minimum(rawlevels(X.HighCardFeature1)) - 1
end


@testset "Equivalence of float and integer min_frequency" begin
    X = generate_high_cardinality_table(1000)
    for min_frequency in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        cache1 = cardinality_reducer_fit(X; min_frequency = min_frequency)
        new_cat_given_col_val1 = cache1[:new_cat_given_col_val]

        cache2 = cardinality_reducer_fit(X; min_frequency = Int.(min_frequency * 1000))
        new_cat_given_col_val2 = cache2[:new_cat_given_col_val]

        @test new_cat_given_col_val1 == new_cat_given_col_val2
    end
end

@testset "End-to-end test" begin
    X = generate_high_cardinality_table(1000)

    for min_frequency in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        cache = cardinality_reducer_fit(X; min_frequency = min_frequency)
        X_tr = cardinality_reducer_transform(X, cache)

        for col in [:LowCardFeature, :HighCardFeature1, :HighCardFeature2]
            new_prop_map = proportionmap(X_tr[!, col])
            for val in values(new_prop_map)
                # all new cateogories except at most the new one should satisfy min_frequency
                @test sum(values(new_prop_map) .>= min_frequency) >=
                      length(values(new_prop_map)) - 1
            end
        end

    end

end



@testset "Cardinality Reducer Fit" begin
    X = generate_high_cardinality_table(1000)
    LowCardFeature_col, HighCardFeature1_col, HighCardFeature2_col =
        X[!, :1], X[:, :2], X[:, :3]
    result = cardinality_reducer_fit(
        X;
        min_frequency = 0.3,
        label_for_infrequent = Dict(
            AbstractString => "OtherOne",
            Char => 'X',
            Number => -99,
        ),
    )[:new_cat_given_col_val]

    enc_char = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : 'X')
    enc_num = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : -99)
    enc_str = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : "OtherOne")

    true_output = Dict{Symbol, Dict{Any, Any}}(
        :LowCardFeature => Dict(
            [
            (level, enc_char(LowCardFeature_col, level)) for
            level in rawlevels(LowCardFeature_col) if
            proportionmap(LowCardFeature_col)[level] < 0.3
        ],
        ),
        :HighCardFeature1 => Dict(
            [
            (level, enc_num(HighCardFeature1_col, level)) for
            level in rawlevels(HighCardFeature1_col) if
            proportionmap(HighCardFeature1_col)[level] < 0.3
        ],
        ),
        :HighCardFeature2 => Dict(
            [
            (level, enc_str(HighCardFeature2_col, level)) for
            level in rawlevels(HighCardFeature2_col) if
            proportionmap(HighCardFeature2_col)[level] < 0.3
        ],
        ),
    )
    @test result == true_output
end

# Redundant because it must work if generic transform work which has been tested before
@testset "Cardinality Reducer Transform" begin
    X = Tables.columntable(generate_high_cardinality_table(10))
    LowCardFeature_col, HighCardFeature1_col, HighCardFeature2_col =
        X[:LowCardFeature], X[:HighCardFeature1], X[:HighCardFeature2]
    cache = cardinality_reducer_fit(
        X;
        min_frequency = 0.3,
        label_for_infrequent = Dict(
            AbstractString => "OtherOne",
            Char => 'X',
            Number => -99,
        ),
    )

    enc_char = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : 'X')
    enc_num = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : -99)
    enc_str = (col, level) -> (proportionmap(col)[level] >= 0.3 ? level : "OtherOne")

    X_tr = cardinality_reducer_transform(X, cache)

    target = (
        LowCardFeature = [
            enc_char(X[:LowCardFeature], X[:LowCardFeature][i]) for i in 1:10
        ],
        HighCardFeature1 = [
            enc_num(X[:HighCardFeature1], X[:HighCardFeature1][i]) for i in 1:10
        ],
        HighCardFeature2 = [
            enc_str(X[:HighCardFeature2], X[:HighCardFeature2][i]) for i in 1:10
        ],
    )
    @test target == X_tr
end

@testset "Schema doesn't change after transform" begin
    X = Tables.columntable(generate_high_cardinality_table(10))
    LowCardFeature_col, HighCardFeature1_col, HighCardFeature2_col =
        X[:LowCardFeature], X[:HighCardFeature1], X[:HighCardFeature2]
    cache = cardinality_reducer_fit(
        X;
        min_frequency = 0.1,
        label_for_infrequent = Dict(
            AbstractString => "OtherOne",
            Char => 'X',
            Number => -99,
        ),
    )
    X_tr = cardinality_reducer_transform(X, cache)
    @test elscitype(X_tr[:LowCardFeature]) <: Multiclass
    @test elscitype(X_tr[:HighCardFeature1]) <: Multiclass
    @test elscitype(X_tr[:HighCardFeature2]) <: Multiclass
end

@testset "Adding new levels" begin
    X = Tables.columntable(generate_high_cardinality_table(10))
    levels!(Tables.getcolumn(X, :LowCardFeature), ['A', 'B', 'C', 'D', 'E', 'Z'])

    cache = cardinality_reducer_fit(
        X;
        label_for_infrequent = Dict(
            AbstractString => "OtherOne",
            Char => 'X',
            Number => -90,
        ),
    )
    X_tr = cardinality_reducer_transform(X, cache)

    @test 'Z' in Set(rawlevels(X_tr[:LowCardFeature]))
end

@testset "MLJ Interface Cardinality Reducer" begin
    X = generate_high_cardinality_table(1000)
    # functional api
    generic_cache = cardinality_reducer_fit(
        X;
        min_frequency = 0.1,
        ignore = true,
        ordered_factor = false,
    )
    X_transf = cardinality_reducer_transform(X, generic_cache)
    # mlj api
    encoder = CardinalityReducer(min_frequency = 0.1, ignore = true, ordered_factor = false)
    mach = machine(encoder, X)
    fit!(mach)
    Xnew_transf = MLJBase.transform(mach, X)

    # same output
    @test X_transf == Xnew_transf

    # fitted parameters is correct
    new_cat_given_col_val = fitted_params(mach).new_cat_given_col_val
    @test new_cat_given_col_val == generic_cache.new_cat_given_col_val

    # Test report
    @test report(mach) == (encoded_features = generic_cache.encoded_features,)
end


@testset "Test Cardinality Reducer Output Types" begin
    # Define categorical features
    A = [["a" for i in 1:100]..., "b", "b", "b", "c", "d"]
    B = [[0 for i in 1:100]..., 1, 2, 3, 4, 4]

    # Combine into a named tuple
    X = (A = A, B = B)

    # Coerce A, C, D to multiclass and B to continuous and E to ordinal
    X = coerce(X,
        :A => Multiclass,
        :B => Multiclass,
    )

    rawlevels(X.A)

    encoder = CardinalityReducer(ordered_factor = false, min_frequency = 3)
    mach = fit!(machine(encoder, X))
    Xnew = MLJBase.transform(mach, X)
    @test schema(X).types == schema(Xnew).types
    @test all(s -> (s <: Multiclass), schema(Xnew).scitypes)
end

@testset "Cardinality Reducer with Missing Values" begin
    X = (
        color = categorical([
            "red",
            "red",
            "red",
            "blue",
            missing,
            missing,
            missing,
            missing,
        ]),
    )
    mach = fit!(machine(CardinalityReducer(min_frequency = 0.4), X); verbosity = 0)
    @test fitted_params(mach).new_cat_given_col_val[:color] == Dict("blue" => "Other")

    X_tr = MLJBase.transform(mach, X)
    @test isequal(
        unwrap.(X_tr.color),
        ["red", "red", "red", "Other", missing, missing, missing, missing],
    )

    # All-missing column
    all_missing = categorical(["red", "blue", missing])
    all_missing .= missing
    X_all_missing = (color = all_missing,)
    mach_all_missing =
        fit!(machine(CardinalityReducer(min_frequency = 0.4), X_all_missing); verbosity = 0)
    @test isempty(fitted_params(mach_all_missing).new_cat_given_col_val[:color])
    @test all(ismissing, MLJBase.transform(mach_all_missing, X_all_missing).color)
end

@testset "Numeric label for infrequent levels that the column type cannot hold" begin
    # `minimum(levels) - 1 == -1` cannot be stored as `Bool`, nor as an unsigned integer
    # when the lowest level is `0`, so the raw type of the column is widened:
    X = (
        code = categorical(UInt8[0, 1, 1, 1, 2, 2, 2]),
        flag = categorical([true, true, true, true, false, true, true]),
        shifted = categorical(UInt8[5, 6, 6, 6, 7, 7, 7]),
        frequent = categorical(UInt8[0, 0, 0, 1, 1, 1, 1]),
    )
    mach = fit!(machine(CardinalityReducer(min_frequency = 3), X); verbosity = 0)
    new_cat_given_col_val = fitted_params(mach).new_cat_given_col_val
    @test new_cat_given_col_val[:code] == Dict{UInt8, Int}(0x00 => -1)
    @test new_cat_given_col_val[:flag] == Dict{Bool, Int}(false => -1)
    # the column type is kept when it can hold the new level:
    @test new_cat_given_col_val[:shifted] == Dict{UInt8, UInt8}(0x05 => 0x04)
    # nothing to replace, so nothing to widen:
    @test new_cat_given_col_val[:frequent] == Dict{UInt8, UInt8}()

    Xnew = MLJBase.transform(mach, X)
    @test unwrap.(Xnew.code) == [-1, 1, 1, 1, 2, 2, 2]
    @test eltype(rawlevels(Xnew.code)) == Int
    @test unwrap.(Xnew.flag) == [1, 1, 1, 1, -1, 1, 1]
    @test eltype(rawlevels(Xnew.flag)) == Int
    @test unwrap.(Xnew.shifted) == UInt8[4, 6, 6, 6, 7, 7, 7]
    @test eltype(rawlevels(Xnew.shifted)) == UInt8
    @test isequal(Xnew.frequent, X.frequent)
    @test all(s -> s <: Multiclass, schema(Xnew).scitypes)
end


# Look into MLJModelInterfaceTest
# Add tests to ensure categorical feature properties are as expected

@testset "CardinalityReducer accepts concrete custom label types" begin
    for (a, b, key, label) in (("a", "b", AbstractString, "rare"), ('a', 'b', Char, 'R'))
        X = (
            selected = categorical([a, b, missing, a]),
            other = categorical([a, a, b, b]),
        )
        encoder = CardinalityReducer(
            features = [:selected],
            ignore = false,
            min_frequency = 2,
            label_for_infrequent = Dict(key => label),
        )
        mach = fit!(machine(encoder, X); verbosity = 0)
        result = MLJBase.transform(mach, X)
        @test isequal(unwrap.(result.selected), [a, label, missing, a])
        @test isequal(result.other, X.other)
    end
end
