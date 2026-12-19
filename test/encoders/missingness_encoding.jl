using MLJTransforms: missingness_encoder_fit, missingness_encoder_transform

@testset "Missingness Encoder Error Handling" begin
    # Test COLLISION_NEW_VAL_ME error - when label_for_missing value already exists in levels
    @test_throws MLJTransforms.COLLISION_NEW_VAL_ME("missing") begin
        X = generate_X_with_missingness(; john_name = "missing")
        cache = missingness_encoder_fit(
            X;
            label_for_missing = Dict(AbstractString => "missing", Char => 'm'),
        )
    end

    # Test VALID_TYPES_NEW_VAL_ME error - when label_for_missing key is not a supported type
    @test_throws MLJTransforms.VALID_TYPES_NEW_VAL_ME(Bool) begin
        X = generate_X_with_missingness()
        cache = missingness_encoder_fit(
            X;
            label_for_missing = Dict(AbstractString => "Other", Bool => 'X'),
        )
    end

    # Test UNSPECIFIED_COL_TYPE_ME error - when column type isn't in label_for_missing
    @test_throws MLJTransforms.UNSPECIFIED_COL_TYPE_ME(Char, Dict(AbstractString => "X")) begin
        X = generate_X_with_missingness()
        cache = missingness_encoder_fit(
            X;
            label_for_missing = Dict(AbstractString => "X"),
        )
    end
end


@testset "Default for Numbers Set Correctly" begin
    X = generate_X_with_missingness()
    cache = missingness_encoder_fit(X)
    label_for_missing_given_feature = cache.label_for_missing_given_feature
    @test label_for_missing_given_feature[:C][missing] == minimum(rawlevels(X.C)) - 1
end


@testset "End-to-end test" begin
    X = generate_X_with_missingness()

    cache = missingness_encoder_fit(
        X;
        label_for_missing = Dict(
            AbstractString => "missing-item",
            Char => 'i',
            Number => -99,
        ),
    )
    X_tr = missingness_encoder_transform(X, cache)

    for col in [:A, :B, :C, :D, :E]
        @test issubset(rawlevels(X[col]), rawlevels(X_tr[col]))
    end

    @test Set(push!(rawlevels(X[:A]), "missing-item")) == Set(rawlevels(X_tr[:A]))
    @test Set(push!(rawlevels(X[:C]), -99)) == Set(rawlevels(X_tr[:C]))
    @test Set(push!(rawlevels(X[:E]), 'i')) == Set(rawlevels(X_tr[:E]))
    @test rawlevels(X[:B]) == rawlevels(X_tr[:B])
    @test rawlevels(X[:D]) == rawlevels(X_tr[:D])
end


@testset "Missingness Encoder Fit" begin
    X = generate_X_with_missingness()

    result = missingness_encoder_fit(
        X;
        label_for_missing = Dict(
            AbstractString => "MissingOne",
            Char => 'X',
            Number => -90,
        ),
    )[:label_for_missing_given_feature]

    true_output = Dict{Symbol, Dict{Any, Any}}(
        :A => Dict([(missing, "MissingOne")]),
        :C => Dict([(missing, -90)]),
        :E => Dict([(missing, 'X')]),
    )
    @test result == true_output
end

# Redundant because it must work if generic transform work which has been tested before
@testset "Missingness Encoder Transform" begin
    X = generate_X_with_missingness()
    cache = missingness_encoder_fit(
        X;
        label_for_missing = Dict(
            AbstractString => "MissingOne",
            Char => 'X',
            Number => -90,
        ),
    )

    enc_char = (col, level) -> ismissing(level) ? 'X' : level
    enc_num = (col, level) -> ismissing(level) ? -90 : level
    enc_str = (col, level) -> ismissing(level) ? "MissingOne" : level
    enc_idn = (col, level) -> level

    X_tr = missingness_encoder_transform(X, cache)

    target = (
        A = [
            enc_str(X[:A], X[:A][i]) for i in 1:7
        ],
        B = [
            enc_idn(X[:B], X[:B][i]) for i in 1:7
        ],
        C = [
            enc_num(X[:C], X[:C][i]) for i in 1:7
        ],
        D = [
            enc_idn(X[:D], X[:D][i]) for i in 1:7
        ],
        E = [
            enc_char(X[:E], X[:E][i]) for i in 1:7
        ],
    )

    @test isequal(target, X_tr)
end

@testset "Schema doesn't change after transform" begin
    X = generate_X_with_missingness()

    cache = missingness_encoder_fit(
        X;
        label_for_missing = Dict(
            AbstractString => "MissingOne",
            Char => 'X',
            Number => -90,
        ),
    )

    X_tr = missingness_encoder_transform(X, cache)

    @test elscitype(X_tr[:A]) <: Multiclass
    @test elscitype(X_tr[:B]) <: Union{Missing, Continuous}
    @test elscitype(X_tr[:C]) <: Multiclass
    @test elscitype(X_tr[:D]) <: Count
    @test elscitype(X_tr[:E]) <: Multiclass
end

@testset "Adding new levels" begin
    X = generate_X_with_missingness()
    levels!(Tables.getcolumn(X, :A), ["Ben", "John", "Mary", "Max"])

    cache = missingness_encoder_fit(
        X;
        label_for_missing = Dict(
            AbstractString => "MissingOne",
            Char => 'X',
            Number => -90,
        ),
    )
    X_tr = missingness_encoder_transform(X, cache)

    @test issubset(rawlevels(X[:A]), rawlevels(X_tr[:A])) # Will have "MissingOne" added
end

@testset "MLJ Interface Missingness Encoder" begin
    X = generate_X_with_missingness()
    # functional api
    generic_cache = missingness_encoder_fit(X; ignore = true, ordered_factor = false)
    X_transf = missingness_encoder_transform(X, generic_cache)
    # mlj api
    encoder = MissingnessEncoder(ignore = true, ordered_factor = false)
    mach = machine(encoder, X)
    fit!(mach)
    Xnew_transf =  MLJBase.transform(mach, X)

    # same output
    @test isequal(X_transf, Xnew_transf)

    # fitted parameters is correct
    label_for_missing_given_feature = fitted_params(mach).label_for_missing_given_feature
    @test label_for_missing_given_feature == generic_cache.label_for_missing_given_feature

    # Test report
    @test report(mach) == (encoded_features = generic_cache.encoded_features,)
end

@testset "Numeric label for missing that the column type cannot hold" begin
    # `minimum(levels) - 1 == -1` cannot be stored as `Bool`, nor as an unsigned integer
    # when the lowest level is `0`, so the raw type of the column is widened:
    X = (
        smoker = categorical([true, false, missing, true, true, false]),
        code = categorical(Union{Missing, UInt8}[0, 2, 1, missing, 2, 0]),
        small = categorical(Union{Missing, Int8}[-128, 3, missing, 3]),
        shifted = categorical(Union{Missing, UInt8}[5, 7, missing, 6]),
    )
    mach = fit!(machine(MissingnessEncoder(), X); verbosity = 0)
    label_given_feature = fitted_params(mach).label_for_missing_given_feature
    @test label_given_feature[:smoker] == Dict{Missing, Int}(missing => -1)
    @test label_given_feature[:code] == Dict{Missing, Int}(missing => -1)
    @test label_given_feature[:small] == Dict{Missing, Int}(missing => -129)
    # the column type is kept when it can hold the new level:
    @test label_given_feature[:shifted] == Dict{Missing, UInt8}(missing => 0x04)

    Xnew = MLJBase.transform(mach, X)
    @test unwrap.(Xnew.smoker) == [1, 0, -1, 1, 1, 0]
    @test eltype(rawlevels(Xnew.smoker)) == Int
    @test unwrap.(Xnew.code) == [0, 2, 1, -1, 2, 0]
    @test eltype(rawlevels(Xnew.code)) == Int
    @test unwrap.(Xnew.small) == [-128, 3, -129, 3]
    @test unwrap.(Xnew.shifted) == UInt8[5, 7, 4, 6]
    @test eltype(rawlevels(Xnew.shifted)) == UInt8
    @test all(s -> s <: Multiclass, schema(Xnew).scitypes)

    # a user supplied numeric label is handled the same way:
    encoder = MissingnessEncoder(label_for_missing = Dict{Type, Any}(Number => 9))
    mach = fit!(machine(encoder, (smoker = X.smoker,)); verbosity = 0)
    @test unwrap.(MLJBase.transform(mach, (smoker = X.smoker,)).smoker) ==
          [1, 0, 9, 1, 1, 0]

    # a numeric label that collides with an existing `Bool` level is still rejected:
    @test_throws MLJTransforms.COLLISION_NEW_VAL_ME(1) missingness_encoder_fit(
        (smoker = X.smoker,);
        label_for_missing = Dict{Type, Any}(Number => 1),
    )
end



@testset "Test Missingness Encoder Output Types" begin
    # Define a table with missing values
    Xm = (
        A = categorical(["Ben", "John", missing, missing, "Mary", "John", missing]),
        B = [1.85, 1.67, missing, missing, 1.5, 1.67, missing],
        C = categorical([7, 5, missing, missing, 10, 0, missing]),
        D = categorical([23, 23, 44, 66, 14, 23, missing], ordered = true),
        E = categorical([missing, 'g', 'r', missing, 'r', 'g', 'p']),
    )

    encoder = MissingnessEncoder()
    mach = fit!(machine(encoder, Xm))
    Xnew = MLJBase.transform(mach, Xm)

    schema(Xm)
    schema(Xnew)
    Xnew.B

    scs = schema(Xnew).scitypes
    for (i, type) in enumerate(schema(Xm).scitypes)
        print(nonmissingtype(type))
        if nonmissingtype(type) <: Multiclass
            @test scs[i] <: Multiclass
        else
            scs[i] == type
        end
    end
end

@testset "MissingnessEncoder accepts concrete custom label types" begin
    for (a, b, key, label) in (("a", "b", AbstractString, "NA"), ('a', 'b', Char, '?'))
        X = (
            selected = categorical([a, missing, b, a]),
            other = categorical([a, b, b, missing]),
        )
        encoder = MissingnessEncoder(
            features = :selected,
            ignore = false,
            label_for_missing = Dict(key => label),
        )
        mach = fit!(machine(encoder, X); verbosity = 0)
        result = MLJBase.transform(mach, X)
        @test unwrap.(result.selected) == [a, label, b, a]
        @test isequal(result.other, X.other)
    end
end
