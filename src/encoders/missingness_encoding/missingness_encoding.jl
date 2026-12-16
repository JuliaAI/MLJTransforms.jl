include("errors.jl")

"""
**Private method.**

Fit a transformer that maps any missing value into a new level (e.g., "Missing"). By this, missingness will be treated as a new
level by any subsequent model. This assumes that the categorical features have raw
types that are in `Char`, `AbstractString`, and `Number`.

# Arguments

    $X_doc
    $features_doc
    $ignore_doc
    $ordered_factor_doc
  - `label_for_missing::Dict{<:Type, <:Any}()= Dict( AbstractString => "missing", Char => 'm', )`: A
    dictionary where the possible values for keys are the types in `Char`, `AbstractString`, and `Number` and where each value
    signifies the new level to map into given a column raw super type. By default, if the raw type of the column subtypes `AbstractString`
    then missing values will be replaced with `"missing"` and if the raw type subtypes `Char` then the new value is `'m'`
    and if the raw type subtypes `Number` then the new value is the lowest value in the column - 1.
    If the raw type of the column cannot hold the new value exactly (e.g., `-1` for a `Bool` or
    unsigned integer column), the raw type of the transformed column is widened accordingly.

# Returns as a named-tuple

  - `label_for_missing_given_feature`: A dictionary that for each column, maps `missing` into some value according to `label_for_missing`
  $encoded_features_doc
"""
function missingness_encoder_fit(
    X,
    features = Symbol[];
    ignore::Bool = true,
    ordered_factor::Bool = false,
    label_for_missing::Dict{<:Type, <:Any} = Dict(
        AbstractString => "missing",
        Char => 'm',
    ),
)
    supportedtypes_list = [Char, AbstractString, Number]
    supportedtypes = Union{supportedtypes_list...}

    # 1. Define feature mapper
    function feature_mapper(col, name)
        feat_levels = unwrap.(levels(col; skipmissing = true))
        col_type = nonmissingtype(eltype(feat_levels))

        # Ensure column type is valid (can't test because never occurs)
        # Converting array elements to strings before wrapping in a `CategoricalArray`, as...
        if !(col_type <: supportedtypes)
            throw(ArgumentError(UNSUPPORTED_COL_TYPE_ME(col_type)))
        end

        # Ensure label_for_missing keys are valid types
        for possible_col_type in keys(label_for_missing)
            if !(possible_col_type in supportedtypes_list)
                throw(ArgumentError(VALID_TYPES_NEW_VAL_ME(possible_col_type)))
            end
        end

        # Check no collision between keys(label_for_missing) and feat_levels
        for value in values(label_for_missing)
            if !ismissing(value)
                if value in feat_levels
                    throw(ArgumentError(COLLISION_NEW_VAL_ME(value)))
                end
            end
        end

        # Get ancestor type of column
        elgrandtype = nothing
        for allowed_type in supportedtypes_list
            if col_type <: allowed_type
                elgrandtype = allowed_type
                break
            end
        end

        # Missing levels are mapped (nonmissing levels remain as is)
        new_level = if elgrandtype in keys(label_for_missing)
            label_for_missing[elgrandtype]
        elseif elgrandtype == Number
            minimum(feat_levels) - 1
        else
            throw(ArgumentError(UNSPECIFIED_COL_TYPE_ME(col_type, label_for_missing)))
        end

        # The raw type of the column may need to be widened to hold the new level (e.g.,
        # `-1` for a `Bool` or unsigned integer column):
        T = new_level_type(col_type, new_level)
        label_for_missing_given_feature = Dict{Missing, T}(missing => new_level)

        return label_for_missing_given_feature
    end

    # 2. Pass it to generic_fit
    label_for_missing_given_feature, encoded_features = generic_fit(
        X, features; ignore = ignore, ordered_factor = ordered_factor,
        feature_mapper = feature_mapper,
    )
    cache = (
        label_for_missing_given_feature = label_for_missing_given_feature,
        encoded_features = encoded_features,
    )
    return cache
end

"""
**Private method.**

Apply a fitted missingness encoder to a table given the output of `missingness_encoder_fit`

# Arguments

  - `X`: A table where the elements of the categorical features have [scitypes](https://juliaai.github.io/ScientificTypes.jl/dev/)
    `Multiclass` or `OrderedFactor`
  - `cache`: The output of `missingness_encoder_fit`

# Returns

  - `X_tr`: The table with selected features after the selected features are transformed by missingness encoder
"""
function missingness_encoder_transform(X, cache::NamedTuple)
    label_for_missing_given_feature = cache.label_for_missing_given_feature
    return generic_transform(
        X,
        label_for_missing_given_feature;
        ignore_unknown = true,
        ensure_categorical = true,
    )
end

