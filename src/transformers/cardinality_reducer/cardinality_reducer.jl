
include("errors.jl")

"""
**Private method.**

Fit a transformer that maps any level of a categorical feature that occurs with
frequency < `min_frequency` into a new level (e.g., "Other"). This is useful when some categorical features have
high cardinality and many levels are infrequent. This assumes that the categorical features have raw
types that are in `Char`, `AbstractString`, and `Number`.

# Arguments

    $X_doc
    $features_doc
    $ignore_doc
    $ordered_factor_doc
  - `min_frequency::Real=3`: Any level of a categorical feature that occurs with frequency < `min_frequency` will be mapped to a new level. Could be
    an integer or a float which decides whether raw counts or normalized frequencies are used.
  - `label_for_infrequent::Dict{<:Type, <:Any}()= Dict( AbstractString => "Other", Char => 'O', )`: A
    dictionary where the possible values for keys are the types in `Char`, `AbstractString`, and `Number` and each value signifies
    the new level to map into given a column raw super type. By default, if the raw type of the column subtypes `AbstractString`
    then the new value is `"Other"` and if the raw type subtypes `Char` then the new value is `'O'`
    and if the raw type subtypes `Number` then the new value is the lowest value in the column - 1.
    If the raw type of the column cannot hold the new value exactly (e.g., `-1` for a `Bool` or
    unsigned integer column), the raw type of the transformed column is widened accordingly.

# Returns as a named-tuple

  - `new_cat_given_col_val`: A dictionary that maps each level in a
    categorical feature to a new level (either itself or the new level specified in `label_for_infrequent`)
  $encoded_features_doc
"""
function cardinality_reducer_fit(
    X,
    features = Symbol[];
    ignore::Bool = true,
    ordered_factor::Bool = false,
    min_frequency::Real = 3,
    label_for_infrequent::Dict{<:Type, <:Any} = Dict(
        AbstractString => "Other",
        Char => 'O',
    ),
)
    supportedtypes_list = [Char, AbstractString, Number]
    supportedtypes = Union{supportedtypes_list...}

    # 1. Define feature mapper
    function feature_mapper(col, name)
        nonmissing_col = Missing <: eltype(col) ? collect(skipmissing(col)) : col
        val_to_freq =
            (min_frequency isa AbstractFloat) ? proportionmap(nonmissing_col) :
            countmap(nonmissing_col)
        feat_levels = rawlevels(col)
        col_type = eltype(feat_levels)

        # Ensure column type is valid (can't test because never occurs)
        # Converting array elements to strings before wrapping in a `CategoricalArray`, as...
        if !(col_type <: supportedtypes)
            throw(ArgumentError(UNSUPPORTED_COL_TYPE(col_type)))
        end

        # Ensure label_for_infrequent keys are valid types
        for possible_col_type in keys(label_for_infrequent)
            if !(possible_col_type in supportedtypes_list)
                throw(ArgumentError(VALID_TYPES_NEW_VAL(possible_col_type)))
            end
        end

        # Check no collision between values(label_for_infrequent) and the levels of the
        # column. We check all levels, not just those observed in the training rows, as
        # an unobserved level (e.g., one only present in a test fold) would otherwise be
        # silently merged with the infrequent levels:
        for value in values(label_for_infrequent)
            if value in feat_levels
                throw(ArgumentError(COLLISION_NEW_VAL(value)))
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

        infrequent_levels = filter(feat_levels) do level
            level in keys(val_to_freq) && val_to_freq[level] < min_frequency
        end
        isempty(infrequent_levels) && return Dict{col_type, col_type}()

        new_level = if elgrandtype in keys(label_for_infrequent)
            label_for_infrequent[elgrandtype]
        elseif elgrandtype == Number
            minimum(feat_levels) - 1
        else
            throw(ArgumentError(UNSPECIFIED_COL_TYPE(col_type, label_for_infrequent)))
        end

        # The raw type of the column may need to be widened to hold the new level (e.g.,
        # `-1` for a `Bool` or unsigned integer column):
        T = new_level_type(col_type, new_level)
        new_cat_given_col_val =
            Dict{col_type, T}(level => new_level for level in infrequent_levels)
        return new_cat_given_col_val
    end

    # 2. Pass it to generic_fit
    new_cat_given_col_val, encoded_features = generic_fit(
        X, features; ignore = ignore, ordered_factor = ordered_factor,
        feature_mapper = feature_mapper,
    )
    cache = (
        new_cat_given_col_val = new_cat_given_col_val,
        encoded_features = encoded_features,
    )
    return cache
end


"""
**Private method.**

Apply a fitted cardinality reducer to a table given the output of `cardinality_reducer_fit`

# Arguments

  - `X`: A table where the elements of the categorical features have [scitypes](https://juliaai.github.io/ScientificTypes.jl/dev/)
    `Multiclass` or `OrderedFactor`
  - `cache`: The output of `cardinality_reducer_fit`

# Returns

  - `X_tr`: The table with selected features after the selected features are transformed by cardinality reducer
"""
function cardinality_reducer_transform(X, cache::NamedTuple)
    new_cat_given_col_val = cache.new_cat_given_col_val
    return generic_transform(
        X,
        new_cat_given_col_val;
        ignore_unknown = true,
        ensure_categorical = true,
    )
end
