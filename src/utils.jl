# add utility functions here

"""
    new_level_type(col_type, new_level)

*Private method.*

Return the raw type to use for a categorical feature with raw type `col_type` once the new
level `new_level` is added to it. This is `col_type` itself when `new_level` can be
converted to `col_type` exactly, and the promotion of `col_type` and `typeof(new_level)`
otherwise. For example, a `Bool` feature, or an unsigned integer feature with lowest level
`0`, cannot hold the default numeric label `minimum(levels) - 1 == -1`, so the raw type is
widened to `Int`.

"""
function new_level_type(col_type::Type, new_level)
    new_level isa col_type && return col_type
    converted = try
        convert(col_type, new_level)
    catch err
        err isa Union{InexactError, MethodError} || rethrow()
        return promote_type(col_type, typeof(new_level))
    end
    isequal(converted, new_level) && return col_type
    return promote_type(col_type, typeof(new_level))
end

ERR_FEATURE_SCITYPE(feature) = ArgumentError("Column $feature's scitype is not Infinite. ")
ERR_FEATURE_MISSING(diff) = ArgumentError(
    string(
        "Column(s) ",
        join([x for x in diff], ", "),
        " are not in the dataset."),
)

# method to extrac, `Infinite` scitype features from a table, given a subset of features.
function actualfeatures(features, table)
    s = Tables.rowtable(schema(table))
    all_features = first.(s)
    check_scitypes = !isnothing(features)
    features = if isnothing(features)
        all_features
    else
        diff = setdiff(features, all_features)
        isempty(diff) || throw(ERR_FEATURE_MISSING(diff))
        features
    end
    s_filtered = filter(s) do (feature, scitype, _)
        if feature in features
            if scitype != Missing && scitype <: Union{Missing,Infinite}
                return true
            else
                check_scitypes && throw(ERR_FEATURE_SCITYPE(feature))
            end
        end
        return false
    end
    return Tuple(first.(s_filtered))
end

"""
    new_names(existing_names, premonomials)

*Private method.*

Here `existing_names` is a vector of symbols and `premonomials` is a vector of vectors
with elements from `existing_names`. For example,

```julia
existing_names = [:x, :y, :z]
premonomials = [[:x, :y], [:x, :z], [:y, :z], [:x, :y, :z]]
```

For each vector `p` in `premonomials`, we concatenate the elements of `p` into a string,
with the elements separated by underscores. For example `p = [:x ,:y:,:z]` becomes
`:(x_y_z)`. A tuple of the concatenations is returned.

However, we reject all concatenations if one of the following conflicts occur:

- An "internal conflict": Two of the concatenations agree (e.g., `p = [:a, :b_c]`
  and `q = [:a_b, :c]` have the same concatenation).

- An "external conflict": A concatenation clashes with an element of `existing_names`.

In that case we retry with every element of every element of `premonomials` suffixed with
"!". For example, `p` above now becomes `:(x!_x!_y!)`. We append as many "!"  suffixes are
needed to resolve both kinds of conflict.

For more examples, see test/utils.jl.

"""
function new_names(existing_names, premonomials)
    suffix = ""
    candidates = []
    while true
        candidates = map(premonomials) do premonomial
            # wrap each variable names with suffix and prefix:
            premonomial = map(premonomial) do variable
                "$(string(variable))$suffix"
            end
            Symbol(join(premonomial, "_"))
        end
        no_internal_conflicts = length(unique(candidates)) == length(candidates)
        no_external_conflicts = isempty(intersect(candidates, existing_names))
        no_conflicts = no_internal_conflicts && no_external_conflicts
        no_conflicts && break
        suffix *= "!"
    end
    return Tuple(candidates)
end
