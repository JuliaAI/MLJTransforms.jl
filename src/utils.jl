# add utility functions here

has_infinite_scitype(col) = scitype(col) <:AbstractVector{<:Union{Missing,Infinite}}

# method to extrac, `Infinite` scitype features from a table, given a subset of features.
actualfeatures(features::Nothing, table) =
    filter(Tables.columnnames(table)) do feature
        MLJTransforms.has_infinite_scitype(Tables.getcolumn(table, feature))
    end
function actualfeatures(features::Vector{Symbol}, table)
    diff = setdiff(features, Tables.columnnames(table))
    diff != [] &&
        throw(ArgumentError(string(
            "Column(s) ",
            join([x for x in diff], ", "),
            " are not in the dataset."),
                            )
              )
    for feature in features
        MLJTransforms.has_infinite_scitype(Tables.getcolumn(table, feature)) ||
            throw(ArgumentError("Column $feature's scitype is not Infinite."))
    end
    return Tuple(features)
end

const MAX_DEPTH_NAME_CONFLICT_RESOLUTION = 10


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
    for i in 1:MAX_DEPTH_NAME_CONFLICT_RESOLUTION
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
    length(suffix) < MAX_DEPTH_NAME_CONFLICT_RESOLUTION ||
        error("Unable to resolve name conflicts when generating new monomial names.")
    return Tuple(candidates)
end
