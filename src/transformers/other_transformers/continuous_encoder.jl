INFO_DROPPED(features) = "Some features cannot be replaced with "*
    "`Continuous` features and will be dropped: "*
    "$features. "

@with_kw_noshow mutable struct ContinuousEncoder <: Unsupervised
    drop_last::Bool                = false
    one_hot_ordered_factors::Bool  = false
    transform_silently::Bool = false
end

isconvertible(T) = (T <: Union{Continuous,Missing} ||
    T <:  Union{Finite,Missing} || T <: Union{Count,Missing}) && T != Missing

function MMI.fit(transformer::ContinuousEncoder, verbosity::Int, X)

    # what features can be converted and therefore kept?
    s = schema(X)
    features = s.names
    scitypes = s.scitypes
    feature_scitype_tuples = zip(features, scitypes) |> collect
    features_to_keep  =
        first.(filter(t -> isconvertible(last(t)), feature_scitype_tuples))
    features_to_be_dropped = setdiff(collect(features), features_to_keep)

    if verbosity > 0
        !isempty(features_to_be_dropped) && @info INFO_DROPPED(features_to_be_dropped)
    end

    # fit the one-hot encoder:
    hot_encoder =
        OneHotEncoder(; ordered_factor=transformer.one_hot_ordered_factors,
                      drop_last=transformer.drop_last)
    hot_fitresult, _, hot_report = MMI.fit(hot_encoder, verbosity - 1, X)

    new_features = setdiff(hot_report.new_features, features_to_be_dropped)

    # Record the training levels of the `OrderedFactor` features that are
    # turned into `Continuous` ones, so that `transform` can encode them
    # with the same codes even if new data lists the levels in a different
    # order or only contains some of them:
    ordered_factor_levels = Dict{Symbol,Vector}()
    if !transformer.one_hot_ordered_factors
        for (ftr, T) in feature_scitype_tuples
            if T <: Union{Missing, OrderedFactor} && ftr in features_to_keep
                ordered_factor_levels[ftr] = rawlevels(MMI.selectcols(X, ftr))
            end
        end
    end

    fitresult = (features_to_keep=features_to_keep,
                 one_hot_encoder=hot_encoder,
                 one_hot_encoder_fitresult=hot_fitresult,
                 ordered_factor_levels=ordered_factor_levels)

    # generate the report:
    report = (features_to_keep=features_to_keep,
              new_features=new_features)

    cache = nothing

    return fitresult, cache, report

end

MMI.fitted_params(::ContinuousEncoder, fitresult) = fitresult

function MMI.transform(transformer::ContinuousEncoder, fitresult, X)

    features_to_keep = fitresult.features_to_keep
    hot_encoder = fitresult.one_hot_encoder
    hot_fitresult = fitresult.one_hot_encoder_fitresult

    # dump unseen or untransformable features:
    if !issubset(features_to_keep, MMI.schema(X).names)
        throw(
            ArgumentError(
                "Supplied frame does not admit previously selected features."
            )
        )
    end
    X0 = MMI.selectcols(X, features_to_keep)

    # one-hot encode:
    X1 = transform(hot_encoder, hot_fitresult, X0)

    # align `OrderedFactor` features with the levels seen in `fit`:
    X2 = _align_ordered_factor_levels(X1, fitresult.ordered_factor_levels)

    # convert remaining to continuous:
    verbosity = transformer.transform_silently ? 0 : 1

    # `OneHotEncoder` returns `Vector{Missing}` columns when every value of a
    # feature is missing in the new data. `Missing` matches both `Count` and
    # `OrderedFactor` below, so `coerce` would fail. The coercion itself can
    # also produce such columns for ordered factors that are all missing:
    X3 = _continuous_missing_columns(X2)
    Y = coerce(X3, Count=>Continuous, OrderedFactor=>Continuous; verbosity)
    return _continuous_missing_columns(Y)

end

# Replace columns whose element type is `Missing` with continuous columns.
# These are the types of the corresponding columns when the same missing
# values occur together with non-missing values.
function _continuous_missing_columns(X)
    cols = Tables.Columns(X)
    names = Tables.columnnames(cols)
    any(nm -> eltype(Tables.getcolumn(cols, nm)) == Missing, names) || return X
    new_cols = map(names) do nm
        col = Tables.getcolumn(cols, nm)
        eltype(col) == Missing || return col
        return Vector{Union{Missing,Float64}}(fill(missing, length(col)))
    end
    named_cols = NamedTuple{tuple(names...)}(tuple(new_cols...))
    return MMI.table(named_cols, prototype=X)
end

# Return a table like `X` in which each column listed in
# `ordered_factor_levels` has its levels set to the recorded training
# levels. Columns are copied first, so neither the input table nor any
# column it shares with `X` is mutated, and views (`SubArray`s) are
# materialized into `CategoricalVector`s that support `levels!`.
function _align_ordered_factor_levels(X, ordered_factor_levels)
    isempty(ordered_factor_levels) && return X
    cols = Tables.Columns(X)
    names = Tables.columnnames(cols)
    any(nm -> haskey(ordered_factor_levels, nm), names) || return X
    new_cols = map(names) do nm
        col = Tables.getcolumn(cols, nm)
        haskey(ordered_factor_levels, nm) || return col
        aligned = copy(col)
        try
            levels!(aligned, ordered_factor_levels[nm])
        catch err
            err isa ArgumentError || rethrow()
            throw(
                ArgumentError(
                    "Found category level mismatch in feature `$nm`: " *
                    "new data contains levels not seen in fit.",
                ),
            )
        end
        return aligned
    end
    named_cols = NamedTuple{tuple(names...)}(tuple(new_cols...))
    return MMI.table(named_cols, prototype=X)

end

metadata_model(ContinuousEncoder,
    input_scitype   = Table,
    output_scitype = Table(Continuous),
    load_path    = "MLJTransforms.ContinuousEncoder")

# Package metadata for docstring generation
metadata_pkg(ContinuousEncoder,
    package_name = "MLJTransforms",
    package_uuid = "23777cdb-d90c-4eb0-a694-7c2b83d5c1d6",
    package_url = "https://github.com/JuliaAI/MLJTransforms.jl",
    is_pure_julia = true,
    package_license = "MIT")

"""
$(MLJModelInterface.doc_header(ContinuousEncoder))

Use this model to arrange all features (features) of a table to have
`Continuous` element scitype, by applying the following protocol to
each feature `ftr`:

- If `ftr` is already `Continuous` or `Union{Missing,Continuous}`, retain it.

- If `ftr` is `Multiclass` or `Union{Missing, Multiclass}, one-hot encode it.

- If `ftr` is `OrderedFactor` or `Union{Missing, OrderedFactor}`, replace it with
  `coerce(ftr, Continuous)` (vector of floating point integers), unless
  `one_hot_ordered_factors=true` is specified, in which case one-hot encode it.

- If `ftr` is `Count` or `Union{Missing, Count}`, replace it with `coerce(ftr,
  Continuous)`.

- If `ftr` has some other element scitype, or was not observed in
  fitting the encoder, drop it from the table.

**Warning:** This transformer assumes that `levels(col)` for any
`Multiclass` or `OrderedFactor` column, `col`, is the same for
training data and new data to be transformed.

To selectively one-hot-encode categorical features (without dropping
features) use [`OneHotEncoder`](@ref) instead.


# Training data

In MLJ or MLJBase, bind an instance `model` to data with

    mach = machine(model, X)

where

- `X`: Any Tables.jl compatible table. Features can be of mixed type
  but only those with element scitype `Multiclass` or `OrderedFactor`
  can be encoded. Check column scitypes with `schema(X)`.

Train the machine using `fit!(mach, rows=...)`.


# Hyper-parameters

- `drop_last=false`: Whether to drop the column corresponding to the
  final class of one-hot encoded features. For example, a three-class
  feature is spawned into three new features if `drop_last=false`, but
  two just features otherwise.

- `one_hot_ordered_factors=false`: Whether to one-hot any feature `ftr` with
  `OrderedFactor` element scitype, or to instead replace it with `coerce(ftr,
  Continuous)`. For example, in this latter case, `coerce([3, 5, 4], OrderedFactor)`
  encodes as `[1.0, 3.0, 2.0]`.

- `transform_silently=false`: Set to `true` to suppress messages about the existence of
  missing values when calling `transform` on data which contains them.


# Fitted parameters

The fields of `fitted_params(mach)` are:

- `features_to_keep`:  Names of features that will not be dropped from
  the table

- `one_hot_encoder`: The `OneHotEncoder` model instance for handling
  the one-hot encoding

- `one_hot_encoder_fitresult`: The fitted parameters of the
  `OneHotEncoder` model

- `ordered_factor_levels`: Dictionary mapping each kept `OrderedFactor`
  feature to its training levels, used to give each level the same code
  on new data. Empty if `one_hot_ordered_factors=true`.


# Report

- `features_to_keep`: Names of input features that will not be dropped
  from the table

- `new_features`: Names of all output features


# Example

```julia
X = (name=categorical(["Danesh", "Lee", "Mary", "John"]),
     grade=categorical(["A", "B", "A", "C"], ordered=true),
     height=[1.85, 1.67, 1.5, 1.67],
     n_devices=[3, 2, 4, 3],
     comments=["the force", "be", "with you", "too"])

julia> schema(X)
┌───────────┬──────────────────┐
│ names     │ scitypes         │
├───────────┼──────────────────┤
│ name      │ Multiclass{4}    │
│ grade     │ OrderedFactor{3} │
│ height    │ Continuous       │
│ n_devices │ Count            │
│ comments  │ Textual          │
└───────────┴──────────────────┘

encoder = ContinuousEncoder(drop_last=true)
mach = fit!(machine(encoder, X))
W = transform(mach, X)

julia> schema(W)
┌──────────────┬────────────┐
│ names        │ scitypes   │
├──────────────┼────────────┤
│ name__Danesh │ Continuous │
│ name__John   │ Continuous │
│ name__Lee    │ Continuous │
│ grade        │ Continuous │
│ height       │ Continuous │
│ n_devices    │ Continuous │
└──────────────┴────────────┘

julia> setdiff(schema(X).names, report(mach).features_to_keep) # dropped features
1-element Vector{Symbol}:
 :comments

```

See also [`OneHotEncoder`](@ref)
"""
ContinuousEncoder
