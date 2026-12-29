### TargetEncoding with MLJ Interface

# 1. Interface Struct
mutable struct TargetEncoder{R1 <: Real, R2 <: Union{Real,Symbol}, A <: Any} <:
               Unsupervised
    features::A
    ignore::Bool
    ordered_factor::Bool
    lambda::R1
    m::R2
end;

# 2. Constructor
function TargetEncoder(;
    features = Symbol[],
    ignore = true,
    ordered_factor = false,
    lambda = 1.0,
    m = 0,
)
    t = TargetEncoder(features, ignore, ordered_factor, lambda, m)
    MMI.clean!(t)
    return t
end;


# 3. Hyperparameter checks
function MMI.clean!(t::TargetEncoder)
    message = ""
    if isa(t.m, Real) &&  t.m < 0
        throw(
            ArgumentError(NON_NEGATIVE_m(t.m)),
        )
    end
    if t.lambda < 0 || t.lambda > 1
        throw(
            ArgumentError(INVALID_lambda(t.lambda)),
        )
    end
    return message
end


# 4. Fit result structure (what will be sent to transform)
struct TargetEncoderResult{
    I <: Integer,
    S <: AbstractString,
    A <: Any,            # Useless but likely can't do much better
} <: MMI.MLJType
    # target statistic for each level of each categorical feature
    y_stat_given_feat_level::Dict{A, A}
    task::S            # "Regression", "Classification"
    num_classes::I     # num_classes in case of classification
    y_classes::A      # y_classes in case of classification

end




# 5. Fitted parameters (for user access)
MMI.fitted_params(::TargetEncoder, fitresult) = (
    y_statistic_given_feat_level = fitresult.y_stat_given_feat_level,
    task = fitresult.task,
)

# 6. Fit method
function MMI.fit(transformer::TargetEncoder, verbosity::Int, X, y)
    generic_cache = target_encoder_fit(
        X, y,
        transformer.features;
        ignore = transformer.ignore,
        ordered_factor = transformer.ordered_factor,
        lambda = transformer.lambda,
        m = transformer.m,
    )
    fitresult = TargetEncoderResult(
        generic_cache.y_stat_given_feat_level,
        generic_cache.task,
        generic_cache.num_classes,
        generic_cache.y_classes,
    )
    report = (encoded_features = generic_cache.encoded_features,)        # report only has list of encoded features
    cache = nothing
    return fitresult, cache, report
end;


# 7. Transform method
function MMI.transform(transformer::TargetEncoder, fitresult, Xnew)
    generic_cache = (
        y_stat_given_feat_level = fitresult.y_stat_given_feat_level,
        num_classes = fitresult.num_classes,
        task = fitresult.task,
        y_classes = fitresult.y_classes,
    )
    Xnew_transf = target_encoder_transform(Xnew, generic_cache)
    return Xnew_transf
end

# 8. Extra metadata
MMI.metadata_pkg(
    TargetEncoder,
    package_name = "MLJTransforms",
    package_uuid = "23777cdb-d90c-4eb0-a694-7c2b83d5c1d6",
    package_url = "https://github.com/JuliaAI/MLJTransforms.jl",
    is_pure_julia = true,
)

MMI.metadata_model(
    TargetEncoder,
    input_scitype = Table,
    output_scitype = Table,
    load_path = "MLJTransforms.TargetEncoder",
)

MMI.target_in_fit(::Type{<:TargetEncoder}) = true


"""
$(MMI.doc_header(TargetEncoder))

`TargetEncoder` implements target encoding as defined in [1] to encode categorical variables
    into continuous ones using statistics from the target variable.

# Training data

In MLJ (or MLJBase) bind an instance `model` to data with

    mach = machine(model, X, y)

Here:

- `X` is any table of input features (eg, a `DataFrame`). Features to be transformed
  must have element scitype `Multiclass`, `OrderedFactor`, or a union of either with
  `Missing`. Use `schema(X)` to check scitypes. During fitting, rows with `missing`
  values for a feature are skipped when computing that feature's level statistics.
  Targets from all training rows contribute to the prior.

- `y` is the target, which can be any `AbstractVector` whose element scitype is
  `Continuous` or `Count` for regression problems and `Multiclass` or `OrderedFactor` for
  classification problems; check the scitype with `schema(y)`

Train the machine using `fit!(mach, rows=...)`.

# Hyper-parameters

$features_doc

$ignore_doc

$ordered_factor_doc

- `λ`: Shrinkage hyperparameter used to mix between posterior and prior statistics as
  described in [1]

- `m`: An integer hyperparameter to compute shrinkage as described in [1]. If `m=:auto`
  then m will be computed using empirical Bayes estimation as described in [1]

# Operations

- `transform(mach, Xnew)`: Apply target encoding to the features selected during
  fitting and return the resulting table. A `missing` value in an encoded feature
  gives `missing` in each corresponding output column.

# Fitted parameters

The fields of `fitted_params(mach)` are:

- `task`: Whether the task is `Classification` or `Regression`

- `y_statistic_given_feat_level`: A dictionary with the necessary statistics to encode
  each categorical feature. It maps each level in each categorical feature to a statistic
  computed over the target. A level that is in the pool of a feature but does not occur in
  the training rows is mapped to the prior statistic (the mean of the target for
  regression, or the overall class frequencies for classification).

# Report

The fields of `report(mach)` are:

$encoded_features_doc

# Examples

```julia
using MLJ

# Define categorical features
A = ["g", "b", "g", "r", "r",]
B = [1.0, 2.0, 3.0, 4.0, 5.0,]
C = ["f", "f", "f", "m", "f",]
D = [true, false, true, false, true,]
E = [1, 2, 3, 4, 5,]

# Define the target variable
y = ["c1", "c2", "c3", "c1", "c2",]

# Combine into a named tuple
X = (A = A, B = B, C = C, D = D, E = E)

# Coerce A, C, D to multiclass and B to continuous and E to ordinal
X = coerce(X,
:A => Multiclass,
:B => Continuous,
:C => Multiclass,
:D => Multiclass,
:E => OrderedFactor,
)
y = coerce(y, Multiclass)

encoder = TargetEncoder(ordered_factor = false, lambda = 1.0, m = 0,)
mach = fit!(machine(encoder, X, y))
Xnew = transform(mach, X)

julia > schema(Xnew)
┌───────┬──────────────────┬─────────────────────────────────┐
│ names │ scitypes         │ types                           │
├───────┼──────────────────┼─────────────────────────────────┤
│ A_1   │ Continuous       │ Float64                         │
│ A_2   │ Continuous       │ Float64                         │
│ A_3   │ Continuous       │ Float64                         │
│ B     │ Continuous       │ Float64                         │
│ C_1   │ Continuous       │ Float64                         │
│ C_2   │ Continuous       │ Float64                         │
│ C_3   │ Continuous       │ Float64                         │
│ D_1   │ Continuous       │ Float64                         │
│ D_2   │ Continuous       │ Float64                         │
│ D_3   │ Continuous       │ Float64                         │
│ E     │ OrderedFactor{5} │ CategoricalValue{Int64, UInt32} │
└───────┴──────────────────┴─────────────────────────────────┘
```

# Reference
[1] Micci-Barreca, Daniele.
    “A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems”
    SIGKDD Explor. Newsl. 3, 1 (July 2001), 27–32.

See also
[`OneHotEncoder`](@ref)
"""
TargetEncoder
