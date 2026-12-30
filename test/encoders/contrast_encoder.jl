using MLJTransforms: contrast_encoder_fit, contrast_encoder_transform, get_dummy_contrast,
    get_sum_contrast,
    create_backward_vector, get_backward_diff_contrast, get_forward_diff_contrast,
    create_helmert_vector, get_helmert_contrast, ContrastEncoder

stable_rng = StableRNGs.StableRNG(123)
X = (name   = categorical(["Ben", "John", "Mary", "John"]),
    height = [1.85, 1.67, 1.5, 1.67],
    favnum = categorical([7, 5, 10, 1]),
    age    = [23, 23, 14, 23])


@testset "Contrast Encoder Error Handling" begin
    # Example definitions to allow the test to run
    function dummy_buildmatrix(colname, k)
        # Simple dummy function to generate a matrix of correct size
        return randn(k, k - 1)  # Adjust dimensions as needed for the test
    end

    # Define a DataFrame or appropriate data structure to test with
    data = DataFrame(
        A = categorical(["level1", "level2", "level3"]),
        B = categorical(["levelX", "levelY", "levelZ"]),
    )

    # Test IGNORE_MUST_FALSE_VEC_MODE error
    @test_throws MLJTransforms.IGNORE_MUST_FALSE_VEC_MODE begin
        contrast_encoder_fit(data, [:A], mode = [:contrast], ignore = true)
    end

    # Test LENGTH_MISMATCH_VEC_MODE error
    @test_throws MLJTransforms.LENGTH_MISMATCH_VEC_MODE(2, 1) begin
        contrast_encoder_fit(
            data,
            [:A],
            mode = [:contrast, :dummy],
            buildmatrix = dummy_buildmatrix,
            ignore = false,
        )
    end

    # Test BUILDFUNC_MUST_BE_SPECIFIED error (scalar, vector, and MLJ interface)
    @test_throws ArgumentError(MLJTransforms.BUILDFUNC_MUST_BE_SPECIFIED) begin
        contrast_encoder_fit(data, [:A], mode = :contrast, ignore = false)
    end
    @test_throws ArgumentError(MLJTransforms.BUILDFUNC_MUST_BE_SPECIFIED) begin
        contrast_encoder_fit(data, [:A, :B], mode = [:contrast, :dummy], ignore = false)
    end
    @test_throws ArgumentError(MLJTransforms.BUILDFUNC_MUST_BE_SPECIFIED) begin
        contrast_encoder_fit(data, [:A, :B], mode = [:dummy, :hypothesis], ignore = false)
    end
    @test_throws ArgumentError(MLJTransforms.BUILDFUNC_MUST_BE_SPECIFIED) begin
        MLJBase.fit(
            ContrastEncoder(features = [:A, :B], mode = [:hypothesis, :dummy], ignore = false),
            0,
            data,
        )
    end

    # Test non-Vector AbstractVector{Symbol} modes (e.g. SubArray view)
    sub_modes = view([:sum, :dummy, :helmert], 1:2)
    cache_sub = contrast_encoder_fit(data, [:A, :B], mode = sub_modes, ignore = false)
    @test cache_sub.vector_given_value_given_feature[:A]["level1"] == get_sum_contrast(3)[1, :]
    @test cache_sub.vector_given_value_given_feature[:B]["levelX"] == get_dummy_contrast(3)[1, :]
    @test_throws ArgumentError(MLJTransforms.IGNORE_MUST_FALSE_VEC_MODE) begin
        contrast_encoder_fit(data, [:A, :B], mode = sub_modes, ignore = true)
    end
    @test_throws ArgumentError(MLJTransforms.BUILDFUNC_MUST_BE_SPECIFIED) begin
        contrast_encoder_fit(
            data,
            [:A, :B],
            mode = view([:contrast, :dummy, :helmert], 1:2),
            ignore = false,
        )
    end

    # Test MATRIX_SIZE_ERROR
    wrong_buildmatrix = (levels, k) -> randn(k, k)  # Incorrect dimensions
    k = 3  # Number of levels in data[:A]
    wrong_size = (k, k)
    @test_throws MLJTransforms.MATRIX_SIZE_ERROR(k, wrong_size, :A) begin
        contrast_encoder_fit(
            data,
            [:A],
            mode = :contrast,
            buildmatrix = wrong_buildmatrix,
            ignore = false,
        )
    end

    # Test MATRIX_SIZE_ERROR_HYP
    wrong_buildmatrix_hyp = (levels, k) -> randn(k, k + 1)  # Incorrect dimensions for hypothesis matrix
    wrong_size_hyp = (k, k + 1)
    @test_throws MLJTransforms.MATRIX_SIZE_ERROR_HYP(k, wrong_size_hyp, :A) begin
        contrast_encoder_fit(
            data,
            [:A],
            mode = :hypothesis,
            buildmatrix = wrong_buildmatrix_hyp,
            ignore = false,
        )
    end

end

@testset "Distinct contrast names across features" begin
    X = (
        a = categorical(["b_x", "c", "c"]),
        a_b = categorical(["x", "y", "x"]),
        a_b__x = [2, 4, 6],
    )
    encoder = ContrastEncoder()
    fitresult, _, _ = MLJBase.fit(encoder, 0, X)
    Xt = MLJBase.transform(encoder, fitresult, X)

    # The first candidate is already generated and the next is an input column.
    @test keys(Xt) == (:a_b_x, :a_b___x, :a_b__x)
    @test Xt.a_b_x == [1, 0, 0]
    @test Xt.a_b___x == [1, 0, 1]
    @test Xt.a_b__x == X.a_b__x
end

@testset "Dummy Coding Tests" begin
    for k in 2:5  # Testing for various numbers of levels
        contrast_matrix = get_dummy_contrast(k)
        expected_matrix = Matrix(1.0I, k, k - 1)
        @test contrast_matrix == expected_matrix
        @test size(contrast_matrix) == (k, k - 1)
    end
    # test that fit is correct for dummy Coding
    cache = contrast_encoder_fit(X, [:name]; ignore = false, mode = :dummy)
    k = length(rawlevels(X.name))
    contrast_matrix = get_dummy_contrast(k)
    for (i, level) in enumerate(rawlevels(X.name))
        @test cache.vector_given_value_given_feature[:name][level] == contrast_matrix[i, :]
    end
end


@testset "Sum Coding Tests" begin
    # Manually define the expected matrix for a 4-level categorical variable
    expected_matrix_4 = [ 1.0  0.0  0.0;
         0.0  1.0  0.0;
         0.0  0.0  1.0;
        -1.0 -1.0 -1.0]  # Sum of each column for the first three rows is zeroed by the last row
    contrast_matrix_4 = get_sum_contrast(4)
    @test contrast_matrix_4 == expected_matrix_4
    @test size(contrast_matrix_4) == (4, 3)

    # Additional tests can be included for different levels, with each matrix defined manually
    # Example for 3 levels
    expected_matrix_3 = [ 1.0  0.0;
         0.0  1.0;
        -1.0 -1.0]
    contrast_matrix_3 = get_sum_contrast(3)
    @test contrast_matrix_3 == expected_matrix_3
    @test size(contrast_matrix_3) == (3, 2)
    # test that fit is correct for sum Coding
    cache = contrast_encoder_fit(X, [:name, :favnum]; ignore = false, mode = :sum)
    k = length(rawlevels(X.favnum))
    contrast_matrix = get_sum_contrast(k)
    for (i, level) in enumerate(rawlevels(X.favnum))
        @test cache.vector_given_value_given_feature[:favnum][level] ==
              contrast_matrix[i, :]
    end
end

@testset "Backward Difference Coding Tests" begin
    # Manually define the expected matrix for a 4 level categorical variable
    expected_matrix_4 = [-0.75  -0.5  -0.25;
         0.25  -0.5  -0.25;
         0.25   0.5  -0.25;
         0.25   0.5   0.75]
    contrast_matrix_4 = get_backward_diff_contrast(4)
    @test contrast_matrix_4 == expected_matrix_4
    @test size(contrast_matrix_4) == (4, 3)

    # Test that fit is correct for backward Coding
    cache = contrast_encoder_fit(X, [:name, :favnum]; ignore = false, mode = :backward_diff)
    k = length(rawlevels(X.favnum))
    contrast_matrix = get_backward_diff_contrast(k)
    for (i, level) in enumerate(rawlevels(X.favnum))
        @test cache.vector_given_value_given_feature[:favnum][level] ==
              contrast_matrix[i, :]
    end
end

@testset "Forward Difference Coding Tests" begin
    for k in 2:5
        backward_matrix = get_backward_diff_contrast(k)
        forward_matrix = get_forward_diff_contrast(k)
        @test forward_matrix == -backward_matrix
        @test size(forward_matrix) == (k, k - 1)
    end

    # Test that fit is correct for forward Coding
    cache = contrast_encoder_fit(X, [:name, :favnum]; ignore = false, mode = :forward_diff)
    k = length(rawlevels(X.favnum))
    contrast_matrix = get_forward_diff_contrast(k)
    for (i, level) in enumerate(rawlevels(X.favnum))
        @test cache.vector_given_value_given_feature[:favnum][level] ==
              contrast_matrix[i, :]
    end
end

@testset "helmert_vector function tests" begin
    @test create_helmert_vector(1, 5) == [-1.0, 1.0, 0.0, 0.0, 0.0]
    @test create_helmert_vector(2, 5) == [-1.0, -1.0, 2.0, 0.0, 0.0]
    @test create_helmert_vector(3, 5) == [-1.0, -1.0, -1.0, 3.0, 0.0]
    @test create_helmert_vector(4, 5) == [-1.0, -1.0, -1.0, -1.0, 4.0]
    @test create_helmert_vector(1, 3) == [-1.0, 1.0, 0.0]
    @test create_helmert_vector(2, 3) == [-1.0, -1.0, 2.0]
    k = 4
    @test get_helmert_contrast(k) == [
        -1.0  -1.0  -1.0
         1.0  -1.0  -1.0
         0.0   2.0  -1.0
         0.0   0.0   3.0]
    # test that fit is correct for helmert Coding
    cache = contrast_encoder_fit(X, [:name, :favnum]; ignore = false, mode = :helmert)
    k = length(rawlevels(X.name))
    contrast_matrix = get_helmert_contrast(k)
    for (i, level) in enumerate(rawlevels(X.name))
        @test cache.vector_given_value_given_feature[:name][level] == contrast_matrix[i, :]
    end
end


# @testset "contrast matrix end-to-end test"
@testset "contrast mode end-to-end test" begin


    function buildrandomcontrast(colname, k)
        return rand(StableRNGs.StableRNG(123), k, k - 1)
    end

    cache = contrast_encoder_fit(X; mode = :contrast, buildmatrix = buildrandomcontrast)

    X_tr = contrast_encoder_transform(X, cache)
    X_tr_mlj = Tables.matrix(X_tr)[:, 1:end-1]


    df = DataFrame(X)

    mf = StatsModels.ModelFrame(
        StatsModels.@formula(age ~ (name + height + favnum)),
        df,
        contrasts = Dict(
            :name => StatsModels.ContrastsCoding(buildrandomcontrast(nothing, 3)),
            :favnum => StatsModels.ContrastsCoding(buildrandomcontrast(nothing, 4)),
        ),
    )

    X_tr_sm = StatsModels.ModelMatrix(mf).m[:, 2:end]

    @test X_tr_mlj == X_tr_sm
end

# @testset "hypothesis matrix end-to-end test"
@testset "hypothesis mode end-to-end test" begin

    function buildrandomhypothesis(colname, k)
        return rand(StableRNGs.StableRNG(123), k - 1, k)
    end

    cache = contrast_encoder_fit(X; mode = :hypothesis, buildmatrix = buildrandomhypothesis)
    X_tr = contrast_encoder_transform(X, cache)
    X_tr_mlj = Tables.matrix(X_tr)[:, 1:end-1]
    df = DataFrame(X)

    mf = StatsModels.ModelFrame(
        StatsModels.@formula(age ~ (name + height + favnum)),
        df,
        contrasts = Dict(
            :name => StatsModels.HypothesisCoding(
                buildrandomhypothesis(nothing, 3);
                levels = rawlevels(X.name),
                labels = [],
            ),
            :favnum => StatsModels.HypothesisCoding(
                buildrandomhypothesis(nothing, 4);
                levels = rawlevels(X.favnum),
                labels = [],
            ),
        ),
    )

    X_tr_sm = StatsModels.ModelMatrix(mf).m[:, 2:end]

    @test X_tr_mlj == X_tr_sm
end


function buildrandomhypothesis(colname, k)
    return rand(StableRNGs.StableRNG(123), k - 1, k)
end

function buildrandomcontrast(colname, k)
    return rand(StableRNGs.StableRNG(123), k, k - 1)
end

@testset "single-mode end-to-end test with StatsModels" begin
    # test end-to-end single_column transformations
    for ind in 1:6
        stats_models(k, ind) = [
            StatsModels.ContrastsCoding(buildrandomcontrast(nothing, k)),
            StatsModels.DummyCoding(; base = (k == 3) ? "Mary" : 10),
            StatsModels.EffectsCoding(; base = (k == 3) ? "Mary" : 10),
            StatsModels.SeqDiffCoding(),
            StatsModels.HelmertCoding(),
            StatsModels.HypothesisCoding(
                buildrandomhypothesis(nothing, k);
                levels = (k == 3) ? rawlevels(X.name) : rawlevels(X.favnum),
                labels = [],
            ),
        ][ind]
        modes = [:contrast, :dummy, :sum, :backward_diff, :helmert, :hypothesis]
        matrix_func =
            [buildrandomcontrast, nothing, nothing, nothing, nothing, buildrandomhypothesis]

        # Try MLJTransforms
        cache = contrast_encoder_fit(X; mode = modes[ind], buildmatrix = matrix_func[ind])
        X_tr = contrast_encoder_transform(X, cache)

        df = DataFrame(X)

        mf = StatsModels.ModelFrame(
            StatsModels.@formula(age ~ (name + height + favnum)),
            df,
            contrasts = Dict(
                :name => stats_models(3, ind),
                :favnum => stats_models(4, ind),
            ),
        )

        X_tr_mlj = Tables.matrix(X_tr)[:, 1:end-1]
        X_tr_sm = StatsModels.ModelMatrix(mf).m[:, 2:end]
        @test X_tr_mlj ≈ X_tr_sm
    end
end

@testset "multi-mode end-to-end test with StatsModels" begin
    # test end-to-end single_column transformations
    for ind1 in 1:6
        for ind2 in 2:5
            stats_models(k, ind) = [
                StatsModels.ContrastsCoding(buildrandomcontrast(nothing, k)),
                StatsModels.DummyCoding(; base = (k == 3) ? "Mary" : 10),
                StatsModels.EffectsCoding(; base = (k == 3) ? "Mary" : 10),
                StatsModels.SeqDiffCoding(),
                StatsModels.HelmertCoding(),
                StatsModels.HypothesisCoding(
                    buildrandomhypothesis(nothing, k);
                    levels = (k == 3) ? rawlevels(X.name) : rawlevels(X.favnum),
                    labels = [],
                ),
            ][ind]

            modes = [:contrast, :dummy, :sum, :backward_diff, :helmert, :hypothesis]
            matrix_func = [
                buildrandomcontrast,
                nothing,
                nothing,
                nothing,
                nothing,
                buildrandomhypothesis,
            ]

            # Try MLJTransforms
            cache = contrast_encoder_fit(
                X,
                [:name, :favnum];
                ignore = false,
                mode = [modes[ind1], modes[ind2]],
                buildmatrix = matrix_func[ind1],
            )
            X_tr = contrast_encoder_transform(X, cache)

            df = DataFrame(X)

            mf = StatsModels.ModelFrame(
                StatsModels.@formula(age ~ (name + height + favnum)),
                df,
                contrasts = Dict(
                    :name => stats_models(3, ind1),
                    :favnum => stats_models(4, ind2),
                ),
            )

            X_tr_mlj = Tables.matrix(X_tr)[:, 1:end-1]
            X_tr_sm = StatsModels.ModelMatrix(mf).m[:, 2:end]

            @test X_tr_mlj ≈ X_tr_sm
        end
    end
end



@testset "MLJ Interface Contrast Encoding" begin
    # functional api
    generic_cache = contrast_encoder_fit(X; ignore = true, ordered_factor = false)
    X_transf = contrast_encoder_transform(X, generic_cache)
    # mlj api
    encoder = ContrastEncoder(ignore = true, ordered_factor = false)
    mach = machine(encoder, X)
    fit!(mach)
    Xnew_transf = MLJBase.transform(mach, X)

    # same output
    @test X_transf == Xnew_transf

    # fitted parameters is correct
    vector_given_value_given_feature = fitted_params(mach).vector_given_value_given_feature
    @test vector_given_value_given_feature == generic_cache.vector_given_value_given_feature

    # Test report
    @test report(mach) == (encoded_features = generic_cache.encoded_features,)
end


@testset "Propagate missing across contrast columns" begin
    colors = ["red", "green", "blue"]
    mixed = (
        color = categorical(["blue", missing, "red", "green"]; levels = reverse(colors)),
        id = [4, 5, 6, 7],
    )
    for observations in (["red", "blue"], ["red", missing, "blue"])
        train = (color = categorical(observations; levels = colors),
                 id = 1:length(observations))
        mach = fit!(machine(ContrastEncoder(mode = :sum), train); verbosity = 0)
        result = MLJBase.transform(mach, mixed)
        @test isequal(result, (color_red = [-1.0, missing, 1.0, 0.0],
                               color_green = [-1.0, missing, 0.0, 1.0], id = mixed.id))
        only_missing = (color = mixed.color[[2]], id = [5])
        missing_result = MLJBase.transform(mach, only_missing)
        @test isequal(missing_result, (color_red = [missing], color_green = [missing],
                                       id = [5]))
        for output in (result, missing_result)
            @test eltype(output.color_red) === Union{Missing, Float64}
            @test eltype(output.color_green) === Union{Missing, Float64}
        end

        empty_result = MLJBase.transform(mach, (color = mixed.color[1:0], id = Int[]))
        @test keys(empty_result) == (:color_red, :color_green, :id)
        @test all(isempty, empty_result)
        @test map(eltype, values(empty_result)) == (Float64, Float64, Int)

        novel = (color = categorical(["red", missing]; levels = ["red", "purple"]),
                 id = [4, 5])
        @test_throws r"novel levels for the column color: .*purple" begin
            MLJBase.transform(mach, novel)
        end
    end

    binary = (flag = categorical(["off", missing, "on"]; levels = ["on", "off"]),)
    encoder = ContrastEncoder(
        mode = :contrast, buildmatrix = (_, k) -> reshape(Float32[1, -1], k, 1),
    )
    mach = fit!(machine(encoder, binary); verbosity = 0)
    complete = MLJBase.transform(mach, (flag = binary.flag[[1, 3]],))
    @test complete == (flag_on = Float32[-1, 1],)
    @test eltype(complete.flag_on) === Float32
    only_missing = Tables.table(reshape(binary.flag[[2]], :, 1); header = [:flag])
    result = Tables.columntable(MLJBase.transform(mach, only_missing))
    @test isequal(result, (flag_on = [missing],))
    @test eltype(result.flag_on) === Union{Missing, Float32}
end

@testset "Test Contrast Encoder Output Types" begin
    X = (
        name   = categorical(["Ben", "John", "Mary", "John"]),
        height = [1.85, 1.67, 1.5, 1.67],
        favnum = categorical([7, 5, 10, 1]),
        age    = [23, 23, 14, 23],
    )

    methods = [:contrast, :dummy, :sum, :backward_diff, :helmert, :hypothesis]
    matrix_func =
        [buildrandomcontrast, nothing, nothing, nothing, nothing, buildrandomhypothesis]

    for (i, method) in enumerate(methods)
        encoder = ContrastEncoder(
            features = [:name, :favnum],
            ignore = false,
            mode = method,
            buildmatrix = matrix_func[i],
        )
        mach = fit!(machine(encoder, X))
        Xnew = MLJBase.transform(mach, X)

        # Test Consistency with Types
        scs = schema(Xnew).scitypes
        ts  = schema(Xnew).types

        # Check scitypes for previously continuos or categorical features
        @test all(scs[1:end-1] .== Continuous)
        @test all(t -> (t <: AbstractFloat) && isconcretetype(t), ts[1:end-1])
        # Check scitypes for previously Count feature
        last_type, last_sctype = ts[end], scs[end]
        @test last_type <: Integer && isconcretetype(last_type)
        @test last_sctype <: Count
    end
end

@testset "Single-level categorical features (k = 1)" begin
    for f in (
        get_dummy_contrast,
        get_sum_contrast,
        get_backward_diff_contrast,
        get_forward_diff_contrast,
        get_helmert_contrast,
    )
        C = f(1)
        @test C isa Matrix{Float64}
        @test size(C) == (1, 0)
    end

    X_nt = (
        a = categorical(["only", "only", "only"]),
        b = [1.0, 2.0, 3.0],
    )
    X_miss = (
        a = categorical(["only", missing, "only"]),
        b = [1.0, 2.0, 3.0],
    )
    X_only = (a = categorical(["only", "only"]),)
    X_df = DataFrame(
        a = categorical(["only", "only", "only"]),
        b = [1.0, 2.0, 3.0],
    )
    X_mixed = (
        single = categorical(["only", "only", "only"]),
        multi = categorical(["x", "y", "z"]),
        num = [10.0, 20.0, 30.0],
    )

    for mode in (:dummy, :sum, :backward_diff, :forward_diff, :helmert)
        mach = fit!(machine(ContrastEncoder(mode = mode), X_nt); verbosity = 0)
        Xt = MLJBase.transform(mach, X_nt)
        @test Xt == (b = [1.0, 2.0, 3.0],)
        @test isempty(fitted_params(mach).vector_given_value_given_feature[:a]["only"])

        mach_miss = fit!(machine(ContrastEncoder(mode = mode), X_miss); verbosity = 0)
        @test MLJBase.transform(mach_miss, X_miss) == (b = [1.0, 2.0, 3.0],)

        mach_only = fit!(machine(ContrastEncoder(mode = mode), X_only); verbosity = 0)
        @test MLJBase.transform(mach_only, X_only) == NamedTuple()

        mach_df = fit!(machine(ContrastEncoder(mode = mode), X_df); verbosity = 0)
        Xt_df = MLJBase.transform(mach_df, X_df)
        @test Xt_df isa DataFrame
        @test names(Xt_df) == ["b"]
        @test Xt_df.b == [1.0, 2.0, 3.0]

        mach_mixed = fit!(machine(ContrastEncoder(mode = mode), X_mixed); verbosity = 0)
        Xt_mixed = MLJBase.transform(mach_mixed, X_mixed)
        @test keys(Xt_mixed) == (:multi_x, :multi_y, :num)
        @test Xt_mixed.num == [10.0, 20.0, 30.0]
    end

    # Vector-valued mode mixing a single-level feature and a multi-level feature
    enc_vec = ContrastEncoder(
        features = [:single, :multi],
        ignore = false,
        mode = [:helmert, :backward_diff],
    )
    mach_vec = fit!(machine(enc_vec, X_mixed); verbosity = 0)
    Xt_vec = MLJBase.transform(mach_vec, X_mixed)
    @test keys(Xt_vec) == (:multi_x, :multi_y, :num)
    @test Xt_vec.num == [10.0, 20.0, 30.0]
end
