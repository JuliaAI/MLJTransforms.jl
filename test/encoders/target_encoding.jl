using MLJTransforms: compute_label_freq_for_level, compute_label_freqs_for_level,
    compute_target_mean_for_level, compute_shrinkage, compute_m_auto, mix_stats,
    target_encoder_fit, generate_new_feat_names, target_encoder_transform, TargetEncoder

@testset "Test statistic computation" begin
    targets_for_level = [1, 0, 1, 1, 0, 0, 1]
    y_classes = [1, 0]
    @test compute_label_freq_for_level(targets_for_level, y_classes) == 4 / 7

    targets_for_level = [3, 3, 3, 3, 3]
    y_classes = [3, 2]
    @test compute_label_freq_for_level(targets_for_level, y_classes) == 1.0

    targets_for_level = [1, 2, 3, 4, 5]
    @test compute_target_mean_for_level(targets_for_level) == 3.0

    targets_for_level = [1, 2, 2, 3, 3, 3]
    y_classes = [1, 2, 3]
    expected_freqs = [1 / 6, 2 / 6, 3 / 6]
    @test compute_label_freqs_for_level(targets_for_level, y_classes) == expected_freqs
end

@testset "Compute_shrinkage tests" begin
    targets_for_level = [1, 2, 3, 4, 5]

    @test compute_shrinkage(targets_for_level, m = 0) == 1.0
    @test compute_shrinkage(targets_for_level, m = 10) == 5 / 15

    targets_for_level = [10, 20, 30]

    @test compute_shrinkage(targets_for_level, m = 5) == 3 / 8
    @test compute_shrinkage(targets_for_level, m = 3, λ = 0.5) == 0.5
end

@testset "Compute_m_auto tests" begin
    targets_for_level = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_var = 2.0
    @test compute_m_auto("Regression", targets_for_level, y_var = y_var) ≈ 2.5 / 2.0

    targets_for_level = [10.0, 20.0, 30.0, 40.0, 50.0]
    y_var = 100.0
    @test compute_m_auto("Regression", targets_for_level, y_var = y_var) ≈ 250.0 / 100.0

    # Single-row level and zero overall variance should be finite (0.0), not NaN,
    # and preserve the element type of y_var
    @test compute_m_auto("Regression", [7.0], y_var = 2.0) === 0.0
    @test compute_m_auto("Regression", [5.0, 5.0], y_var = 0.0) === 0.0
    @test compute_m_auto("Regression", [7.0f0], y_var = 2.0f0) === 0.0f0
    @test compute_m_auto("Regression", [5.0f0, 5.0f0], y_var = 0.0f0) === 0.0f0

    @test_throws ErrorException compute_m_auto(
        "Classification",
        targets_for_level,
        y_var = y_var,
    )
end

@testset "TargetEncoder m = :auto shrinkage direction and edge cases" begin
    X = (A = categorical(["noisy", "noisy", "noisy", "noisy", "consistent", "consistent", "consistent", "consistent", "single"]),)
    y = [0.0, 10.0, 0.0, 10.0, 4.0, 4.1, 3.9, 4.0, 7.0]

    mach = fit!(machine(TargetEncoder(m = :auto), X, y), verbosity = 0)
    Xt = MLJBase.transform(mach, X)
    @test all(isfinite, Xt.A)
    # Consistent level stays closer to its own mean (4.0) than noisy level (mean 5.0)
    # is shrunk toward global mean (5.0 == 5.0 here, so check with shifted prior)
    y2 = [0.0, 10.0, 0.0, 10.0, 4.0, 4.1, 3.9, 4.0, 20.0]
    mach2 = fit!(machine(TargetEncoder(m = :auto), X, y2), verbosity = 0)
    Xt2 = MLJBase.transform(mach2, X)
    @test all(isfinite, Xt2.A)
    # Consistent level (rows 5:8, mean 4.0) is barely shrunk toward global mean (6.67)
    @test abs(Xt2.A[5] - 4.0) < 0.01
    # Noisy level (rows 1:4, mean 5.0) is shrunk more toward global mean (6.67)
    @test Xt2.A[1] > 5.1
    # Single-row level (row 9) is finite and equals its target
    @test Xt2.A[9] == 20.0

    # Constant target (y_var == 0) produces finite values equal to the constant
    y_const = fill(3.5, length(X.A))
    mach_const = fit!(machine(TargetEncoder(m = :auto), X, y_const), verbosity = 0)
    Xt_const = MLJBase.transform(mach_const, X)
    @test all(==(3.5), Xt_const.A)

    # Float32 target preserves Float32 output element type
    y_f32 = Float32.(y2)
    mach_f32 = fit!(machine(TargetEncoder(m = :auto), X, y_f32), verbosity = 0)
    Xt_f32 = MLJBase.transform(mach_f32, X)
    @test eltype(Xt_f32.A) == Float32
    @test all(isfinite, Xt_f32.A)

    y_const_f32 = fill(3.5f0, length(X.A))
    mach_const_f32 = fit!(machine(TargetEncoder(m = :auto), X, y_const_f32), verbosity = 0)
    Xt_const_f32 = MLJBase.transform(mach_const_f32, X)
    @test eltype(Xt_const_f32.A) == Float32
    @test all(==(3.5f0), Xt_const_f32.A)
end


@testset "Shrinkage is computed separately for each level and column" begin
    # levels/columns of different sizes so that the shrinkage factors differ
    X = (
        A = categorical(["a", "a", "b", "b", "b", "b", "b", "b"]),
        B = categorical(["u", "v", "v", "v", "v", "v", "v", "v"]),
    )
    m = 2
    shrunk(t, prior) = (length(t) / (m + length(t))) * mean(t) +
                       (m / (m + length(t))) * prior

    # regression
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    stats = target_encoder_fit(X, y; m = m)[:y_stat_given_feat_level]
    for col in (:A, :B), level in rawlevels(X[col])
        @test stats[col][level] ≈ shrunk(y[X[col].==level], mean(y))
    end

    # binary classification (frequency of the first class)
    y = categorical([0, 1, 0, 0, 1, 1, 1, 0])
    stats = target_encoder_fit(X, y; m = m)[:y_stat_given_feat_level]
    for col in (:A, :B), level in rawlevels(X[col])
        @test stats[col][level] ≈ shrunk(y[X[col].==level] .== 0, mean(y .== 0))
    end

    # m = :auto is estimated per level as well
    y = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0]
    stats = target_encoder_fit(X[(:A,)], y; m = :auto)[:y_stat_given_feat_level]
    for level in rawlevels(X.A)
        t = y[X.A.==level]
        m_level = compute_m_auto("Regression", t; y_var = std(y)^2)
        λ = length(t) / (m_level + length(t))
        @test stats[:A][level] ≈ λ * mean(t) + (1 - λ) * mean(y)
    end
end

@testset "Levels without training rows are encoded with the prior" begin
    # "c" is in the pool of A but has no rows in the training data
    X = (A = categorical(["a", "a", "b", "b", "c", "c"])[1:4],)
    @test rawlevels(X.A) == ["a", "b", "c"]

    # regression
    y = [1.0, 2.0, 3.0, 4.0]
    for m in (0, 2, :auto, Inf)
        stats = target_encoder_fit(X, y; m = m)[:y_stat_given_feat_level][:A]
        @test stats["c"] == mean(y)
        @test all(isfinite, values(stats))
    end
    stats = target_encoder_fit(X, y; lambda = 0.5)[:y_stat_given_feat_level][:A]
    @test stats["c"] == mean(y)
    @test stats["a"] ≈ 0.5 * 1.5 + 0.5 * mean(y)

    # binary classification (frequency of the first class)
    y = categorical(["yes", "no", "yes", "no"])
    for m in (0, 2, Inf)
        stats = target_encoder_fit(X, y; m = m)[:y_stat_given_feat_level][:A]
        @test stats["c"] == mean(y .== "no")
        @test all(isfinite, values(stats))
    end

    # multiclass classification (frequency of each class)
    y = categorical(["a", "b", "c", "a"])
    for m in (0, 2, Inf)
        stats = target_encoder_fit(X, y; m = m)[:y_stat_given_feat_level][:A]
        @test stats["c"] == [0.5, 0.25, 0.25]
        @test all(v -> all(isfinite, v), values(stats))
    end

    # levels without rows don't share the same prior vector
    X2 = (A = X.A, B = categorical(["u", "u", "u", "u", "v"])[1:4])
    stats = target_encoder_fit(X2, y)[:y_stat_given_feat_level]
    @test stats[:A]["c"] == stats[:B]["v"]
    @test stats[:A]["c"] !== stats[:B]["v"]

    # through a machine trained on a subset of rows
    Xfull = (A = categorical(["a", "a", "b", "b", "c", "c"]), x = collect(1.0:6.0))
    yfull = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    mach = fit!(machine(TargetEncoder(m = 2), Xfull, yfull), rows = 1:4, verbosity = 0)
    Xt = MLJBase.transform(mach, Xfull)
    @test Xt.A ≈ [2.0, 2.0, 3.0, 3.0, 2.5, 2.5]
    @test Xt.x == Xfull.x

    yfull = categorical(["a", "b", "c", "a", "b", "c"])
    mach = fit!(machine(TargetEncoder(), Xfull, yfull), rows = 1:4, verbosity = 0)
    Xt = MLJBase.transform(mach, Xfull)
    @test Xt.A_a ≈ [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    @test Xt.A_b ≈ [0.5, 0.5, 0.0, 0.0, 0.25, 0.25]
    @test Xt.A_c ≈ [0.0, 0.0, 0.5, 0.5, 0.25, 0.25]
end

@testset "Missing values in categorical features" begin
    # A missing feature value belongs to no level, but its target still counts in the
    # prior. "yellow" is in the pool of A but has no training rows.
    X = (
        A = categorical(
            ["red", "green", missing, "blue", "red", "green"];
            levels = ["blue", "green", "red", "yellow"],
        ),
        x = collect(1.0:6.0),
    )
    is_missing = [false, false, true, false, false, false]
    observed(v) = collect(skipmissing(v))

    @testset "regression" begin
        y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        mach = fit!(machine(TargetEncoder(m = 2), X, y), verbosity = 0)
        Xt = MLJBase.transform(mach, X)
        @test keys(Xt) == (:A, :x)
        @test ismissing.(Xt.A) == is_missing
        @test observed(Xt.A) ≈ [3.25, 3.75, 11 / 3, 3.25, 3.75]
        @test Xt.x == X.x
        @test fitted_params(mach).y_statistic_given_feat_level[:A]["yellow"] == mean(y)
    end

    @testset "binary classification" begin
        y = categorical(["no", "yes", "no", "no", "no", "yes"])
        mach = fit!(machine(TargetEncoder(m = 1), X, y), verbosity = 0)
        Xt = MLJBase.transform(mach, X)
        @test keys(Xt) == (:A, :x)
        @test ismissing.(Xt.A) == is_missing
        @test observed(Xt.A) ≈ [8 / 9, 2 / 9, 5 / 6, 8 / 9, 2 / 9]
        @test Xt.x == X.x
        @test fitted_params(mach).y_statistic_given_feat_level[:A]["yellow"] ≈ 4 / 6
    end

    @testset "multiclass classification" begin
        y = categorical(["a", "b", "c", "a", "b", "c"])
        mach = fit!(machine(TargetEncoder(m = 1), X, y), verbosity = 0)
        Xt = MLJBase.transform(mach, X)
        @test keys(Xt) == (:A_a, :A_b, :A_c, :x)
        for col in (:A_a, :A_b, :A_c)
            @test ismissing.(Xt[col]) == is_missing
        end
        @test observed(Xt.A_a) ≈ [4 / 9, 1 / 9, 2 / 3, 4 / 9, 1 / 9]
        @test observed(Xt.A_b) ≈ [4 / 9, 4 / 9, 1 / 6, 4 / 9, 4 / 9]
        @test observed(Xt.A_c) ≈ [1 / 9, 4 / 9, 1 / 6, 1 / 9, 4 / 9]
        @test Xt.x == X.x
        @test fitted_params(mach).y_statistic_given_feat_level[:A]["yellow"] ≈
            fill(1 / 3, 3)
    end
end

@testset "Fit for binary classification dataset" begin
    # Test consistency of output
    results = []
    for (X, y) in classification_forms
        y_stat_given_feat_level =
            target_encoder_fit(X, y; ignore = true, ordered_factor = false)[:y_stat_given_feat_level]
        push!(results, y_stat_given_feat_level)
    end

    @test all(x -> x == results[1], results)

    # Test correctness of output
    X, y = classification_forms[1]
    n = length(y)

    A_col, C_col, D_col, F_col = selectcols(X, [1, 3, 4, 6])
    true_output = Dict{Symbol, Dict{Any, AbstractFloat}}(
        :F => Dict(
            "m" => sum(y[F_col.=="m"] .== 0) / length(y[F_col.=="m"]),
            "l" => sum(y[F_col.=="l"] .== 0) / length(y[F_col.=="l"]),
            "s" => sum(y[F_col.=="s"] .== 0) / length(y[F_col.=="s"]),
        ),
        :A => Dict(
            "g" => sum(y[A_col.=="g"] .== 0) / length(y[A_col.=="g"]),
            "b" => sum(y[A_col.=="b"] .== 0) / length(y[A_col.=="b"]),
            "r" => sum(y[A_col.=="r"] .== 0) / length(y[A_col.=="r"]),
        ),
        :D => Dict(
            false => sum(y[D_col.==false] .== 0) / length(y[D_col.==false]),
            true => sum(y[D_col.==true] .== 0) / length(y[D_col.==true]),
        ),
        :C => Dict(
            "f" => sum(y[C_col.=="f"] .== 0) / length(y[C_col.=="f"]),
            "m" => sum(y[C_col.=="m"] .== 0) / length(y[C_col.=="m"]),
        ),
    )
    @test results[1] == true_output

    # Test mixing works in the edge case
    P̂ = length(y[y.==0]) / length(y)

    y_stat_given_feat_level =
        target_encoder_fit(X, y; ignore = true, ordered_factor = false, m = Inf)[:y_stat_given_feat_level]

    true_output = Dict{Symbol, Dict{Any, AbstractFloat}}(
        :F => Dict("m" => P̂, "l" => P̂, "s" => P̂),
        :A => Dict("g" => P̂, "b" => P̂, "r" => P̂),
        :D => Dict(false => P̂, true => P̂),
        :C => Dict("f" => P̂, "m" => P̂),
    )
    @test y_stat_given_feat_level == true_output

end


@testset "Fit for regression dataset" begin
    # Test output consistency
    results = []
    for (X, y) in regression_forms
        y_stat_given_feat_level =
            target_encoder_fit(X, y; ignore = true, ordered_factor = false)[:y_stat_given_feat_level]
        push!(results, y_stat_given_feat_level)
    end

    @test all(x -> x == results[1], results)

    # Test output corretness
    X, y = regression_forms[1]
    n = length(y)
    μ̂ = mean(y)

    A_col, C_col, D_col, F_col = selectcols(X, [1, 3, 4, 6])
    true_output = Dict{Symbol, Dict{Any, AbstractFloat}}(
        :F => Dict(
            "m" => mean(y[F_col.=="m"]),
            "l" => mean(y[F_col.=="l"]),
            "s" => mean(y[F_col.=="s"]),
        ),
        :A => Dict(
            "g" => mean(y[A_col.=="g"]),
            "b" => mean(y[A_col.=="b"]),
            "r" => mean(y[A_col.=="r"]),
        ),
        :D => Dict(
            false => mean(y[D_col.==false]),
            true => mean(y[D_col.==true]),
        ),
        :C => Dict(
            "f" => mean(y[C_col.=="f"]),
            "m" => mean(y[C_col.=="m"]),
        ),
    )
    @test results[1] == true_output

    # Test mixing in the edge case
    y_stat_given_feat_level =
        target_encoder_fit(X, y; ignore = true, ordered_factor = false, m = Inf)[:y_stat_given_feat_level]

    true_output = Dict{Symbol, Dict{Any, AbstractFloat}}(
        :F => Dict("m" => μ̂, "l" => μ̂, "s" => μ̂),
        :A => Dict("g" => μ̂, "b" => μ̂, "r" => μ̂),
        :D => Dict(false => μ̂, true => μ̂),
        :C => Dict("f" => μ̂, "m" => μ̂),
    )
    @test y_stat_given_feat_level == true_output
end

@testset "Fit for multiclassification dataset" begin

    # Test output consistency
    results = []
    for (X, y) in multiclassification_forms
        y_stat_given_feat_level =
            target_encoder_fit(X, y; ignore = true, ordered_factor = false)[:y_stat_given_feat_level]
        push!(results, y_stat_given_feat_level)
    end

    @test all(x -> x == results[1], results)

    # Test output corretness
    X, y = multiclassification_forms[1]
    y_classes = classes(y)
    n = length(y)

    A_col, C_col, D_col, F_col = selectcols(X, [1, 3, 4, 6])
    true_output = Dict{Symbol, Dict{Any, AbstractVector{AbstractFloat}}}(
        :F => Dict(
            "m" =>
                [sum(y[F_col.=="m"] .== l) for l in y_classes] ./ length(y[F_col.=="m"]),
            "l" =>
                [sum(y[F_col.=="l"] .== l) for l in y_classes] ./ length(y[F_col.=="l"]),
            "s" =>
                [sum(y[F_col.=="s"] .== l) for l in y_classes] ./ length(y[F_col.=="s"]),
        ),
        :A => Dict(
            "g" =>
                [sum(y[A_col.=="g"] .== l) for l in y_classes] ./ length(y[A_col.=="g"]),
            "b" =>
                [sum(y[A_col.=="b"] .== l) for l in y_classes] ./ length(y[A_col.=="b"]),
            "r" =>
                [sum(y[A_col.=="r"] .== l) for l in y_classes] ./ length(y[A_col.=="r"]),
        ),
        :D => Dict(
            false =>
                [sum(y[D_col.==false] .== l) for l in y_classes] ./
                length(y[D_col.==false]),
            true =>
                [sum(y[D_col.==true] .== l) for l in y_classes] ./ length(y[D_col.==true]),
        ),
        :C => Dict(
            "f" =>
                [sum(y[C_col.=="f"] .== l) for l in y_classes] ./ length(y[C_col.=="f"]),
            "m" =>
                [sum(y[C_col.=="m"] .== l) for l in y_classes] ./ length(y[C_col.=="m"]),
        ),
    )
    @test results[1] == true_output

    # Text mixing in the edge case
    P̂ = [length(y[y.==l]) / length(y) for l in y_classes]
    y_stat_given_feat_level =
        target_encoder_fit(X, y; ignore = true, ordered_factor = false, m = Inf)[:y_stat_given_feat_level]

    true_output = Dict{Symbol, Dict{Any, AbstractVector{AbstractFloat}}}(
        :F => Dict("m" => P̂, "l" => P̂, "s" => P̂),
        :A => Dict("g" => P̂, "b" => P̂, "r" => P̂),
        :D => Dict(false => P̂, true => P̂),
        :C => Dict("f" => P̂, "m" => P̂),
    )
    @test y_stat_given_feat_level == true_output
end


@testset "Test binary classification target encoding transforms" begin
    X, y = classification_forms[1]
    cache =
        target_encoder_fit(X, y; ignore = true, ordered_factor = false)
    X_tr = target_encoder_transform(X, cache)

    enc = (col, level) -> cache.y_stat_given_feat_level[col][level]

    target = (
        A = [enc(:A, X[:A][i]) for i in 1:10],
        B = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        C = [enc(:C, X[:C][i]) for i in 1:10],
        D = [enc(:D, X[:D][i]) for i in 1:10],
        E = [1, 2, 3, 4, 5, 6, 6, 3, 2, 1],
        F = [enc(:F, X[:F][i]) for i in 1:10],
    )
    @test X_tr == target
end

@testset "Test preserving output type" begin
    X, y = classification_forms[4]
    cache =
        target_encoder_fit(X, y; ignore = true, ordered_factor = false)
    X_tr = target_encoder_transform(X, cache)

    @test typeof(X_tr) == typeof(X)
end



@testset "Test regression target encoding transforms" begin
    X, y = regression_forms[1]
    cache =
        target_encoder_fit(X, y)
    X_tr = target_encoder_transform(X, cache)

    enc = (col, level) -> cache.y_stat_given_feat_level[col][level]

    target = (
        A = [enc(:A, X[:A][i]) for i in 1:10],
        B = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        C = [enc(:C, X[:C][i]) for i in 1:10],
        D = [enc(:D, X[:D][i]) for i in 1:10],
        E = [1, 2, 3, 4, 5, 6, 6, 3, 2, 1],
        F = [enc(:F, X[:F][i]) for i in 1:10],
    )
    @test X_tr == target
end

@testset "Test multiclassification target encoding transforms" begin
    X, y = multiclassification_forms[1]
    cache =
        target_encoder_fit(X, y)
    X_tr = target_encoder_transform(X, cache)

    enc = (col, level) -> cache.y_stat_given_feat_level[col][level]
    target = (
        A_0 = [enc(:A, X[:A][i])[1] for i in 1:10],
        A_1 = [enc(:A, X[:A][i])[2] for i in 1:10],
        A_2 = [enc(:A, X[:A][i])[3] for i in 1:10],
        B = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        C_0 = [enc(:C, X[:C][i])[1] for i in 1:10],
        C_1 = [enc(:C, X[:C][i])[2] for i in 1:10],
        C_2 = [enc(:C, X[:C][i])[3] for i in 1:10],
        D_0 = [enc(:D, X[:D][i])[1] for i in 1:10],
        D_1 = [enc(:D, X[:D][i])[2] for i in 1:10],
        D_2 = [enc(:D, X[:D][i])[3] for i in 1:10],
        E = [1, 2, 3, 4, 5, 6, 6, 3, 2, 1],
        F_0 = [enc(:F, X[:F][i])[1] for i in 1:10],
        F_1 = [enc(:F, X[:F][i])[2] for i in 1:10],
        F_2 = [enc(:F, X[:F][i])[3] for i in 1:10],
    )
    for col in keys(target)
        @test all(X_tr[col] .== target[col])
    end
end


@testset "mlj-interface" begin
    X1, y1 = classification_forms[1]
    X2, y2 = regression_forms[1]
    X3, y3 = multiclassification_forms[1]
    Xys = vcat(classification_forms, regression_forms, multiclassification_forms)
    for (X, y) in Xys
        # functional api
        generic_cache = target_encoder_fit(
            X,
            y;
            ignore = true,
            ordered_factor = false,
            lambda = 0.5,
            m = 1,
        )
        X_transf = target_encoder_transform(X, generic_cache)
        # mlj api
        encoder =
            TargetEncoder(ignore = true, ordered_factor = false, lambda = 0.5, m = 1.0)
        mach = machine(encoder, X, y)
        fit!(mach)
        Xnew_transf = MLJBase.transform(mach, X)

        # same output
        @test X_transf == Xnew_transf

        # fitted parameters is correct
        fitresult = fitted_params(mach)
        @test fitresult.y_statistic_given_feat_level ==
              generic_cache.y_stat_given_feat_level
        @test fitresult.task == generic_cache.task

        # Test invalid `m`
        invalid_m = -5
        @test_throws MLJTransforms.NON_NEGATIVE_m(invalid_m) begin
            t = TargetEncoder(
                ignore = true,
                ordered_factor = false,
                lambda = 0.5,
                m = invalid_m,
            )
        end

        # Test invalid `lambda` (value > 1)
        invalid_lambda = 1.1
        @test_throws MLJTransforms.INVALID_lambda(invalid_lambda) begin
            t = TargetEncoder(
                ignore = true,
                ordered_factor = false,
                lambda = invalid_lambda,
                m = 1,
            )
        end

        # Test report
        @test report(mach) == (encoded_features = generic_cache.encoded_features,)
    end
end



@testset "Test Target Encoding Types" begin
    # Define categorical features
    A = ["g", "b", "g", "r", "r"]
    B = [1.0, 2.0, 3.0, 4.0, 5.0]
    C = ["f", "f", "f", "m", "f"]
    D = [true, false, true, false, true]
    E = [1, 2, 3, 4, 5]

    # Define the target variable
    y = ["c1", "c2", "c3", "c1", "c2"]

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

    encoder = TargetEncoder(ordered_factor = false, lambda = 1.0, m = 0)
    mach = fit!(machine(encoder, X, y))
    Xnew = MLJBase.transform(mach, X)

    scs = schema(Xnew).scitypes
    ts  = schema(Xnew).types
    # Check scitypes for previously continuos or categorical features
    @test all(scs[1:end-1] .== Continuous)
    @test all(t -> (t <: AbstractFloat) && isconcretetype(t), ts[1:end-1])
    @test scs[end] === schema(X).scitypes[end]
    @test ts[end] == schema(X).types[end]
end
