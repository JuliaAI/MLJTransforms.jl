@testset "U-Discr" begin
    v = randn(10000)
    t = UnivariateDiscretizer(n_classes=100);
    result, = MLJBase.fit(t, 1, v)
    w = MLJBase.transform(t, result, v)
    bad_values = filter(v - MLJBase.inverse_transform(t, result, w)) do x
        abs(x) > 0.05
    end
    @test length(bad_values)/length(v) < 0.06

    # scalars:
    @test MLJBase.transform(t, result, v[42]) == w[42]
    r =  MLJBase.inverse_transform(t, result, w)[43]
    @test MLJBase.inverse_transform(t, result, w[43]) ≈ r

    # test of permitted abuses of argument:
    @test MLJBase.inverse_transform(t, result, _get(w[43])) ≈ r
    @test MLJBase.inverse_transform(t, result, map(_get, w)) ≈
        MLJBase.inverse_transform(t, result, w)

    # all transformed vectors should have an identical pool (determined in
    # call to fit):
    v2 = v[1:3]
    w2 = MLJBase.transform(t, result, v2)
    @test levels(w2) == levels(w)
end


@testset "UnivariateDiscretizer vector inverse_transform unwraps categorical values" begin
    v = collect(1.0:100.0)
    t = UnivariateDiscretizer(n_classes = 4)
    result, _, _ = MLJBase.fit(t, 0, v)
    w = MLJBase.transform(t, result, [40.0, 90.0])
    expected = MLJBase.inverse_transform(t, result, w)
    @test unwrap.(w) == UInt8[0x02, 0x04]
    @test expected == [result.even_quantiles[2], result.even_quantiles[4]]

    # After droplevels!, pool indices become [1, 2] while bin values remain [2, 4]:
    w_dropped = droplevels!(copy(w))
    @test MLJBase.inverse_transform(t, result, w_dropped) == expected
    @test MLJBase.inverse_transform(t, result, w_dropped) ==
          [MLJBase.inverse_transform(t, result, e) for e in w_dropped]

    # Directly constructed CategoricalVector with a subset of bin integers:
    w_subset = categorical([2, 4]; ordered = true)
    @test MLJBase.inverse_transform(t, result, w_subset) == expected
    @test MLJBase.inverse_transform(t, result, w_subset) ==
          [MLJBase.inverse_transform(t, result, e) for e in w_subset]

    # Reordered levels:
    w_reordered = levels!(copy(w), reverse(levels(w)))
    @test MLJBase.inverse_transform(t, result, w_reordered) == expected
    @test MLJBase.inverse_transform(t, result, w_reordered) ==
          [MLJBase.inverse_transform(t, result, e) for e in w_reordered]

    # Empty CategoricalVector preserves Float64 element type:
    w_empty = w[1:0]
    inv_empty = MLJBase.inverse_transform(t, result, w_empty)
    @test isempty(inv_empty)
    @test inv_empty isa Vector{Float64}

    # Non-integer categorical vector errors consistently with scalar inverse_transform:
    w_str = categorical(["a", "b"])
    @test_throws MethodError MLJBase.inverse_transform(t, result, w_str[1])
    @test_throws MethodError MLJBase.inverse_transform(t, result, w_str)
end

true
