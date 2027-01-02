@testset "TimeTypeToContinuous" begin
    let dt = [Date(2018, 6, 15) + Day(i) for i=0:10],
        transformer = UnivariateTimeTypeToContinuous(; step=Day(1))
        fr, _, _ = MLJBase.fit(transformer, 1, dt)
        @test fr == (Date(2018, 6, 15), Day(1))
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        @test all(dt_continuous .== Float64.(0:10))
    end

    let dt = [Date(2018, 6, 15) + Day(i) for i=0:10],
        transformer = UnivariateTimeTypeToContinuous()
        fr, _, _ = @test_logs(
            (:warn, r"Cannot add `TimePeriod` `step`"),
            MLJBase.fit(transformer, 1, dt)
        )
        fr, _, _ = @test_logs (:warn, r"C") MLJBase.fit(transformer, 1, dt)
        @test fr == (Date(2018, 6, 15), Day(1))
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        @test all(dt_continuous .== Float64.(0:10))
    end

    let dt = [Time(0, 0, 0) + Hour(i) for i=0:3:30],
        transformer = UnivariateTimeTypeToContinuous(;
            step = Hour(1),
            zero_time = Time(7, 0, 0),
        )
        fr, _, _ = MLJBase.fit(transformer, 1, dt)
        @test fr == (Time(7, 0, 0), Hour(1))
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        ex = collect(0:3:30) .% 24 .- 7.0
        diff = map(dt_continuous .- ex) do d
            mod(d, 24.0)
        end
        @test all(diff .≈ 0.0)
    end

    let dt = [Time(0, 0, 0) + Hour(i) for i=0:3:30],
        transformer = UnivariateTimeTypeToContinuous()
        fr, _, _ = MLJBase.fit(transformer, 1, dt)
        @test fr == (Time(0, 0, 0), Hour(24))
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        ex = collect(0:3:30) .% 24 ./ 24
        diff = map(dt_continuous .- ex) do d
            mod(d, 1.0)
        end
        @test all(diff .≈ 0.0)
    end

    # test log messages
    let dt = [DateTime(2018, 6, 15) + Day(i) for i=0:10],
        step=Hour(1),
        zero_time=Date(2018, 6, 15),
        transformer = @test_logs(
            (:warn, "Cannot add `TimePeriod` `step` to `Date` `zero_time`. Converting `zero_time` to `DateTime`."),
            UnivariateTimeTypeToContinuous(;
                step=step,
                zero_time=zero_time,
            )
        )
        fr, _, _ = MLJBase.fit(transformer, 1, dt)

        @test fr == (zero_time, step)
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        @test all(dt_continuous .== Float64.(0:10).*24)
    end

    let dt = [Time(0, 0, 0) + Hour(i) for i=0:3:30],
        zero_time=Time(0, 0, 0),
        step=Day(1),
        transformer = @test_logs(
            (:warn, "Cannot add `DatePeriod` `step` to `Time` `zero_time`. Converting `step` to `Hour`."),
            UnivariateTimeTypeToContinuous(;
                step=step,
                zero_time=zero_time,
            )
        )
        fr, _, _ = MLJBase.fit(transformer, 1, dt)

        @test fr == (zero_time, convert(Hour, step))
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        ex = Float64.((0:3:30) .% 24)./24
        diff = map(dt_continuous .- ex) do d
            mod(d, 1.0)
        end
        @test all(diff .≈ 0.0)
    end

    let dt = [DateTime(2018, 6, 15) + Day(i) for i=0:10],
        step=Day(1),
        zero_time=Date(2018, 6, 15),
        transformer = UnivariateTimeTypeToContinuous(;
            step=step,
            zero_time=zero_time,
        )
        fr, _, _ = @test_logs(
            (:warn, r"`Date"),
            MLJBase.fit(transformer, 1, dt)
        )

        @test fr == (zero_time, step)
        dt_continuous = MLJBase.transform(transformer, fr, dt)
        @test all(dt_continuous .== Float64.(0:10))
    end
end

@testset "https://github.com/JuliaAI/MLJTransforms.jl/issues/101" begin
    fitt(model, X) = (m = MLJBase.machine(model, X); MLJBase.fit!(m, verbosity=0); m)

    X1 = [Time(9),  Time(10), Time(15)]
    X2 = [Time(13), Time(14), Time(19)]

    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(), X1), X1) ≈
        [0.0, 1/24, 6/24]
    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(), X2), X2) ≈
        [0.0, 1/24, 6/24]
    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(step=Hour(13)), X2), X2) ≈
        [0.0, 1/13, 6/13]
    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(step=Hour(36)), X2), X2) ≈
        [0.0, 1/36, 6/36]
    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(step=Hour(1)), X2), X2) ≈
        [0.0, 1.0, 6.0]
end

@testset "zero_time converted to the data type stays compatible with step" begin
    fitt(model, X) = (m = MLJBase.machine(model, X); MLJBase.fit!(m, verbosity=0); m)
    fitresult(model, X) = MLJBase.fit(model, 0, X)[1]

    # Date data with a DateTime zero time: fit converts the zero time to a
    # Date, and a whole-day TimePeriod step is converted to Days, as when
    # the zero time is given as a Date.
    X = [Date(2020, 1, 1), Date(2020, 1, 3), Date(2020, 1, 6)]
    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2020, 1, 1))
    @test fitresult(model, X) == (Date(2020, 1, 1), Day(1))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 2.0, 5.0]
    @test MLJBase.transform(fitt(model, X), X) ==
        MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(zero_time=Date(2020, 1, 1)), X), X)

    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2020, 1, 1), step=Hour(48))
    @test fitresult(model, X) == (Date(2020, 1, 1), Day(2))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 1.0, 2.5]

    # a zero time with a time of day is converted to its date
    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2019, 12, 31, 12), step=Hour(48))
    @test fitresult(model, X) == (Date(2019, 12, 31), Day(2))
    @test MLJBase.transform(fitt(model, X), X) == [0.5, 1.5, 3.0]

    # a DatePeriod step needs no adjustment
    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2020, 1, 1), step=Day(1))
    @test fitresult(model, X) == (Date(2020, 1, 1), Day(1))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 2.0, 5.0]

    # a step that is not a whole number of days promotes the zero time to a
    # DateTime, as when the zero time is given as a Date
    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2020, 1, 1), step=Hour(12))
    @test fitresult(model, X) == (DateTime(2020, 1, 1), Hour(12))
    @test fitresult(model, X) ==
        fitresult(UnivariateTimeTypeToContinuous(zero_time=Date(2020, 1, 1), step=Hour(12)), X)

    # other conversions of zero_time are unchanged
    Xt = [Time(1), Time(2), Time(3)]
    @test fitresult(UnivariateTimeTypeToContinuous(zero_time=DateTime(2020, 1, 1)), Xt) ==
        (Time(0), Hour(24))
    Xdt = [DateTime(2020, 1, 1), DateTime(2020, 1, 3, 12), DateTime(2020, 1, 6)]
    @test fitresult(UnivariateTimeTypeToContinuous(zero_time=Date(2020, 1, 1)), Xdt) ==
        (DateTime(2020, 1, 1), Day(1))
    @test MLJBase.transform(fitt(UnivariateTimeTypeToContinuous(zero_time=Date(2020, 1, 1)), Xdt), Xdt) ==
        [0.0, 2.5, 5.0]
end

@testset "Date input with a DateTime zero time from a sub-day step" begin
    fitt(model, X) = (m = MLJBase.machine(model, X); MLJBase.fit!(m, verbosity=0); m)
    fitresult(model, X) = MLJBase.fit(model, 0, X)[1]

    X = [Date(2020, 1, 1), Date(2020, 1, 2), Date(2020, 1, 3)]
    Xdt = DateTime.(X)

    # zero time not given: fit promotes the earliest Date to a DateTime
    model = UnivariateTimeTypeToContinuous(step=Hour(12))
    @test fitresult(model, X) == (DateTime(2020, 1, 1), Hour(12))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 2.0, 4.0]
    @test MLJBase.transform(fitt(model, X), X) ==
        MLJBase.transform(fitt(model, Xdt), Xdt)

    model = UnivariateTimeTypeToContinuous(step=Hour(6))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 4.0, 8.0]

    model = UnivariateTimeTypeToContinuous(step=Hour(1))
    @test fitresult(model, X) == (DateTime(2020, 1, 1), Hour(1))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 24.0, 48.0]

    # a Date zero time given by the user
    model = UnivariateTimeTypeToContinuous(zero_time=Date(2019, 12, 31), step=Hour(12))
    @test fitresult(model, X) == (DateTime(2019, 12, 31), Hour(12))
    @test MLJBase.transform(fitt(model, X), X) == [2.0, 4.0, 6.0]

    # a DateTime zero time, converted to a Date and then promoted again (#146, #147)
    model = UnivariateTimeTypeToContinuous(zero_time=DateTime(2019, 12, 31), step=Hour(12))
    @test fitresult(model, X) == (DateTime(2019, 12, 31), Hour(12))
    @test MLJBase.transform(fitt(model, X), X) == [2.0, 4.0, 6.0]

    # new Date data, including dates before the zero time, and a view
    model = UnivariateTimeTypeToContinuous(step=Hour(12))
    mach = fitt(model, X)
    new = [Date(2019, 12, 31), Date(2020, 1, 4)]
    @test MLJBase.transform(mach, new) == [-2.0, 6.0]
    @test MLJBase.transform(mach, @view X[2:3]) == [2.0, 4.0]
    @test MLJBase.transform(mach, Date[]) == Float64[]

    # whole-day steps keep a Date zero time and are unchanged
    model = UnivariateTimeTypeToContinuous(step=Day(1))
    @test fitresult(model, X) == (Date(2020, 1, 1), Day(1))
    @test MLJBase.transform(fitt(model, X), X) == [0.0, 1.0, 2.0]

    # genuinely mismatched types still raise
    # DateTime input matching the DateTime zero time still works as before
    @test MLJBase.transform(mach, Xdt) == [0.0, 2.0, 4.0]
    @test_throws ArgumentError MLJBase.transform(mach, [Time(1), Time(2)])
    mach_date = fitt(UnivariateTimeTypeToContinuous(step=Day(1)), X)
    @test_throws ArgumentError MLJBase.transform(mach_date, Xdt)
    Xt = [Time(1), Time(2), Time(3)]
    mach_time = fitt(UnivariateTimeTypeToContinuous(step=Hour(1)), Xt)
    @test_throws ArgumentError MLJBase.transform(mach_time, X)
end

import Dates

@testset "DateTime input with Microsecond and Nanosecond steps" begin
    start = DateTime(2024, 1, 1)
    X = [start - Dates.Millisecond(3),
         start,
         start + Dates.Millisecond(3),
         start + Dates.Second(1)]
    offsets_ms = [-3.0, 0.0, 3.0, 1000.0]

    steps = (
        (Dates.Microsecond(2000), 2.0),
        (Dates.Microsecond(1500), 1.5),
        (Dates.Microsecond(500), 0.5),
        (Dates.Microsecond(1), 0.001),
        (Dates.Microsecond(-1500), -1.5),
        (Dates.Nanosecond(2_000_000), 2.0),
        (Dates.Nanosecond(1_250_000), 1.25),
        (Dates.Nanosecond(1), 0.000001),
        (Dates.Nanosecond(-500_000), -0.5),
        # Large steps must not overflow when converting units.
        (Dates.Microsecond(10^13), 1.0e10),
    )
    for (step, ms) in steps
        model = UnivariateTimeTypeToContinuous(zero_time=start, step=step)
        fr, _, _ = MLJBase.fit(model, 0, X)
        @test fr == (start, step)
        result = MLJBase.transform(model, fr, X)
        @test result isa Vector{Float64}
        @test result ≈ offsets_ms ./ ms
    end

    # Date input fitted with a sub-day step stores a DateTime zero time.
    dates = [Date(2024, 1, 1), Date(2024, 1, 2)]
    model = UnivariateTimeTypeToContinuous(step=Dates.Microsecond(1_500_000_000))
    fr, _, _ = @test_logs (:warn, r"Cannot add `TimePeriod` `step`") MLJBase.fit(model, 0, dates)
    @test fr == (start, Dates.Microsecond(1_500_000_000))
    @test MLJBase.transform(model, fr, dates) ≈ [0.0, 86400.0 / 1500.0]

    # Existing behavior for Time input and coarser steps is unchanged.
    times = [Time(0), Time(0, 0, 0, 1)]
    model = UnivariateTimeTypeToContinuous(step=Dates.Microsecond(500))
    @test MLJBase.transform(model, MLJBase.fit(model, 0, times)[1], times) == [0.0, 2.0]

    for (step, expected) in (
        (Dates.Millisecond(1), offsets_ms),
        (Dates.Second(1), offsets_ms ./ 1000),
    )
        model = UnivariateTimeTypeToContinuous(zero_time=start, step=step)
        @test MLJBase.transform(model, MLJBase.fit(model, 0, X)[1], X) == expected
    end
    months = [DateTime(2024, 1, 1), DateTime(2024, 1, 16), DateTime(2024, 2, 1)]
    model = UnivariateTimeTypeToContinuous(step=Dates.Month(1))
    @test MLJBase.transform(model, MLJBase.fit(model, 0, months)[1], months) == [0.0, 15/31, 1.0]
end
