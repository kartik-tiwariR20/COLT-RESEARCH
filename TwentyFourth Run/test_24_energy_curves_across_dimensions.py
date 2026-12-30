# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import csv
    import io
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io, mo


@app.cell
def _(mo):
    mo.md(r"""
    # Test 24 · Exact signal–loss curves across dimensions

    Test 23 found three exact pieces in the five-feature example.
    Here we compute the complete curve on the equal-leverage controls
    in dimensions 2 through 7. Each control uses centered, equally
    spaced signals on the two repeated groups and zero on the singleton.

    For each frame, the notebook checks every allowed support and finds
    every change in the optimal support as signal energy increases.
    All intersections and costs use exact fractions. This run exports
    60 samples and a separate table of exact curve segments.

    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Why the computation covers all weights

    Use an orthonormal feature basis in prediction coordinates.
    A signal shifts the minimum-norm fit on a selected support by
    its projection onto that support's feature row span. The fit's
    change within the span is orthogonal to the missing signal.
    The best excess on a deficient support is therefore
    c + e times dist(v,U)^2 / norm(v)^2, where e is signal energy,
    v is the fixed direction, and c is the exact centered excess.

    The support audit below reconstructs centered fits and checks
    their weighted stationarity with exact fractions. The best
    full-rank ratio is always 14/9 after adding the signal.
    Its excess 5/9 supplies the constant candidate.

    The best excess is the minimum of these affine expressions.
    Their intersections split the energy interval into finitely
    many intervals. Testing an interior point identifies the
    minimizing expression throughout each interval. All endpoints,
    intersections, and costs are rational.
    """)
    return


@app.cell
def _(Fraction):
    def build_example(dimension):
        row_count = dimension + 2
        group_size = row_count // 2
        odd = row_count % 2
        group_mass = (
            Fraction(2 * group_size - 1, 2 * group_size * row_count)
            if odd
            else Fraction(1, row_count)
        )
        masses = (group_mass,) * (2 * group_size)
        signs = (1,) * group_size + (-1,) * group_size
        if odd:
            masses += (Fraction(2, row_count),)
            signs += (0,)
        ones = (1,) * row_count

        def inner(left, right):
            return sum(mass * a * b for mass, a, b in zip(masses, left, right))

        sign_energy = inner(signs, signs)
        assert inner(ones, ones) == 1
        assert inner(ones, signs) == 0

        def project(vector):
            average = inner(ones, vector)
            slope = inner(signs, vector) / sign_energy
            return tuple(value - average - slope * sign for value, sign in zip(vector, signs))

        def indicator(indices):
            chosen = set(indices)
            return tuple(int(index in chosen) for index in range(row_count))

        diagonals = tuple(project(indicator((index,)))[index] for index in range(row_count))
        assert diagonals == (Fraction(dimension, row_count),) * row_count
        return group_size, group_mass, signs, inner, project, indicator

    return (build_example,)



@app.cell
def _(Fraction, build_example, combinations):
    def audit_dimension(dimension):
        row_count = dimension + 2
        group_size, row_mass, signs, inner, project, indicator = build_example(dimension)
        target = (
            Fraction(dimension * (dimension - 1), 6 * (dimension + 1))
            if dimension % 2
            else Fraction(dimension, 4)
        )
        axes = [project(indicator((index,))) for index in range(row_count)]
        ones = (1,) * row_count

        def reject(vector, orthogonal_basis):
            remainder = vector
            for direction in orthogonal_basis:
                coefficient = inner(remainder, direction) / inner(direction, direction)
                remainder = tuple(a - coefficient * b for a, b in zip(remainder, direction))
            return remainder

        support_data = []
        for size in range(1, row_count):
            for selected in combinations(range(row_count), size):
                omitted = tuple(index for index in range(row_count) if index not in selected)
                basis = []
                for index in selected:
                    direction = reject(axes[index], basis)
                    if any(direction):
                        basis.append(direction)
                omitted_signs = {signs[index] for index in omitted}
                if len(omitted_signs) > 1:
                    assert len(basis) == len(selected)
                    fitted_change = (Fraction(0),) * row_count
                    for index, direction in zip(selected, basis):
                        coefficient = (1 - fitted_change[index]) / direction[index]
                        fitted_change = tuple(
                            a + coefficient * b for a, b in zip(fitted_change, direction)
                        )
                    weights = tuple(Fraction(int(index in selected)) for index in range(row_count))
                else:
                    assert len(basis) == len(selected) - 1
                    omitted_sign = signs[omitted[0]]
                    partners = tuple(index for index in selected if signs[index] == omitted_sign)
                    if partners:
                        projected = project(indicator(partners))
                        fitted_change = tuple(value / projected[partners[0]] for value in projected)
                    else:
                        fitted_change = (Fraction(0),) * row_count
                    weights_list = [Fraction(0)] * row_count
                    if omitted_sign == 0:
                        # Selecting both complete groups yields the singleton-omission case.
                        # One group has nonpositive fitted residuals. Its projected
                        # indicator gives a lower bound sufficient for this support.
                        assert not partners and len(basis) == dimension
                        group = tuple(index for index in selected if signs[index] == 1)
                        projected = project(indicator(group))
                        fitted_change = tuple(value / projected[group[0]] for value in projected)
                        assert not any(reject(fitted_change, basis))
                        singleton_lower_bound = inner(fitted_change, fitted_change)
                        assert singleton_lower_bound == Fraction(dimension, 2) > target
                        support_data.append((selected, basis, singleton_lower_bound))
                        continue
                    for index in selected:
                        if index in partners:
                            weights_list[index] = Fraction(1)
                        else:
                            assert 1 - fitted_change[index] > 0
                            weights_list[index] = (
                                Fraction(1 - omitted_sign * signs[index]) / (1 - fitted_change[index])
                            )
                    weights = tuple(weights_list)

                assert not any(reject(fitted_change, basis))
                assert all(weights[index] > 0 for index in selected)
                weighted_residual = tuple(
                    weight * (value - change)
                    for weight, value, change in zip(weights, ones, fitted_change)
                )
                assert not any(project(weighted_residual))
                support_data.append((selected, basis, inner(fitted_change, fitted_change)))

        assert len(support_data) == 2**row_count - 2
        assert min(cost for _, basis, cost in support_data if len(basis) == dimension) == target
        deficient = [(selected, basis, cost) for selected, basis, cost in support_data if len(basis) < dimension]


        pair_cost = (group_size - 2) * row_mass / (1 - Fraction(2 * (group_size - 2), row_count))
        assert pair_cost < target
        checked_pairs = 0
        for selected, basis, cost in deficient:
            omitted = sorted(set(range(row_count)) - set(selected))
            if len(omitted) == 2 and signs[omitted[0]] == signs[omitted[1]]:
                contrast = tuple(Fraction(int(i == omitted[0]) - int(i == omitted[1])) for i in range(row_count))
                assert len(basis) == dimension - 1 and cost == pair_cost
                assert reject(contrast, basis) == contrast
                assert inner(contrast, contrast) == 2 * row_mass
                checked_pairs += 1
        assert checked_pairs == group_size * (group_size - 1)
        return deficient, reject, project, inner, len(support_data), group_size, row_mass, pair_cost, target

    return (audit_dimension,)




@app.cell
def _(Fraction, audit_dimension):
    results = []
    segment_rows = []
    profile_rows = []

    for dimension in range(2, 8):
        deficient, reject, project, inner, support_count, k, mass, _, target = audit_dimension(dimension)
        sequence = tuple(Fraction(2 * i - k + 1, 2) for i in range(k))
        signal = project(sequence * 2 + ((0,) if dimension % 2 else ()))
        signal_norm = inner(signal, signal)
        saturation_energy = (
            Fraction((4 * k**2 - 1) * (k**2 - 1), 90)
            if dimension % 2 else Fraction(k**2 * (k**2 - 1), 12)
        )
        maximum_energy = 2 * saturation_energy
        candidates = {(target, Fraction(0)): "best full-rank selection"}
        for selected, basis, centered in deficient:
            remainder = reject(signal, basis)
            slope = inner(remainder, remainder) / signal_norm
            candidates.setdefault((centered, slope), ";".join(str(i + 1) for i in selected))
        lines = list(candidates)

        def winner(point):
            return min(lines, key=lambda line: (line[0] + point * line[1], line[1]))

        endpoints = {Fraction(0), maximum_energy}
        for index, (intercept, slope) in enumerate(lines):
            for other_intercept, other_slope in lines[index + 1:]:
                if slope != other_slope:
                    crossing = (other_intercept - intercept) / (slope - other_slope)
                    if 0 < crossing < maximum_energy:
                        endpoints.add(crossing)
        ordered = sorted(endpoints)
        segments = []
        for left, right in zip(ordered, ordered[1:]):
            intercept, slope = winner((left + right) / 2)
            if segments and (segments[-1]["intercept"], segments[-1]["slope"]) == (intercept, slope):
                segments[-1]["right"] = right
            else:
                segments.append(dict(left=left, right=right, intercept=intercept, slope=slope))
        assert segments[0]["intercept"] == 0
        assert segments[-1]["slope"] == 0
        assert segments[-1]["intercept"] == target
        assert segments[-1]["left"] == saturation_energy
        for first, second in zip(segments, segments[1:]):
            joint = first["right"]
            assert joint == second["left"]
            assert first["intercept"] + joint * first["slope"] == second["intercept"] + joint * second["slope"]
            assert first["slope"] > second["slope"]

        for segment in segments:
            segment_rows.append(
                {
                    "dimension": dimension,
                    "energy_from": str(segment["left"]),
                    "energy_to": str(segment["right"]),
                    "ratio_intercept": str(1 + segment["intercept"]),
                    "ratio_slope": str(segment["slope"]),
                    "representative_support": candidates[(segment["intercept"], segment["slope"])],
                }
            )
        profile_rows.append(
            {
                "dimension": dimension,
                "supports_checked": support_count,
                "curve_pieces": len(segments),
                "saturation_energy": str(saturation_energy),
                "sharp_ratio": str(1 + target),
            }
        )
        # Ten exact samples per frame, including its saturation point.
        for scale in map(Fraction, ("0", "1/16", "1/8", "1/4", "1/2", "3/4", "99/100", "1", "101/100", "2")):
            point = scale * saturation_energy
            intercept, slope = winner(point)
            ratio = 1 + intercept + slope * point
            assert (ratio < 1 + target) == (scale < 1)
            if dimension == 5:
                expected = min(1 + point / 2, Fraction(7, 6) + point / 8, Fraction(14, 9))
                assert ratio == expected
            results.append(
                {
                    "dimension": dimension,
                    "energy_fraction_of_threshold": str(scale),
                    "signal_energy": str(point),
                    "exact_best_ratio": str(ratio),
                    "representative_support": candidates[(intercept, slope)],
                }
            )
    assert len(results) == 60
    return results, segment_rows, profile_rows


@app.cell
def _(csv, io, mo, results, segment_rows, profile_rows):
    def csv_bytes(rows):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact envelope checks passed

                The six curves contain {len(segment_rows)} pieces in
                total. Every adjacent pair agrees at its boundary.
                Slopes decrease as energy grows, and each curve first
                reaches its sharp ratio at the minimum energy established
                in Tests 19–22.

                These results describe the fixed controls and chosen
                equally spaced signal directions. Optimizing the signal
                direction separately at each energy is a further question.
                """
            ),
            mo.ui.table(profile_rows, selection=None),
            mo.ui.table(segment_rows, selection=None),
            mo.download(
                data=csv_bytes(results),
                filename="test_24_energy_curve_samples.csv",
                mimetype="text/csv",
                label="Download 60 exact samples",
            ),
            mo.download(
                data=csv_bytes(segment_rows),
                filename="test_24_exact_curve_segments.csv",
                mimetype="text/csv",
                label="Download all curve segments",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
