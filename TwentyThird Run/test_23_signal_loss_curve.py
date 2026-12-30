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
    # Test 23 · Exact loss curve as signal energy increases

    Keep the five-feature equal-leverage frame and its balanced
    residual fixed. Add a centered, equally spaced signal on both
    triples, with zero signal on the singleton.

    Test 18 gave the minimum energy threshold 28/9. Here we calculate
    the best loss ratio at **every energy between 0 and 4**, by finding
    the exact lower envelope of all support costs. We also export
    60 exact samples, including the threshold.

    Run on molab CPU. No input files are needed. The curve concerns
    this fixed family of labels and this fixed feature representation.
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
    deficient, reject, project, inner, support_count, *_ = audit_dimension(5)
    signal = project((-1, 0, 1, -1, 0, 1, 0))
    energy = inner(signal, signal)
    candidates = {(Fraction(5, 9), Fraction(0)): "best full-rank selection"}
    for selected, basis, centered in deficient:
        remainder = reject(signal, basis)
        slope = inner(remainder, remainder) / energy
        candidates.setdefault((centered, slope), ";".join(str(i + 1) for i in selected))
    lines = list(candidates)

    def winner(point):
        return min(lines, key=lambda line: (line[0] + point * line[1], line[1]))

    endpoints = {Fraction(0), Fraction(4)}
    for index, (intercept, slope) in enumerate(lines):
        for other_intercept, other_slope in lines[index + 1:]:
            if slope != other_slope:
                crossing = (other_intercept - intercept) / (slope - other_slope)
                if 0 < crossing < 4:
                    endpoints.add(crossing)
    ordered = sorted(endpoints)
    segments = []
    for left, right in zip(ordered, ordered[1:]):
        intercept, slope = winner((left + right) / 2)
        if segments and (segments[-1]["intercept"], segments[-1]["slope"]) == (intercept, slope):
            segments[-1]["right"] = right
        else:
            segments.append(dict(left=left, right=right, intercept=intercept, slope=slope))
    segment_rows = [
        {
            "energy_from": str(row["left"]),
            "energy_to": str(row["right"]),
            "ratio_intercept": str(1 + row["intercept"]),
            "ratio_slope": str(row["slope"]),
            "representative_support": candidates[(row["intercept"], row["slope"])],
        }
        for row in segments
    ]
    sample_points = sorted({Fraction(4 * i, 58) for i in range(59)} | {Fraction(28, 9)})
    assert len(sample_points) == 60
    results = []
    for point in sample_points:
        intercept, slope = winner(point)
        ratio = 1 + intercept + slope * point
        results.append(
            {
                "signal_energy": str(point),
                "exact_best_ratio": str(ratio),
                "ratio_decimal": float(ratio),
                "active_support": candidates[(intercept, slope)],
                "active_excess_intercept": str(intercept),
                "active_energy_slope": str(slope),
            }
        )
        assert ratio <= Fraction(14, 9)
        assert (ratio < Fraction(14, 9)) == (point < Fraction(28, 9))
    assert results[0]["exact_best_ratio"] == "1"
    return results, segment_rows, support_count


@app.cell
def _(csv, io, mo, results, segment_rows, support_count):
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
                ## Exact envelope verified

                Checked all {support_count} allowed supports. The energy
                interval has **{len(segment_rows)} active pieces**. The ratio
                starts at 1 and first reaches 14/9 at energy 28/9.
                The table gives the exact formula on each interval:
                ratio = intercept + slope times energy.
                """
            ),
            mo.ui.table(segment_rows, selection=None),
            mo.download(
                data=csv_bytes(results),
                filename="test_23_signal_loss_curve.csv",
                mimetype="text/csv",
                label="Download 60 exact samples",
            ),
            mo.download(
                data=csv_bytes(segment_rows),
                filename="test_23_exact_segments.csv",
                mimetype="text/csv",
                label="Download exact curve segments",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
