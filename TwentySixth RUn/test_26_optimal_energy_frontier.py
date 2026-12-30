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
    import random
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io, mo, random


@app.cell
def _(mo):
    mo.md(r"""
    ## An upper bound for every signal direction

    Work in the weighted prediction coordinates of Test 18. Each
    triple row has mass m=5/42; the singleton has mass 2/7.
    Let v be any signal in the five-dimensional feature space and
    let e be its squared norm. Let A and B be its within-triple
    contrast energies: m times the sum of squared deviations from
    the mean in each triple. Then A+B is at most e.

    **Bound 1.** Keep one entire triple and the singleton. The centered
    labels admit an exact fit on that support. Its missing feature
    directions are precisely the within-triple contrasts of the other
    triple. The best excess is therefore B. Interchange the two triples
    to obtain excess A. Taking the better fit gives
    min(A,B) <= e/2. The exact support audit below verifies the centered
    fits and the feature spans.

    **Bound 2.** Omit a pair from a triple and keep the other five rows.
    The centered excess is exactly 1/6 and the missing feature direction
    is the contrast of that pair. Its signal cost is m(v_i-v_j)^2/2.
    If three numbers have adjacent gaps a,b >= 0, their squared
    deviations sum to (a²+b²+(a+b)²)/3 >= 2 min(a,b)².
    The cheapest omitted pair therefore costs at most one quarter
    of that triple's contrast energy. Choosing the cheaper triple
    gives excess at most 1/6+min(A,B)/4 <= 1/6+e/8.

    **Bound 3.** A full-rank six-row fit attains ratio 14/9 on
    this balanced residual. Adding a signal in the feature space
    shifts that fit and the full-data optimum equally, so its
    excess stays 5/9. Taking the best of the three rules gives R(e).

    ## A matching direction at every energy

    Use centered, equally spaced signals in both triples, and zero
    at the singleton. Test 23's exact support audit gives the lower
    envelope 1+e/2, 7/6+e/8, and 14/9. Its constant part remains
    valid for all e above 28/9 because every other support cost
    has a nonnegative slope. Thus this direction attains the
    upper bound for every nonnegative energy.

    The breakpoints are e=4/9 and e=28/9. The first changes the
    active deficient support. The second is where the sharp
    full-rank fit becomes optimal.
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
def _(Fraction, audit_dimension, random):
    supports, reject, project, inner, support_count, *_ = audit_dimension(5)
    target = Fraction(5, 9)
    energies = tuple(map(Fraction, ("1/9", "4/9", "1", "2", "3", "28/9")))
    rng = random.Random(2505)
    raw_directions = [
        ("equal spacing", (-1, 0, 1, -1, 0, 1, 0)),
        ("opposite order", (-1, 0, 1, 1, 0, -1, 0)),
        ("unequal group scales", (-1, 0, 1, -2, 0, 2, 0)),
        ("singleton signal", (-1, 0, 1, -1, 0, 1, 2)),
    ]
    for index in range(28):
        gaps = [rng.randint(1, 12) for _ in range(4)]
        raw_directions.append(
            (f"unequal spacing {index + 1}",
             (0, gaps[0], gaps[0]+gaps[1], 0, gaps[2], gaps[2]+gaps[3], rng.randint(-8, 8)))
        )
    while len(raw_directions) < 60:
        raw_directions.append(
            (f"integer direction {len(raw_directions) + 1}", tuple(rng.randint(-12, 12) for _ in range(7)))
        )

    # Verify the two constructive upper bounds on every tested signal.
    zero_supports = [
        (set(selected), basis, centered) for selected, basis, centered in supports
        if set(selected) in ({0, 1, 2, 6}, {3, 4, 5, 6})
    ]
    assert len(zero_supports) == 2
    assert all(cost == 0 for _, _, cost in zero_supports)
    pair_supports = [
        (selected, basis, centered) for selected, basis, centered in supports
        if len(selected) == 5
    ]
    assert len(pair_supports) == 6
    assert all(cost == Fraction(1, 6) for _, _, cost in pair_supports)

    results = []
    comparisons = []
    for name, raw in raw_directions:
        signal = project(raw)
        norm = inner(signal, signal)
        assert norm > 0
        means = [sum(signal[start:start+3]) / 3 for start in (0, 3)]
        contrasts = [
            Fraction(5, 42) * sum((signal[start+i]-mean)**2 for i in range(3))
            for start, mean in zip((0, 3), means)
        ]
        assert sum(contrasts) <= norm
        missing_costs = []
        for selected, basis, _ in zero_supports:
            remainder = reject(signal, basis)
            distance = inner(remainder, remainder)
            expected = contrasts[1] if 0 in selected else contrasts[0]
            assert distance == expected
            missing_costs.append(distance)
        assert min(missing_costs) <= norm/2
        pair_costs = []
        for selected, basis, _ in pair_supports:
            omitted = sorted(set(range(7))-set(selected))
            remainder = reject(signal, basis)
            distance = inner(remainder, remainder)
            assert distance == Fraction(5, 84)*(signal[omitted[0]]-signal[omitted[1]])**2
            pair_costs.append(distance)
        assert min(pair_costs) <= norm/8

        lines = [(target, Fraction(0), "best full-rank selection")]
        for selected, basis, centered in supports:
            remainder = reject(signal, basis)
            slope = inner(remainder, remainder) / norm
            lines.append((centered, slope, ";".join(str(i+1) for i in selected)))
        record = {"direction": name, "raw_direction": ";".join(map(str, raw))}
        for energy in energies:
            baseline = min(1 + energy/2, Fraction(7, 6) + energy/8, Fraction(14, 9))
            intercept, slope, selected = min(
                lines, key=lambda row: (row[0] + energy * row[1], row[1])
            )
            ratio = 1 + intercept + energy * slope
            assert 1 <= ratio <= Fraction(14, 9)
            assert ratio <= baseline
            if name == "equal spacing":
                assert ratio == baseline
            record[f"ratio_at_energy_{energy}"] = str(ratio)
            comparisons.append(
                {
                    "direction": name,
                    "energy": str(energy),
                    "exact_ratio": str(ratio),
                    "equal_spacing_ratio": str(baseline),
                    "improvement_over_equal_spacing": str(ratio-baseline),
                    "active_support": selected,
                }
            )
        results.append(record)

    summaries = []
    for energy in energies:
        group = [row for row in comparisons if row["energy"] == str(energy)]
        winner = max(group, key=lambda row: Fraction(row["exact_ratio"]))
        summaries.append(winner)
    assert len(results) == 60 and len(comparisons) == 360
    return results, comparisons, summaries, support_count


@app.cell
def _(Fraction, comparisons, csv, io, mo, results, summaries, support_count):
    def csv_bytes(rows):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    _improvements = sum(Fraction(row["improvement_over_equal_spacing"]) > 0 for row in summaries)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Proof checks passed

                Compared **{len(results)} directions at six energies**,
                covering all {support_count} supports in each case.
                The two constructive bounds were checked exactly for
                every direction. All six energy budgets matched the
                proved upper bound on the equally spaced direction.

                The geometric argument above establishes the bound for
                arbitrary signals and energies on this frame. The
                finite checks verify the support formulas used in it.
                """
            ),
            mo.ui.table(summaries, selection=None),
            mo.download(
                data=csv_bytes(results),
                filename="test_26_frontier_direction_checks.csv",
                mimetype="text/csv",
                label="Download 60 direction comparisons",
            ),
            mo.download(
                data=csv_bytes(comparisons),
                filename="test_26_frontier_energy_checks.csv",
                mimetype="text/csv",
                label="Download all 360 support-optimized results",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
