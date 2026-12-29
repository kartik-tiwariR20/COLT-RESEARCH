# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Test 18 · How much label signal is needed?

    On the same five-feature frame, compare 60 signal directions.
    For each one, find the minimum **squared prediction norm** that
    makes the best weighted loss ratio reach $14/9$. This energy
    accounts for the scale of the direction. Run all cells on CPU.
    """)
    return


@app.cell
def _():
    import csv
    import io
    import random
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io, random


@app.cell
def _(mo):
    mo.md(r"""
    ## Compare exact thresholds

    For signal $tv$ and deficient support $S$, Test 17 gives the
    best excess as $c_S+t^2\operatorname{dist}(v,U_S)^2$.
    Here $c_S$ is the centered excess and $U_S$ is the selected
    span. We find the smallest squared multiplier that makes all
    those excesses at least $5/9$, then multiply it by the squared
    norm of $v$ to get signal energy. Some directions leave a
    better deficient fit at every scale.

    There is a lower bound for every signal on this frame. Omitting
    two rows from the same triple gives centered excess $1/6$ and
    squared signal distance $(5/84)(v_i-v_j)^2$ in rational
    coordinates. Thus the final signal must separate each such
    pair by at least $\Delta=\sqrt{98/15}$. Three numbers spaced
    this far apart have a sum of squared deviations from their
    mean of at least $2\Delta^2$: the two adjacent gaps are at
    least $\Delta$ and the outer gap is at least $2\Delta$.
    Summing over both triples, with row mass $5/42$, gives an
    energy lower bound of $28/9$. Other supports may increase it.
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
        group_size, _, signs, inner, project, indicator = build_example(dimension)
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


        for selected, basis, cost in deficient:
            omitted = sorted(set(range(row_count)) - set(selected))
            if len(omitted) == 2 and signs[omitted[0]] == signs[omitted[1]]:
                contrast = tuple(Fraction(int(i == omitted[0]) - int(i == omitted[1])) for i in range(row_count))
                assert len(basis) == dimension - 1 and cost == Fraction(1, 6)
                assert reject(contrast, basis) == contrast
                assert inner(contrast, contrast) == Fraction(5, 21)
        return deficient, reject, project, inner, len(support_data)

    support_costs, reject, project, inner, support_count = audit_dimension(5)
    return support_costs, reject, project, inner, support_count


@app.cell
def _(Fraction, inner, project, random, reject, support_costs):
    target = Fraction(5, 9)
    pair_gap_squared = (target - Fraction(1, 6)) / Fraction(5, 84)
    energy_floor = 4 * Fraction(5, 42) * pair_gap_squared
    assert energy_floor == Fraction(28, 9)
    directions = [("test-17-baseline", tuple(2**i for i in range(7)))]
    directions += [
        (f"equal-spacing-{offset:+d}", (-4, 0, 4, -4, 0, 4, offset))
        for offset in range(-14, 15)
    ]
    rng = random.Random(1805)
    for index in range(15):
        gaps = [rng.randint(1, 8) for _ in range(4)]
        directions.append(
            (f"uneven-spacing-{index+1}",
             (0, gaps[0], gaps[0]+gaps[1], 0, gaps[2], gaps[2]+gaps[3], rng.randint(-12, 12)))
        )
    for index in range(15):
        directions.append(
            (f"integer-direction-{index+1}", tuple(rng.randint(-12, 12) for _ in range(7)))
        )

    results = []
    for name, raw in directions:
        signal = project(raw)
        constraints = []
        blocking = []
        for selected, basis, cost in support_costs:
            if cost >= target:
                continue
            remainder = reject(signal, basis)
            distance = inner(remainder, remainder)
            if distance:
                constraints.append(((target - cost) / distance, selected))
            else:
                blocking.append(selected)
        if blocking:
            threshold, energy = None, None
            critical = blocking[0]
        else:
            threshold, critical = max(constraints)
            energy = threshold * inner(signal, signal)
            assert energy >= energy_floor
            assert min(
                cost + threshold * inner(remainder, remainder)
                for _, basis, cost in support_costs
                for remainder in [reject(signal, basis)]
            ) == target
        results.append(
            {
                "direction": name,
                "raw_direction": ";".join(map(str, raw)),
                "finite_threshold": energy is not None,
                "threshold_t_squared": str(threshold) if threshold is not None else "",
                "signal_energy": str(energy) if energy is not None else "",
                "signal_energy_decimal": float(energy) if energy is not None else None,
                "critical_support": ";".join(str(index + 1) for index in critical),
            }
        )
    assert len(results) == 60 and results[0]["threshold_t_squared"] == "98/15"
    return results, energy_floor


@app.cell
def _(Fraction, csv, energy_floor, io, mo, results, support_count):
    _ranked = sorted(
        [row for row in results if row["finite_threshold"]],
        key=lambda row: Fraction(row["signal_energy"]),
    )
    _winner = _ranked[0]
    _energy = Fraction(_winner["signal_energy"])
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Directions tested** · {len(results)} using all {support_count} supports.
                - **Directions with a finite threshold** · {len(_ranked)}.
                - **Test 17 baseline energy** · {results[0]["signal_energy"]}.
                - **Smallest sampled energy** · **{_energy}**, from {_winner["direction"]}.
                - **Lower bound for every direction on this frame** · **{energy_floor}**.
                - **Gap above the lower bound** · {_energy - energy_floor}.

                If the gap is zero, the energy is optimal on this frame.
                """
            ),
            mo.ui.table(_ranked[:10], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_18_signal_energy_results.csv",
                mimetype="text/csv",
                label="Download all 60 signal directions",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
