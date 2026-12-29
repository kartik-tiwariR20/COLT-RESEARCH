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
    # Test 19 · Do equally spaced signals work in other dimensions?

    Test 18 proved that energy $28/9$ suffices and is necessary on
    the five-feature equal-leverage control. We now check the
    corresponding controls for **2 through 7 features**.

    For each dimension, test ten directions using exact fractions.
    Compare the required energy with a geometric lower bound.
    A zero gap certifies the energy optimum over all signal
    directions for that fixed control. Run on molab CPU.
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
    ## An energy lower bound from pairs of omitted rows

    Let $k$ be the repeated group size and $m$ the residual
    energy per group row. Write $E$ for the sharp excess and $c$
    for the centered excess when two rows from one group are
    omitted. The support is rank deficient by one dimension.
    Its squared distance from a signal $v$ is
    $m(v_i-v_j)^2/2$ in the rational coordinates.

    To attain $E$, every within-group pair must be separated by
    at least $\Delta=\sqrt{2(E-c)/m}$. For $k$ ordered, spaced
    values, the squared distance between positions $i$ and $j$
    is at least $(j-i)^2\Delta^2$. Summing pairwise distances and
    dividing by $k$ bounds the sum of squared deviations from the
    group mean by $k(k^2-1)\Delta^2/12$.

    Both groups contribute to the signal energy. The resulting
    floor is $2m\,k(k^2-1)\Delta^2/12$. We try equally spaced,
    centered signals on both groups and check every deficient
    support, including ones that omit rows from different groups.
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
    results = []
    profiles = []
    rng = random.Random(1905)
    for _d in range(2, 8):
        _supports, _reject, _project, _inner, _count, _k, _mass, _pair_cost, _target = audit_dimension(_d)
        _gap_squared = 2 * (_target - _pair_cost) / _mass
        _floor = 2 * _mass * Fraction(_k * (_k**2 - 1), 12) * _gap_squared
        _centered = tuple(2 * i - (_k - 1) for i in range(_k))
        _tail = (0,) if _d % 2 else ()
        _size = _d + 2
        _directions = [
            ("equal spacing", _centered * 2 + _tail),
            ("asymmetric group scales", _centered + tuple(2 * x for x in _centered) + _tail),
            ("moment curve", tuple(2**i for i in range(_size))),
        ]
        if _tail:
            _directions.append(("nonzero singleton", _centered * 2 + (1,)))
        while len(_directions) < 10:
            _directions.append(
                (f"integer direction {len(_directions) + 1}", tuple(rng.randint(-15, 15) for _ in range(_size)))
            )

        _profile = []
        for _name, _raw in _directions:
            _signal = _project(_raw)
            _constraints = []
            _blocking = []
            for _selected, _basis, _cost in _supports:
                if _cost >= _target:
                    continue
                _remainder = _reject(_signal, _basis)
                _distance = _inner(_remainder, _remainder)
                if _distance:
                    _constraints.append(((_target - _cost) / _distance, _selected))
                else:
                    _blocking.append(_selected)
            if _blocking:
                _energy = None
                _critical = _blocking[0]
            else:
                _threshold, _critical = max(_constraints)
                _energy = _threshold * _inner(_signal, _signal)
                assert _energy >= _floor
                assert min(
                    cost + _threshold * _inner(remainder, remainder)
                    for _, basis, cost in _supports
                    for remainder in [_reject(_signal, basis)]
                ) == _target
            _profile.append(
                {
                    "dimension": _d,
                    "direction": _name,
                    "raw_direction": ";".join(map(str, _raw)),
                    "supports_checked": _count,
                    "finite_threshold": _energy is not None,
                    "signal_energy": str(_energy) if _energy is not None else "",
                    "energy_floor": str(_floor),
                    "energy_gap": str(_energy - _floor) if _energy is not None else "",
                    "critical_support": ";".join(str(i + 1) for i in _critical),
                }
            )
        _best = min((_row for _row in _profile if _row["finite_threshold"]), key=lambda row: Fraction(row["signal_energy"]))
        profiles.append(
            {
                "dimension": _d,
                "supports_checked": _count,
                "equal_spacing_energy": _profile[0]["signal_energy"],
                "best_sampled_energy": _best["signal_energy"],
                "universal_energy_floor": str(_floor),
                "optimality_certified": _best["energy_gap"] == "0",
            }
        )
        results.extend(_profile)

    assert len(results) == 60
    assert next(row for row in profiles if row["dimension"] == 5)["equal_spacing_energy"] == "28/9"
    return profiles, results


@app.cell
def _(csv, io, mo, profiles, results):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _certified = sum(row["optimality_certified"] for row in profiles)
    _supports = sum(row["supports_checked"] for row in profiles)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                Checked **{len(results)} directions** across six dimensions,
                enumerating **{_supports} supports** across the six frames.
                The best sampled energy matched the geometric floor in
                **{_certified} of {len(profiles)} dimensions**. Each match
                certifies a minimum for that frame over every signal
                direction. The table also shows whether equal spacing
                itself attained that minimum.
                """
            ),
            mo.ui.table(profiles, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_19_energy_across_dimensions_results.csv",
                mimetype="text/csv",
                label="Download all 60 checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
