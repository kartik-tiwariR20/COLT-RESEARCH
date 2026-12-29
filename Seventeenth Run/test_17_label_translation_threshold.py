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
    # Test 17 · When does the sharp geometry become a hard dataset?

    Test 16 showed that centering the labels can make an otherwise sharp
    example easy. This run keeps the residual and equal-leverage frame
    fixed and adds a linear signal of increasing size to the labels.

    For **six examples with 2–7 features**, we compute the **exact
    signal threshold** at which the best weighted selection reaches
    the sharp ratio. We check ten signal sizes per example. Everything
    uses rational arithmetic, apart from decimal values for display.
    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io


@app.cell
def _(mo):
    mo.md(r"""
    ## How the certificate works

    Use the equal-leverage controls from Test 11. Their residual is the
    constant vector $1$ in rational coordinates, with norm one under
    the weighted inner product. The other residual direction is $s$,
    which is $+1$ on the first group, $-1$ on the second, and $0$ on
    the singleton when present.

    For each support $S$, let $U_S$ be its feature row span in prediction
    coordinates. Set the labels to $1+t v$, with a fixed feature vector
    $v$. A minimum-norm fit on $S$ shifts by $tP_{U_S}v$. Its excess
    over the full-data optimum is therefore the sum of two orthogonal
    terms: the centered fit's squared norm and
    $t^2\operatorname{dist}(v,U_S)^2$. The centered minimum $c_S$
    is attained on deficient supports as follows.

    - If omitted rows include two directions, the retained rows are
      independent. They must interpolate, and their minimum-norm
      interpolant is unique.
    - If omitted rows lie in just one direction, the weighted residual
      must vanish on retained partners of that direction. Projecting
      their indicator gives the least-norm prediction satisfying those
      constraints. On all other groups its fitted residual is positive:
      in these controls different oriented group directions are either
      orthogonal or have positive inner product. A residual-space vector
      vanishing on the omitted group has one common positive sign on
      the other groups. Dividing its entries by the fitted residuals
      gives positive training weights. This realizes the projection.

    Full-rank supports have no distance term. For an odd-dimensional
    support omitting the singleton, the weighted residual has opposite
    signs on the two groups (or vanishes). One group must have fitted
    residuals at most zero. Its projected indicator gives a lower bound
    of $d/2$ on excess, already above the sharp value. The minimum across
    all full-rank supports equals the known sharp excess $E$. For the deficient supports, the
    signal direction is chosen to have positive distance from every span.
    Thus the exact squared threshold is
    $$T=\max_{S:\,\dim U_S<d}\frac{\max(0,E-c_S)}{\operatorname{dist}(v,U_S)^2}.$$
    At $t^2=T$, a deficient support ties the sharp full-rank fit.
    For $t^2>T$, all deficient supports are strictly worse.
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

        for base in range(2, 100):
            signal = project(tuple(base**index for index in range(row_count)))
            distances = []
            for selected, basis, cost in deficient:
                remainder = reject(signal, basis)
                distances.append((selected, cost, inner(remainder, remainder)))
            if all(distance > 0 for _, _, distance in distances):
                break
        else:
            raise AssertionError("No direction avoided every deficient support.")

        threshold, critical = max(
            (max(Fraction(0), target - cost) / distance, selected)
            for selected, cost, distance in distances
        )
        assert threshold > 0
        assert min(cost for _, cost, _ in distances) == 0
        records = []
        for multiplier in map(Fraction, ("0", "1/16", "1/8", "1/4", "1/2", "3/4", "99/100", "1", "101/100", "2")):
            squared_signal = multiplier * threshold
            deficient_excess, best_support = min(
                (cost + squared_signal * distance, selected)
                for selected, cost, distance in distances
            )
            if multiplier < 1:
                assert deficient_excess < target
            elif multiplier == 1:
                assert deficient_excess == target
            else:
                assert deficient_excess > target
            records.append(
                {
                    "dimension": dimension,
                    "rows": row_count,
                    "supports_checked": len(support_data),
                    "signal_direction_base": base,
                    "threshold_t_squared": str(threshold),
                    "fraction_of_squared_threshold": str(multiplier),
                    "t_squared": str(squared_signal),
                    "sharp_ratio": str(1 + target),
                    "best_ratio": str(1 + min(target, deficient_excess)),
                    "best_ratio_decimal": float(1 + min(target, deficient_excess)),
                    "best_deficient_ratio": str(1 + deficient_excess),
                    "best_deficient_support": ";".join(str(index + 1) for index in best_support),
                    "critical_support": ";".join(str(index + 1) for index in critical),
                }
            )

        return records

    results = [row for dimension in range(2, 8) for row in audit_dimension(dimension)]
    assert len(results) == 60
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _thresholds = [row for row in results if row["fraction_of_squared_threshold"] == "1"]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact checks passed

                We checked {len(results)} signal sizes across six dimensions,
                enumerating {sum(row["supports_checked"] for row in _thresholds):,}
                supports across those six examples. In each example the
                centered labels admit ratio 1, the threshold gives an exact
                tie, and larger shifts rule out every deficient support.
                These thresholds depend on the chosen signal directions.
                """
            ),
            mo.ui.table(_thresholds, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_17_label_translation_threshold_results.csv",
                mimetype="text/csv",
                label="Download all 60 checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
