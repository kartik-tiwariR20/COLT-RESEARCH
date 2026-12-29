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
    mo.md(
        r"""
        # Test 07 · Solve every response direction on the $3+3+1$ frame

        Test 05 established $14/9$ for one response. Test 06 found no
        stronger example after changing the feature geometry. This test
        answers a narrower question exactly: **can any response direction
        do worse on the original $3+3+1$ feature frame?**

        The answer is **no for this frame**. We give a formula for the
        best weighted loss ratio, prove the lower and upper bounds, and
        check both sides at 60 exact rational directions. Run all cells
        on CPU. No inputs or NumPy install are needed.
        """
    )
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io


@app.cell
def _(Fraction):
    residual_masses = (Fraction(5, 42),) * 6 + (Fraction(2, 7),)
    signs = (1, 1, 1, -1, -1, -1, 0)
    ones = (1,) * 7

    def inner(left, right):
        return sum(mass * a * b for mass, a, b in zip(residual_masses, left, right))

    def feature_projection(vector):
        intercept = inner(ones, vector)
        slope = inner(signs, vector) / inner(signs, signs)
        return tuple(value - intercept - slope * sign for value, sign in zip(vector, signs))

    def indicator(indices):
        return tuple(int(index in indices) for index in range(7))

    projected_axes = [feature_projection(indicator((index,))) for index in range(7)]
    leverage = tuple(axis[index] for index, axis in enumerate(projected_axes))
    assert inner(ones, ones) == 1
    assert inner(ones, signs) == 0
    assert leverage == (Fraction(5, 7),) * 7
    assert all(feature_projection(axis) == axis for axis in projected_axes)
    return feature_projection, indicator, inner, leverage, ones, projected_axes, signs


@app.cell
def _(Fraction, combinations, feature_projection, inner, projected_axes):
    def remove_projection(vector, basis):
        residual_vector = tuple(vector)
        for direction in basis:
            weight = inner(residual_vector, direction) / inner(direction, direction)
            residual_vector = tuple(
                value - weight * coordinate for value, coordinate in zip(residual_vector, direction)
            )
        return residual_vector

    def support_basis(indices):
        basis = []
        for index in indices:
            direction = remove_projection(projected_axes[index], basis)
            if any(direction):
                basis.append(direction)
        return basis

    supports = [
        (indices, support_basis(indices))
        for size in range(1, 7)
        for indices in combinations(range(7), size)
    ]
    deficient = [basis for _, basis in supports if len(basis) < 5]
    assert len(supports) == 126
    assert len(support_basis(range(7))) == 5
    assert all(len(basis) == 5 for indices, basis in supports if len(indices) == 6)

    # The full-data prediction can be translated within the feature space.
    # Search a deterministic integer moment curve until it avoids every
    # deficient support span.
    for base in range(2, 1000):
        direction = feature_projection(tuple(base**index for index in range(7)))
        distances = [
            inner(residual, residual)
            for basis in deficient
            for residual in [remove_projection(direction, basis)]
        ]
        minimum_distance = min(distances)
        if minimum_distance > 0:
            break
    else:
        raise AssertionError("No rational translation direction was found.")

    scale = 1
    while scale**2 * minimum_distance < 4:
        scale *= 2

    full_prediction = tuple(scale * value for value in direction)
    rank_deficient_floor = Fraction(1) + scale**2 * minimum_distance
    assert rank_deficient_floor >= 5
    return full_prediction, rank_deficient_floor, remove_projection, supports



@app.cell
def _(mo):
    mo.md(
        r"""
        ## The formula and why it holds

        Use normalized residual coordinates. The base residual has
        squared entries $5/42$ on each triple row and $2/7$ on the
        singleton. In these coordinates a general residual direction
        is proportional to $mathbf{1}+t s$, where $s=+1$ on the first
        triple, $-1$ on the second, and $0$ on the singleton. Sign
        reversal and swapping the triples let us take $tge 0$.
        The direction $s$ is the remaining limit case.

        The squared residual norm for $mathbf{1}+t s$ is
        $E=1+(5/7)t^2$. The best full-data loss ratio on this frame,
        with the label shift described below, is

        $$1+rac{5}{9}rac{max{1-t,0}^2}{1+(5/7)t^2}.$$

        **When $0le tle1$**, omitting a row from a triple forces
        the other two fitted residuals in that triple to be zero.
        The projected pair indicator gives excess at least
        $(5/9)(1pm t)^2/E$. Omitting the singleton forces one triple
        to have nonpositive fitted residuals. Its projected indicator
        gives excess at least $(5/2)(1-t)^2/E$, since both true
        triples have nonnegative residuals in this range.

        To attain the smaller bound, omit one row from the second
        triple. The minimum prediction change that zeroes the other
        two residuals has positive fitted residuals in the first
        triple and the singleton. Positive weights make their weighted
        residual vector proportional to $mathbf{1}+s$, which
        satisfies the normal equations. The two zero-residual rows
        can carry any positive weight.

        **When $t>1$**, the two triples have opposite residual signs.
        Omit the singleton and reweight the triples so the weighted
        residual vector is proportional to $s$. This recovers the
        full-data optimum. The direction $s$ itself works the same way.

        The lower bounds cover smaller full-rank supports by allowing
        weights to tend to zero on added rows. The same rational label
        translation as Test 05 excludes rank-deficient improvements:
        for finite $t$ we scale it by $1+t$, and $Ele(1+t)^2$.
        """
    )
    return


@app.cell
def _(Fraction, feature_projection, indicator, inner, ones, rank_deficient_floor, signs, supports):
    _ranks = {indices: len(basis) for indices, basis in supports}

    def indicator_bound(indices):
        group = indicator(indices)
        projected = feature_projection(group)
        return inner(group, group) ** 2 / inner(projected, projected)

    # These exact values hold for either triple, independently of labels.
    _pair_floor = indicator_bound((4, 5))
    _triple_floor = indicator_bound((3, 4, 5))
    assert _pair_floor == indicator_bound((1, 2)) == Fraction(5, 9)
    assert _triple_floor == indicator_bound((0, 1, 2)) == Fraction(5, 2)

    def certify_direction(t):
        if t is None:
            target = signs
            energy = inner(target, target)
            formula = Fraction(1)
        else:
            target = tuple(1 + t * sign for sign in signs)
            energy = inner(target, target)
            assert energy == 1 + Fraction(5, 7) * t**2
            formula = 1 + Fraction(5, 9) * max(1 - t, 0) ** 2 / energy

        if t is not None and t <= 1:
            assert energy <= (1 + t) ** 2
            pair_projection = feature_projection(indicator((4, 5)))
            change = tuple(Fraction(7, 3) * (1 - t) * value for value in pair_projection)
            fitted = tuple(value - delta for value, delta in zip(target, change))
            assert fitted[4] == fitted[5] == 0
            assert all(fitted[index] > 0 for index in (0, 1, 2, 6))
            weights = tuple(
                Fraction(0)
                if index == 3
                else Fraction(1)
                if index in (4, 5)
                else (1 + signs[index]) / fitted[index]
                for index in range(7)
            )
            first = 1 + _pair_floor * (1 + t) ** 2 / energy
            second = 1 + _pair_floor * (1 - t) ** 2 / energy
            singleton = 1 + _triple_floor * (1 - t) ** 2 / energy
            lower_bound = min(first, second, singleton, rank_deficient_floor)
        else:
            change = (Fraction(0),) * 7
            fitted = target
            weights = tuple(
                Fraction(0) if sign == 0 else Fraction(sign) / value
                for sign, value in zip(signs, fitted)
            )
            lower_bound = Fraction(1)

        scale = sum(weights)
        weights = tuple(weight / scale for weight in weights)
        indices = tuple(index for index, weight in enumerate(weights) if weight > 0)
        assert len(indices) == 6 and _ranks[indices] == 5
        assert all(weight >= 0 for weight in weights)
        assert feature_projection(change) == change
        weighted_residual = tuple(weight * value for weight, value in zip(weights, fitted))
        assert feature_projection(weighted_residual) == (0,) * 7
        ratio = inner(fitted, fitted) / energy
        assert ratio == 1 + inner(change, change) / energy
        assert lower_bound == ratio == formula
        omitted = next(index + 1 for index in range(7) if index not in indices)
        return {
            "direction_t": str(t) if t is not None else "pure s",
            "residual_energy": str(energy),
            "exact_lower_bound": str(lower_bound),
            "attained_ratio": str(ratio),
            "ratio_decimal": float(ratio),
            "omitted_row": omitted,
            "training_weights_rows_1_to_7": ";".join(map(str, weights)),
        }

    _directions = (
        [Fraction(step, 40) for step in range(41)]
        + [1 + Fraction(step, 6) for step in range(1, 19)]
        + [None]
    )
    results = [certify_direction(t) for t in _directions]
    assert len(results) == 60
    assert results[0]["attained_ratio"] == "14/9"
    assert results[40]["attained_ratio"] == "1"
    assert all(row["attained_ratio"] == "1" for row in results[40:])
    assert max(Fraction(row["attained_ratio"]) for row in results) == Fraction(14, 9)
    return (results,)


@app.cell
def _(csv, io, leverage, mo, results):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact checks passed

                - All seven leverages are **{leverage[0]}**.
                - The lower bound equals an attainable fit in all **{len(results)}** rational checks.
                - The formula is largest at **t = 0**, with ratio **14/9**.
                - At **t = 1** and above, the selected fit matches the full-data optimum.

                The formula also bounds all real response directions
                because its numerator decreases and its denominator
                increases between 0 and 1. Other equal-leverage
                feature frames still need to be analyzed.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Direction t": row["direction_t"],
                        "Exact ratio": row["attained_ratio"],
                        "Omitted row": row["omitted_row"],
                        "Ratio (decimal)": round(row["ratio_decimal"], 9),
                    }
                    for row in (results[0], results[10], results[20], results[30], results[40], results[-1])
                ],
                selection=None,
            ),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_07_exact_response_directions.csv",
                mimetype="text/csv",
                label="Download all 60 exact response checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
