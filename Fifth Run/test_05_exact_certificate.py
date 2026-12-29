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
        # Test 05 · Prove the $14/9$ lower bound with exact arithmetic

        Test 04 found that the $3+3+1$ arrangement gives a best weighted
        loss ratio close to $14/9$. This run proves that ratio for the
        concrete seven-row example.

        The notebook checks **all 126 nonempty supports** of size at most
        six. It proves a lower bound for every possible training weighting,
        then verifies an explicit positive weighting that attains $14/9$.
        Every calculation uses exact fractions.

        Run all cells on CPU. No input file or NumPy install is needed.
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
def _(mo):
    mo.md(
        r"""
        ## Use rational coordinates

        Let $r$ be the full-data residual. Its squared entries are $5/42$
        on the first six rows and $2/7$ on the singleton. All its entries
        are positive, and its squared norm is 1. Let $s$ be $+1$ on the
        first triple, $-1$ on the second triple, and $0$ on the singleton.

        Write prediction changes as $p_i=r_i z_i$. In these coordinates
        the squared prediction error is $sum_i r_i^2z_i^2$, and the
        residual space is spanned by the all-ones vector and $s$. The
        feature space is their orthogonal complement in the inner product
        with weights $r_i^2$. This avoids square roots in every calculation.

        The projection onto the feature space has diagonal $5/7$ on all
        seven rows, so the certificate uses the same equal-leverage setting
        as Test 04. An orthonormal feature basis gives the stated
        minimum-norm rule for rank-deficient fits.
        """
    )
    return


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
        ## Why the bounds cover every weighting

        **Omit a row from a triple.** Its two retained partners must
        have fitted residual zero. Their normalized prediction changes
        are therefore both 1. Cauchy–Schwarz with their projected indicator
        gives excess loss at least $5/9$.

        **Omit the singleton.** The weighted residual must be zero on the
        singleton. In residual coordinates this forces opposite signs on
        the two triples, unless all weighted residuals vanish. At least
        one triple must have prediction changes of 1 or more on every row.
        Its projected indicator gives excess loss at least $5/2$.

        **Keep fewer than six rows.** A full-rank selection is covered by
        padding it to six rows with weights approaching zero. A
        rank-deficient selection returns a minimum-norm fit in its
        selected feature span. We choose the label translation to make
        the distance to every such span large, and check all these
        distances exactly.
        """
    )
    return


@app.cell
def _(
    Fraction,
    feature_projection,
    full_prediction,
    indicator,
    inner,
    rank_deficient_floor,
    remove_projection,
    supports,
):
    def forced_change_bound(indices):
        group = indicator(indices)
        projected = feature_projection(group)
        return inner(group, group) ** 2 / inner(projected, projected)

    # Symmetry gives the same value for any pair within a triple.
    assert all(
        forced_change_bound(pair) == Fraction(5, 9)
        for pair in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
    )
    assert forced_change_bound((0, 1, 2)) == Fraction(5, 2)
    assert forced_change_bound((3, 4, 5)) == Fraction(5, 2)

    support_checks = []
    for _indices, _basis in supports:
        _size = len(_indices)
        _rank = len(_basis)
        if _rank < 5:
            _distance = remove_projection(full_prediction, _basis)
            _bound = 1 + inner(_distance, _distance)
            _reason = "distance to rank-deficient span"
            assert _bound >= rank_deficient_floor
        elif _size < 6:
            _bound = Fraction(14, 9)
            _reason = "limit of six-row fits"
        else:
            _omitted = next(index for index in range(7) if index not in _indices)
            if _omitted == 6:
                _bound = 1 + forced_change_bound((0, 1, 2))
                _reason = "omit singleton"
            else:
                _start = 0 if _omitted < 3 else 3
                _partners = tuple(index for index in range(_start, _start + 3) if index != _omitted)
                _bound = 1 + forced_change_bound(_partners)
                _reason = "omit member of a triple"
        support_checks.append(
            {
                "selected_rows": ",".join(str(index + 1) for index in _indices),
                "support_size": _size,
                "feature_rank": _rank,
                "exact_ratio_lower_bound": str(_bound),
                "reason": _reason,
            }
        )

    exact_lower_bound = min(Fraction(row["exact_ratio_lower_bound"]) for row in support_checks)
    assert exact_lower_bound == Fraction(14, 9)
    return exact_lower_bound, support_checks


@app.cell
def _(Fraction, exact_lower_bound, feature_projection, indicator, inner, ones, signs, supports):
    # Omit row 1. Rows 2 and 3 must interpolate.
    _selected = (1, 2, 3, 4, 5, 6)
    _change = tuple(Fraction(7, 3) * value for value in feature_projection(indicator((1, 2))))
    _residual = tuple(1 - value for value in _change)
    witness_weights = tuple(Fraction(value, 15) for value in (0, 1, 1, 4, 4, 4, 1))
    _weighted_residual = tuple(weight * value for weight, value in zip(witness_weights, _residual))

    assert sum(witness_weights) == 1
    assert all(witness_weights[index] > 0 for index in _selected)
    assert next(len(basis) for indices, basis in supports if indices == _selected) == 5
    assert feature_projection(_change) == _change
    assert feature_projection(_weighted_residual) == (0,) * 7
    assert _weighted_residual == tuple(Fraction(14, 135) * (one - sign) for one, sign in zip(ones, signs))

    witness_ratio = inner(_residual, _residual)
    assert witness_ratio == 1 + inner(_change, _change)
    assert witness_ratio == exact_lower_bound == Fraction(14, 9)
    return witness_ratio, witness_weights


@app.cell
def _(
    csv,
    exact_lower_bound,
    io,
    leverage,
    mo,
    rank_deficient_floor,
    support_checks,
    witness_ratio,
    witness_weights,
):
    _deficient_count = sum(row["feature_rank"] < 5 for row in support_checks)
    _six_rows = [row for row in support_checks if row["support_size"] == 6]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(support_checks[0]))
    _writer.writeheader()
    _writer.writerows(support_checks)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact certificate passed

                - **All seven leverage scores** · {leverage[0]}.
                - **Supports checked** · {len(support_checks)}, including {_deficient_count} rank-deficient supports.
                - **Rank-deficient ratio floor** · {float(rank_deficient_floor):.6f}.
                - **Lower bound over every support and weighting** · **{exact_lower_bound}**.
                - **Attained by a positive weighted fit** · **{witness_ratio}**, omitting row 1.

                The lower bound and attainable fit agree exactly. Therefore
                the best six-row loss ratio on this dataset is **14/9**,
                and the worst-case constant over all equal-leverage
                seven-row datasets is **at least 14/9**.
                """
            ),
            mo.ui.table(_six_rows, selection=None),
            mo.ui.table(
                [
                    {"row": index + 1, "exact_training_weight": str(weight)}
                    for index, weight in enumerate(witness_weights)
                ],
                selection=None,
            ),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_05_exact_certificate_results.csv",
                mimetype="text/csv",
                label="Download exact checks for all 126 supports",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
