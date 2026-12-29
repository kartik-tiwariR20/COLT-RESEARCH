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
    # Test 20 · Exact minimum signal energy in even dimensions

    Test 19 found that equally spaced signals attain the energy floor
    in the balanced even-dimensional examples. This notebook proves
    the formula for **every even dimension** on those frames and
    checks 60 dimensions with exact fractions.

    With $2k$ rows and $d=2k-2$ features, the least signal energy
    that makes the best weighted fit attain the sharp loss ratio is
    $$\frac{k^2(k^2-1)}{12}.$$
    The residual has squared norm one, so energy is the squared norm
    of the added linear predictions relative to the residual energy.
    Run all cells on CPU. No input files are needed.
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
    ## Why the formula holds

    The frame has two orthogonal groups of $k$ rows each. In the
    rational coordinates, each row has mass $1/(2k)$ and the residual
    is the constant vector $1$. A signal has sum zero in each group.
    The fit separates into two independent zero-sum problems, with
    minimum norm taken in the corresponding prediction space.

    If a group is retained in full, equal weights recover its signal
    and give zero excess. If $j\ge1$ rows are omitted, the kept
    rows must interpolate: their constraints are independent and can
    all be satisfied. The minimum-norm prediction is constant on the
    omitted rows, with their sum determined by the zero-sum constraint.
    For signal values $v_i$ and omitted set $T$ of size $j$, the exact
    excess on this group is
    $$
    \frac{k-j}{2j}+\frac{1}{2k}\sum_{i\in T}(v_i-\bar v_T)^2.
    $$
    The formula includes an entirely omitted group, where the model
    predicts zero on the group.

    The target excess is $(k-1)/2$. Keeping all of one group and
    omitting any pair from the other is within budget. The formula
    with $j=2$ implies that every within-group pair must differ by
    at least $k$ to reach the target. That forces energy at least
    $k^2(k^2-1)/12$ across the two groups.

    For sufficiency, use the same centered sequence with spacing
    $k$ in both groups. For any $j$ omitted rows, their variance
    sum is at least $k^2j(j^2-1)/12$, with equality for consecutive
    rows. When $j=1$ the excess is exactly $(k-1)/2$. For $j\ge2$,
    substituting the variance bound gives at least $(k-1)/2$
    because $j^2(j+1)\ge12$. Every allowed selection omits a row
    from at least one group, so its total excess reaches the target.
    Omitting just one row with the other group kept in full attains
    the target, completing the proof.
    """)
    return


@app.cell
def _(Fraction, combinations):
    def direct_group_excess(signal, omitted):
        row_count = len(signal)
        selection = set(omitted)
        fitted = [
            value + 1 for i, value in enumerate(signal) if i not in selection
        ]
        missing_prediction = -sum(fitted) / Fraction(len(omitted))
        kept_error = len(fitted)
        omitted_error = sum((missing_prediction - signal[i]) ** 2 for i in omitted)
        return (kept_error + omitted_error) / (2 * row_count)

    results = []
    for _k in range(2, 62):
        _signal = tuple(Fraction(_k * (2 * i - (_k - 1)), 2) for i in range(_k))
        _energy = sum(value**2 for value in _signal) / _k
        _formula = Fraction(_k**2 * (_k**2 - 1), 12)
        _target = Fraction(_k - 1, 2)
        assert sum(_signal) == 0
        assert _energy == _formula
        _by_count = []
        for _j in range(1, _k + 1):
            _bound = Fraction(_k - _j, 2 * _j) + Fraction(_k * _j * (_j**2 - 1), 24)
            assert _bound == direct_group_excess(_signal, tuple(range(_j)))
            assert _bound >= _target
            _by_count.append(_bound)
        assert _by_count[0] == _by_count[1] == _target

        # Independent check: enumerate omitted subsets on smaller groups.
        _subsets_checked = 0
        if _k <= 9:
            for _j in range(1, _k + 1):
                _lowest = min(
                    direct_group_excess(_signal, omitted)
                    for omitted in combinations(range(_k), _j)
                )
                assert _lowest == _by_count[_j - 1]
            _subsets_checked = 2**_k - 1

        # Reducing the spacing makes the two-omission support beat the target.
        _smaller_signal = tuple(Fraction(99, 100) * value for value in _signal)
        assert direct_group_excess(_smaller_signal, (0, 1)) < _target
        results.append(
            {
                "dimension": 2 * _k - 2,
                "group_size": _k,
                "exact_sharp_ratio": str(1 + _target),
                "minimum_signal_energy": str(_energy),
                "omission_counts_checked": _k,
                "omitted_subsets_enumerated": _subsets_checked,
            }
        )
    assert len(results) == 60
    assert [row["minimum_signal_energy"] for row in results[:3]] == ["1", "6", "20"]
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _count_checks = sum(row["omission_counts_checked"] for row in results)
    _subset_checks = sum(row["omitted_subsets_enumerated"] for row in results)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact checks passed

                - **Even dimensions checked** · {len(results)}, from 2 to 120.
                - **Omission counts checked** · {_count_checks:,}.
                - **Individually enumerated omitted subsets** · {_subset_checks:,}.
                - **Matches** · Every energy agrees with the proved minimum.

                This is an energy theorem for the balanced even-dimensional
                controls. The odd-dimensional controls require a separate
                argument for the singleton and its interaction with both groups.
                """
            ),
            mo.ui.table(results[:6] + results[-2:], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_20_even_dimension_energy_results.csv",
                mimetype="text/csv",
                label="Download all 60 even-dimensional checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
