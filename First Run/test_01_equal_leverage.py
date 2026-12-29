# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15", "numpy>=1.26"]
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
        # Test 01 · Can reweighting help when all seven rows have equal leverage?

        We fit scalar least squares with **five features**, **seven available
        rows**, and a budget of **six training rows**. Every row has leverage
        (5/7).

        This first test checks one deliberately structured dataset. We compare
        equal training weights with the best positive reweighting and verify
        that a rank-deficient support cannot improve the result.

        **Expected checks** · Best equal-weight ratio **1.3125** · Best weighted
        ratio **1.05**. These numbers describe this dataset. In particular,
        (1.05) is a lower bound on the worst-case constant over all admissible
        datasets.

        Run all cells. The example is generated in the notebook and uses
        only NumPy. The results section includes a downloadable CSV.
        """
    )
    return


@app.cell
def _():
    import csv
    import io
    from itertools import combinations

    import numpy as np

    return combinations, csv, io, np


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. Construct the seven rows

        It is easier to specify the two-dimensional residual space first.
        Its orthonormal basis is stored in the two columns of (B).
        The rows of (B) have three repeated directions, with multiplicities
        3, 2, and 2. They all have squared length (2/7), so their corresponding
        feature rows have leverage (1-2/7=5/7).

        We take (X) to be an orthonormal basis for the perpendicular space
        and set (y=Xw^star+r), using the first column of (B) as (r).
        The starting coefficient (w^star) is scaled so that every
        rank-deficient support has a provably large prediction error.
        That scaling leaves all full-rank selection ratios unchanged.
        """
    )
    return


@app.cell
def _(combinations, np):
    frame = np.sqrt(2 / 7) * np.array(
        [
            [1, 0],
            [1, 0],
            [1, 0],
            [1 / np.sqrt(8), np.sqrt(7 / 8)],
            [1 / np.sqrt(8), np.sqrt(7 / 8)],
            [1 / np.sqrt(8), -np.sqrt(7 / 8)],
            [1 / np.sqrt(8), -np.sqrt(7 / 8)],
        ]
    )
    features = np.linalg.qr(frame, mode="complete")[0][:, 2:]
    residual = frame[:, 0]
    row_count, dimension = features.shape
    budget = row_count - 1
    leverage = np.sum(features**2, axis=1)
    residual_energy = float(residual @ residual)
    tolerance = 1e-9

    # The right singular vectors span the selected feature row space.
    deficient_null_spaces = []
    for _size in range(1, budget + 1):
        for _support in combinations(range(row_count), _size):
            _, _singular, _right = np.linalg.svd(
                features[list(_support)], full_matrices=True
            )
            _rank = int(np.count_nonzero(_singular > tolerance))
            if _rank < dimension:
                deficient_null_spaces.append(_right[_rank:])

    # Pick a reproducible direction far from every deficient feature span.
    _rng = np.random.default_rng(202601)
    _directions = _rng.normal(size=(64, dimension))
    _directions /= np.linalg.norm(_directions, axis=1, keepdims=True)
    _min_distances = np.min(
        [
            np.linalg.norm(_directions @ _null_space.T, axis=1)
            for _null_space in deficient_null_spaces
        ],
        axis=0,
    )
    _choice = int(np.argmax(_min_distances))
    assert _min_distances[_choice] > tolerance
    full_fit = 2 * _directions[_choice] / _min_distances[_choice]
    labels = features @ full_fit + residual
    _full_residual = labels - features @ np.linalg.lstsq(features, labels, rcond=None)[0]
    full_loss = float(_full_residual @ _full_residual / row_count)
    deficient_ratio_floor = 1 + min(
        float(np.linalg.norm(_null_space @ full_fit) ** 2) / residual_energy
        for _null_space in deficient_null_spaces
    )

    np.testing.assert_allclose(frame.T @ frame, np.eye(2), atol=tolerance)
    np.testing.assert_allclose(features.T @ features, np.eye(dimension), atol=tolerance)
    np.testing.assert_allclose(features.T @ residual, 0, atol=tolerance)
    np.testing.assert_allclose(leverage, dimension / row_count, atol=tolerance)
    np.testing.assert_allclose(full_loss, residual_energy / row_count, atol=tolerance)
    return (
        budget,
        deficient_null_spaces,
        deficient_ratio_floor,
        dimension,
        features,
        full_fit,
        full_loss,
        labels,
        leverage,
        residual,
        residual_energy,
        row_count,
        tolerance,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Evaluate every six-row support

        For each omitted row, first fit the other six with equal weights.
        To cover all positive weights, compute the interpolation fits of
        every independent five-row subset of those six rows. The closure
        of the weighted fits is the convex hull of these interpolation
        fits (Zhang, 2026, Lemma G.2).

        We minimize full-data error on that hull by considering each
        face of the simplex of convex coefficients. A first-order lower
        bound checks the solution independently of the face search.
        Smaller full-rank selections are covered as limits of six-row
        selections. Rank-deficient selections are checked separately.
        """
    )
    return


@app.cell
def _(combinations, np, tolerance):
    def closest_convex_combination(vertices):
        """Minimize squared distance to the origin on a small convex hull."""
        vertex_count = len(vertices)
        best_value = np.inf
        best_coefficients = None

        for size in range(1, vertex_count + 1):
            for face in combinations(range(vertex_count), size):
                face_indices = list(face)
                face_vertices = vertices[face_indices]
                first_vertex = face_vertices[0]
                if size == 1:
                    coefficients = np.ones(1)
                else:
                    differences = (face_vertices[1:] - first_vertex).T
                    tail = np.linalg.lstsq(differences, -first_vertex, rcond=None)[0]
                    coefficients = np.r_[1 - tail.sum(), tail]

                if coefficients.min() < -tolerance:
                    continue
                coefficients = np.maximum(coefficients, 0)
                coefficients /= coefficients.sum()
                projection = coefficients @ face_vertices
                value = float(projection @ projection)
                if value < best_value:
                    best_value = value
                    best_coefficients = np.zeros(vertex_count)
                    best_coefficients[face_indices] = coefficients

        projection = best_coefficients @ vertices
        gradient = 2 * (vertices @ projection)
        # For any simplex vector z, grad @ z is at least min(grad).
        gap = max(0.0, float(gradient @ best_coefficients - gradient.min()))
        return best_coefficients, best_value, gap

    return (closest_convex_combination,)


@app.cell
def _(
    budget,
    closest_convex_combination,
    dimension,
    features,
    full_fit,
    full_loss,
    labels,
    mo,
    np,
    residual,
    residual_energy,
    row_count,
    tolerance,
):
    results = []
    witnesses = []

    for _omitted in range(row_count):
        _kept = np.delete(np.arange(row_count), _omitted)
        _design = features[_kept]
        _left, _singular, _ = np.linalg.svd(_design, full_matrices=True)
        assert np.count_nonzero(_singular > tolerance) == dimension
        _kernel = _left[:, -1]
        _equal_shift = np.linalg.lstsq(_design, residual[_kept], rcond=None)[0]
        _equal_predictions = features @ _equal_shift
        _equal_ratio = 1 + float(_equal_predictions @ _equal_predictions) / residual_energy

        _basis_drops = np.flatnonzero(np.abs(_kernel) > tolerance)
        _vertices = []
        for _drop in _basis_drops:
            _basis = np.delete(_kept, _drop)
            _shift = np.linalg.solve(features[_basis], residual[_basis])
            _vertices.append((features @ _shift) / np.sqrt(residual_energy))

        _coefficients, _excess, _gap = closest_convex_combination(np.array(_vertices))

        # Positive convex coefficients map to weights proportional to k_i^2 / lambda_i.
        # Interior coefficients also give a realizable approximation to a boundary fit.
        _interior = np.maximum(_coefficients, 1e-10)
        _interior /= _interior.sum()
        _weights = np.ones(budget)
        _weights[_basis_drops] = _kernel[_basis_drops] ** 2 / _interior
        _weights /= _weights.sum()
        _roots = np.sqrt(_weights)
        _weighted_fit = np.linalg.lstsq(
            _design * _roots[:, None], labels[_kept] * _roots, rcond=None
        )[0]
        _direct_ratio = float(np.mean((labels - features @ _weighted_fit) ** 2) / full_loss)

        results.append(
            {
                "omitted_row": _omitted + 1,
                "equal_weight_ratio": _equal_ratio,
                "weighted_infimum": 1 + _excess,
                "witness_ratio": _direct_ratio,
                "hull_gap": _gap,
            }
        )
        witnesses.append(
            [
                {"row": int(_row + 1), "training_weight": float(_weight)}
                for _row, _weight in zip(_kept, _weights)
            ]
        )

    mo.md("## 3. Compare the loss ratios").callout(kind="info")
    return results, witnesses


@app.cell
def _(mo, results):
    mo.ui.table(
        [
            {
                "Omitted row": item["omitted_row"],
                "Equal weights": round(item["equal_weight_ratio"], 9),
                "Best weighted ratio": round(item["weighted_infimum"], 9),
                "Direct weighted fit": round(item["witness_ratio"], 9),
                "Hull optimality gap": f'{item["hull_gap"]:.2e}',
            }
            for item in results
        ],
        selection=None,
    )
    return


@app.cell
def _(
    deficient_null_spaces,
    deficient_ratio_floor,
    full_loss,
    leverage,
    mo,
    np,
    results,
    tolerance,
    witnesses,
):
    best = min(results, key=lambda item: item["weighted_infimum"])
    best_equal = min(item["equal_weight_ratio"] for item in results)
    full_rank_floor = min(
        item["weighted_infimum"] - item["hull_gap"] for item in results
    )
    best_lower_bound = min(full_rank_floor, deficient_ratio_floor)

    np.testing.assert_allclose(best_equal, 21 / 16, atol=tolerance, rtol=0)
    np.testing.assert_allclose(best["weighted_infimum"], 21 / 20, atol=tolerance, rtol=0)
    np.testing.assert_allclose(best["witness_ratio"], 21 / 20, atol=1e-7, rtol=0)
    assert max(item["hull_gap"] for item in results) < tolerance
    assert deficient_ratio_floor > best["witness_ratio"]

    mo.vstack(
        [
            mo.md(
                f"""
                ### Checks passed

                - **Full-data mean squared error** {full_loss:.9f}.
                - **Leverage** {leverage.min():.9f} to {leverage.max():.9f}.
                - **Best equal-weight deletion** {best_equal:.9f}.
                - **All-support lower bound** {best_lower_bound:.9f}.
                - **Best weighted ratio** {best["weighted_infimum"]:.9f}.
                  Omitting row {best["omitted_row"]} gives a direct weighted
                  fit with ratio {best["witness_ratio"]:.9f}.
                - **Rank-deficient supports** {len(deficient_null_spaces)}
                  checked. Each has lower bound at least
                  {deficient_ratio_floor:.6f} on its loss ratio.

                For this dataset, optimized weights improve the ratio from
                **1.3125** to **1.05**. The lower bound agrees with the
                fitted result to numerical tolerance. The worst-case
                equal-leverage constant remains the quantity to determine.
                """
            ),
            mo.ui.table(
                witnesses[best["omitted_row"] - 1],
                selection=None,
            ),
        ]
    )
    return


@app.cell
def _(csv, io, mo, results):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.download(
        data=_buffer.getvalue().encode("utf-8"),
        filename="test_01_equal_leverage_results.csv",
        mimetype="text/csv",
        label="Download the seven support results",
    )
    return


if __name__ == "__main__":
    app.run()
