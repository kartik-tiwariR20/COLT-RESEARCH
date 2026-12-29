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
        # Test 02 · Search 60 equal-leverage response directions

        **Question.** Can the same seven-row feature matrix from Test 01
        give a harder example when we change the outputs?

        We keep five features, a budget of six rows, and leverage $5/7$
        on all seven rows. We rotate the unit residual through 60 angles
        from 0° through 177°, in 3° steps. The 0° case repeats Test 01.

        For each angle, we first let the selector choose its best omitted
        row and training weights. We then look for the angle where that
        best fit has the highest full-data loss ratio. Each reported
        candidate includes numerical lower and upper bounds covering
        every allowed support.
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
        ## What stays fixed and what changes

        The two columns of $B$ are an orthonormal basis for the residual
        space. The feature matrix $X$ is an orthonormal basis for the
        perpendicular space. Each response is
        $y(	heta)=Xw^star+B(cos	heta,sin	heta)^	op$.
        Changing the angle changes the labels and their residuals.
        The feature matrix and leverage scores stay fixed.

        The label shift $Xw^star$ makes every rank-deficient fit have a
        loss ratio of at least 5 for every angle. With orthonormal columns
        in $X$ and a unit residual, this follows from the squared distance
        from $w^star$ to each proper selected row span.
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
        frame,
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
def _(dimension, features, np, row_count, tolerance):
    six_row_designs = []
    for _omitted in range(row_count):
        _kept = np.delete(np.arange(row_count), _omitted)
        _left, _singular, _right = np.linalg.svd(features[_kept], full_matrices=True)
        assert np.count_nonzero(_singular > tolerance) == dimension
        _kernel = _left[:, -1]
        _basis_drops = np.flatnonzero(np.abs(_kernel) > tolerance)
        _bases = [np.delete(_kept, _drop) for _drop in _basis_drops]
        six_row_designs.append((_omitted, _kept, _kernel, _basis_drops, _bases))
    return (six_row_designs,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Evaluate the selector at each angle

        For each six-row support, the closure of its weighted least-squares
        fits is the convex hull of the interpolation fits from its
        independent five-row subsets. This is the adjacent-basis result
        of Zhang (2026, Lemma G.2).

        We minimize squared prediction change on each hull. A first-order
        bound on the hull gives a numerical lower bound for every
        reweighting. We take the minimum across supports, include the
        separate bound for rank-deficient supports, and check the upper
        bound with an actual positive-weight fit.
        """
    )
    return


@app.cell
def _(
    budget,
    closest_convex_combination,
    deficient_ratio_floor,
    features,
    frame,
    full_fit,
    np,
    six_row_designs,
    tolerance,
):
    angle_results = []

    for _degrees in range(0, 180, 3):
        _angle = np.deg2rad(_degrees)
        _residual = frame @ np.array([np.cos(_angle), np.sin(_angle)])
        _energy = float(_residual @ _residual)
        _response = features @ full_fit + _residual
        _support_results = []

        for _omitted, _kept, _kernel, _basis_drops, _bases in six_row_designs:
            _design = features[_kept]
            _equal_shift = np.linalg.lstsq(_design, _residual[_kept], rcond=None)[0]
            _equal_prediction_change = features @ _equal_shift
            _equal_ratio = 1 + float(_equal_prediction_change @ _equal_prediction_change) / _energy
            _vertices = np.stack(
                [
                    (features @ np.linalg.solve(features[_basis], _residual[_basis]))
                    / np.sqrt(_energy)
                    for _basis in _bases
                ]
            )
            _coefficients, _excess, _gap = closest_convex_combination(_vertices)

            _interior = np.maximum(_coefficients, 1e-10)
            _interior /= _interior.sum()
            _weights = np.ones(budget)
            _weights[_basis_drops] = _kernel[_basis_drops] ** 2 / _interior
            _weights /= _weights.sum()
            _roots = np.sqrt(_weights)
            _fit = np.linalg.lstsq(
                _design * _roots[:, None], _response[_kept] * _roots, rcond=None
            )[0]
            _error = _response - features @ _fit
            _witness_ratio = float(_error @ _error) / _energy

            _support_results.append(
                {
                    "omitted_row": _omitted + 1,
                    "equal_ratio": _equal_ratio,
                    "hull_ratio": 1 + _excess,
                    "hull_gap": _gap,
                    "witness_ratio": _witness_ratio,
                }
            )

        _winner = min(_support_results, key=lambda row: row["witness_ratio"])
        _lower_bound = min(
            deficient_ratio_floor,
            min(row["hull_ratio"] - row["hull_gap"] for row in _support_results),
        )
        angle_results.append(
            {
                "angle_degrees": _degrees,
                "best_equal_weight_ratio": min(row["equal_ratio"] for row in _support_results),
                "weighted_lower_bound": _lower_bound,
                "weighted_witness_ratio": _winner["witness_ratio"],
                "witness_omitted_row": _winner["omitted_row"],
                "max_support_hull_gap": max(row["hull_gap"] for row in _support_results),
            }
        )

    assert len(angle_results) == 60
    assert max(row["max_support_hull_gap"] for row in angle_results) < tolerance
    assert max(
        abs(row["weighted_witness_ratio"] - row["weighted_lower_bound"])
        for row in angle_results
    ) < 1e-7
    np.testing.assert_allclose(
        angle_results[0]["weighted_witness_ratio"], 1.05, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        angle_results[0]["best_equal_weight_ratio"], 1.3125, atol=tolerance, rtol=0
    )
    return (angle_results,)


@app.cell
def _(angle_results, deficient_ratio_floor, leverage, mo):
    _highest_lower_bound = max(row["weighted_lower_bound"] for row in angle_results)
    # Show the first angle when values agree to numerical precision.
    _hardest = next(
        row for row in angle_results
        if row["weighted_lower_bound"] >= _highest_lower_bound - 1e-9
    )
    _ranked = sorted(
        angle_results, key=lambda row: (-round(row["weighted_lower_bound"], 9), row["angle_degrees"])
    )
    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Test 01 reproduced at 0°** · Weighted ratio **1.05**.
                - **Hardest angle in this sweep** · **{_hardest["angle_degrees"]}°**.
                - **Weighted ratio at that angle** · **{_hardest["weighted_witness_ratio"]:.9f}**.
                - **All-support lower bound** · **{_hardest["weighted_lower_bound"]:.9f}**.
                - **Gain over the Test 01 lower bound** · **{_hardest["weighted_lower_bound"] - 1.05:+.9f}**.
                - **Leverage and rank checks** · All leverages equal
                  {leverage[0]:.9f}. Rank-deficient supports have ratio
                  at least {deficient_ratio_floor:.6f}.

                The table shows the ten hardest sampled angles. This
                sweep can suggest a stronger lower-bound construction.
                It does not cover unsampled angles or other feature matrices.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Angle (degrees)": row["angle_degrees"],
                        "Best equal weights": round(row["best_equal_weight_ratio"], 9),
                        "Weighted lower bound": round(row["weighted_lower_bound"], 9),
                        "Direct weighted fit": round(row["weighted_witness_ratio"], 9),
                        "Omitted row": row["witness_omitted_row"],
                    }
                    for row in _ranked[:10]
                ],
                selection=None,
            ),
        ]
    )
    return


@app.cell
def _(angle_results, csv, io, mo):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(angle_results[0]))
    _writer.writeheader()
    _writer.writerows(angle_results)
    mo.download(
        data=_buffer.getvalue().encode("utf-8"),
        filename="test_02_residual_sweep_results.csv",
        mimetype="text/csv",
        label="Download all 60 angle results",
    )
    return


if __name__ == "__main__":
    app.run()
