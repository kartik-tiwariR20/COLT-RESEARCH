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
        # Test 03 · Refine the hardest response direction

        Test 02 found a ratio of about **1.20206** at **66° and 114°**
        on a 3° grid. This run keeps the same seven equal-leverage feature
        rows and bounds the best selection ratio over **all** response
        angles on that feature matrix, including angles between grid points.

        For each angle, the selector still gets to choose which row to omit
        and how to weight the retained rows. The search then finds the angle
        that makes the selector's best fit as bad as possible.

        Run all cells on CPU. The notebook generates its own inputs.
        """
    )
    return


@app.cell
def _():
    import csv
    import heapq
    import io
    from itertools import combinations

    import numpy as np

    return combinations, csv, heapq, io, np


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
        deficient_ratio_floor,
        dimension,
        features,
        frame,
        full_fit,
        leverage,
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
def _(features, frame, np, six_row_designs):
    support_maps = []
    for _omitted, _kept, _kernel, _drops, _bases in six_row_designs:
        # Each interpolation fit changes the full-data predictions by A @ u,
        # where u is the two-dimensional unit vector defining the residual.
        _maps = np.stack(
            [features @ np.linalg.solve(features[basis], frame[basis]) for basis in _bases]
        )
        support_maps.append((_omitted, _kept, _kernel, _drops, _maps))
    return (support_maps,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## How the interval bounds work

        At a sampled angle we minimize the prediction error over the convex
        hull of interpolation fits on each six-row support. A first-order
        bound on each hull gives a lower bound on the best selection ratio
        at that angle. The separate rank-deficient bound covers smaller
        supports that fail to span the feature space.

        On an entire angle interval, we can reuse a fixed convex
        combination from one of its sampled angles. Its prediction change
        is $A(cos	heta,sin	heta)^	op$. The squared norm has the form
        $c+acos(2	heta)+bsin(2	heta)$. Its maximum on the interval is
        obtained by checking the endpoints and any interior peak.
        That maximum gives an upper bound because the selector can always
        do at least as well as the fixed choice.

        We split the interval with the highest remaining upper bound until
        the full search bracket is narrow enough. The bounds are evaluated
        in floating point. They are evidence for an exact construction and
        a proof, rather than a symbolic certificate.
        """
    )
    return


@app.cell
def _(closest_convex_combination, deficient_ratio_floor, np, support_maps):
    def evaluate_angle(angle):
        unit = np.array([np.cos(angle), np.sin(angle)])
        support_results = []
        for index, (omitted, kept, kernel, drops, maps) in enumerate(support_maps):
            coefficients, excess, gap = closest_convex_combination(maps @ unit)
            support_results.append(
                {
                    "support_index": index,
                    "omitted_row": omitted + 1,
                    "ratio": 1 + excess,
                    "gap": gap,
                    "coefficients": coefficients,
                    "linear_map": np.einsum("i,ijk->jk", coefficients, maps),
                }
            )
        best = min(support_results, key=lambda row: row["ratio"])
        return {
            "angle": angle,
            "lower_bound": min(
                deficient_ratio_floor, min(row["ratio"] - row["gap"] for row in support_results)
            ),
            "best": best,
            "support_results": support_results,
        }

    def interval_policy_upper(linear_map, left, right):
        quadratic = linear_map.T @ linear_map
        mean = (quadratic[0, 0] + quadratic[1, 1]) / 2
        cosine = (quadratic[0, 0] - quadratic[1, 1]) / 2
        sine = quadratic[0, 1]
        peak = (np.arctan2(sine, cosine) / 2) % np.pi
        candidates = [left, right]
        if left <= peak <= right:
            candidates.append(peak)
        return 1 + max(
            mean + cosine * np.cos(2 * angle) + sine * np.sin(2 * angle)
            for angle in candidates
        )

    return evaluate_angle, interval_policy_upper


@app.cell
def _(evaluate_angle, heapq, interval_policy_upper, np):
    requested_width = 1e-7
    max_splits = 4000
    rounding_margin = 1e-10
    angle_cache = {}
    _pending = []
    _serial = 0

    def sample(angle):
        if angle not in angle_cache:
            angle_cache[angle] = evaluate_angle(angle)
        return angle_cache[angle]

    def push_interval(left, right, serial):
        midpoint = (left + right) / 2
        policies = [sample(point)["best"]["linear_map"] for point in (left, midpoint, right)]
        upper = min(interval_policy_upper(policy, left, right) for policy in policies)
        heapq.heappush(_pending, (-upper - rounding_margin, serial, left, right))
        return serial + 1

    _grid = np.linspace(0, np.pi, 61)
    for _left, _right in zip(_grid[:-1], _grid[1:]):
        _serial = push_interval(float(_left), float(_right), _serial)

    _sample_lower = max(item["lower_bound"] for item in angle_cache.values())
    split_count = 0
    while -_pending[0][0] - (_sample_lower - rounding_margin) > requested_width:
        if split_count >= max_splits:
            break
        _, _, _left, _right = heapq.heappop(_pending)
        _midpoint = (_left + _right) / 2
        _serial = push_interval(_left, _midpoint, _serial)
        _serial = push_interval(_midpoint, _right, _serial)
        _sample_lower = max(
            _sample_lower,
            sample((_left + _midpoint) / 2)["lower_bound"],
            sample((_midpoint + _right) / 2)["lower_bound"],
        )
        split_count += 1

    hardest = max(angle_cache.values(), key=lambda item: (item["lower_bound"], -item["angle"]))
    global_lower = hardest["lower_bound"] - rounding_margin
    global_upper = -_pending[0][0]
    np.testing.assert_allclose(sample(0.0)["best"]["ratio"], 1.05, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        sample(float(np.deg2rad(66)))["best"]["ratio"], 1.20206077113794, rtol=0, atol=1e-8
    )
    assert global_upper >= global_lower
    assert global_lower >= 1.2020607
    return angle_cache, global_lower, global_upper, hardest, requested_width, split_count


@app.cell
def _(budget, features, frame, full_fit, hardest, np, support_maps):
    _unit = np.array([np.cos(hardest["angle"]), np.sin(hardest["angle"])])
    _residual = frame @ _unit
    _response = features @ full_fit + _residual
    _best = hardest["best"]
    _, _kept, _kernel, _drops, _maps = support_maps[_best["support_index"]]
    _coefficients = np.maximum(_best["coefficients"], 1e-10)
    _coefficients /= _coefficients.sum()
    _weights = np.ones(budget)
    _weights[_drops] = _kernel[_drops] ** 2 / _coefficients
    _weights /= _weights.sum()
    _roots = np.sqrt(_weights)
    _fit = np.linalg.lstsq(
        features[_kept] * _roots[:, None], _response[_kept] * _roots, rcond=None
    )[0]
    _error = _response - features @ _fit
    direct_ratio = float(_error @ _error) / float(_residual @ _residual)
    np.testing.assert_allclose(direct_ratio, _best["ratio"], rtol=0, atol=1e-7)
    witness_weights = [
        {"row": int(row + 1), "training_weight": float(weight)}
        for row, weight in zip(_kept, _weights)
    ]
    return direct_ratio, witness_weights


@app.cell
def _(
    angle_cache,
    csv,
    direct_ratio,
    global_lower,
    global_upper,
    hardest,
    io,
    mo,
    np,
    requested_width,
    split_count,
    witness_weights,
):
    _width = global_upper - global_lower
    _status = "Target width reached." if _width <= requested_width else "Split budget reached."
    _display = mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Hardest angle found** · {np.rad2deg(hardest["angle"]):.8f}°.
                - **Fixed-matrix maximum is bracketed by** ·
                  **{global_lower:.10f} to {global_upper:.10f}**.
                - **Bracket width** · {_width:.2e}. {_status}
                - **Direct weighted fit at that angle** · {direct_ratio:.10f}.
                  It omits row {hardest["best"]["omitted_row"]}.
                - **Search size** · {len(angle_cache)} sampled angles,
                  {split_count} interval splits.

                The bracket covers all response angles on the original
                Test 01 feature matrix. Other equal-leverage matrices
                could give larger ratios.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Omitted row": row["omitted_row"],
                        "Best weighted ratio": round(row["ratio"], 10),
                        "Hull gap": f'{row["gap"]:.2e}',
                    }
                    for row in hardest["support_results"]
                ],
                selection=None,
            ),
            mo.ui.table(witness_weights, selection=None),
        ]
    )

    _rows = [
        {
            "angle_degrees": float(np.rad2deg(item["angle"])),
            "all_support_lower_bound": item["lower_bound"],
            "weighted_hull_ratio": item["best"]["ratio"],
            "best_omitted_row": item["best"]["omitted_row"],
            "fixed_frame_max_lower_bound": global_lower,
            "fixed_frame_max_upper_bound": global_upper,
        }
        for item in sorted(angle_cache.values(), key=lambda item: item["angle"])
    ]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(_rows[0]))
    _writer.writeheader()
    _writer.writerows(_rows)
    _download = mo.download(
        data=_buffer.getvalue().encode("utf-8"),
        filename="test_03_angle_refinement_results.csv",
        mimetype="text/csv",
        label="Download sampled angles and final bracket",
    )
    mo.vstack([_display, _download])
    return


if __name__ == "__main__":
    app.run()
