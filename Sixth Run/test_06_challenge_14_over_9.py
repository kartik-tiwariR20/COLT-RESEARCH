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
        # Test 06 · Challenge the exact 14/9 example

        Test 05 proved a loss ratio of $14/9$ for the $3+3+1$ example.
        We now test whether that value survives when we split some of
        its repeated directions, and whether a broader family with two
        repeated pairs contains a harder example.

        We use **60 equal-leverage frames**: one exact control, 24 nearby
        perturbations, and 35 broader two-pair configurations. For each
        frame we optimize the training weights across 180 response angles.
        The nearby cases also get a finer grid around the control angle.
        Run all cells on CPU. No input file is needed.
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
        ## Which geometries we test

        Each frame has seven residual directions with the same length
        $\sqrt{2/7}$. The sum of the doubled-angle unit vectors is zero,
        making the frame columns orthonormal and all seven feature
        leverages equal to $5/7$.

        The control has multiplicities $3+3+1$. We detach one member
        from a triple, or one from each triple, and adjust two angles
        so equal leverage is preserved. The broad family uses multiplicities
        $2+2+1+1+1$, which the earlier matrix sweep did not include.

        For each angle we minimize the full-data loss over the weight
        choices on every six-row support. We use the convex hull of
        five-row interpolation fits and check feasibility and optimality
        numerically. A label translation excludes rank-deficient supports.
        """
    )
    return


@app.cell
def _(np):
    def unit_vector(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def close_doubled_directions(first_mass, second_mass, fixed_vectors):
        """Return unit directions whose weighted sum closes the polygon."""
        resultant = np.sum(fixed_vectors, axis=0)
        length = np.linalg.norm(resultant)
        axis = resultant / length
        perpendicular = np.array([-axis[1], axis[0]])
        first_projection = (
            second_mass**2 - first_mass**2 - length**2
        ) / (2 * length)
        offset = np.sqrt(max(0.0, first_mass**2 - first_projection**2))
        first = first_projection * axis + offset * perpendicular
        second = -resultant - first
        return first / first_mass, second / second_mass

    def assemble_frame(groups):
        directions = []
        for vector, count in groups:
            direction = unit_vector(np.arctan2(vector[1], vector[0]) / 2)
            directions.extend([direction] * count)
        return np.sqrt(2 / 7) * np.stack(directions)

    _axis = np.array([1.0, 0.0])
    _first, _second = close_doubled_directions(3, 3, [_axis])
    _control = assemble_frame([(_first, 3), (_second, 3), (_axis, 1)])
    frames = [("331-control", "3+3+1 control", 0.0, _control)]
    _triplet_angle = np.arccos(-1 / 6)

    # Split one row away from one triple, then both triples. Re-close the
    # doubled-angle polygon each time to preserve exact equal leverage.
    for _distance in (-1, -0.5, -0.25, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.25, 0.5, 1):
        _radians = np.deg2rad(_distance)
        _detached = unit_vector(-_triplet_angle + _radians)
        _first, _second = close_doubled_directions(3, 2, [_axis, _detached])
        _groups = [(_first, 3), (_second, 2), (_axis, 1), (_detached, 1)]
        frames.append((f"split-one-{_distance:+.2f}", "3+2+1+1 near control", _distance, assemble_frame(_groups)))

        _other_detached = unit_vector(_triplet_angle - _radians)
        _first, _second = close_doubled_directions(2, 2, [_axis, _detached, _other_detached])
        _groups = [(_first, 2), (_second, 2), (_axis, 1), (_detached, 1), (_other_detached, 1)]
        frames.append((f"split-both-{_distance:+.2f}", "2+2+1+1+1 near control", _distance, assemble_frame(_groups)))

    _rng = np.random.default_rng(202606)
    _count = 0
    while _count < 35:
        _angles = np.sort(_rng.uniform(-np.pi, np.pi, size=2))
        _fixed = [_axis, *(unit_vector(angle) for angle in _angles)]
        if np.linalg.norm(np.sum(_fixed, axis=0)) < 0.1:
            continue
        _first, _second = close_doubled_directions(2, 2, _fixed)
        _groups = [(_first, 2), (_second, 2), *((vector, 1) for vector in _fixed)]
        _group_angles = np.sort([np.arctan2(vector[1], vector[0]) for vector, _ in _groups])
        _separation = np.min(np.diff(np.r_[_group_angles, _group_angles[0] + 2 * np.pi]))
        if _separation < np.deg2rad(0.2):
            continue
        _count += 1
        frames.append(
            (f"two-pair-{_count:02d}", "2+2+1+1+1 broad", None, assemble_frame(_groups))
        )

    assert len(frames) == 60
    return (frames,)


@app.cell
def _(combinations, np):
    rank_tolerance = 1e-9

    def prepare_frame(frame):
        np.testing.assert_allclose(frame.T @ frame, np.eye(2), atol=rank_tolerance)
        features = np.linalg.qr(frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(np.sum(features**2, axis=1), 5 / 7, atol=rank_tolerance)
        support_models = []

        for omitted in range(7):
            kept = np.delete(np.arange(7), omitted)
            left, singular, _ = np.linalg.svd(features[kept], full_matrices=True)
            assert np.count_nonzero(singular > rank_tolerance) == 5
            kernel = left[:, -1]
            drops = np.flatnonzero(np.abs(kernel) > rank_tolerance)
            bases = [np.delete(kept, drop) for drop in drops]
            maps = np.stack(
                [features @ np.linalg.solve(features[basis], frame[basis]) for basis in bases]
            )

            # All interpolation maps agree along the omitted residual row direction.
            anchor = frame[omitted] / np.linalg.norm(frame[omitted])
            transverse = np.array([-anchor[1], anchor[0]])
            common = maps[0] @ anchor
            np.testing.assert_allclose(
                maps @ anchor, np.broadcast_to(common, (len(maps), 7)), atol=1e-8
            )
            spread = maps @ transverse
            faces = []
            for size in range(1, len(maps) + 1):
                for face in combinations(range(len(maps)), size):
                    indices = list(face)
                    first = spread[indices[0]]
                    differences = (spread[indices[1:]] - first).T
                    inverse = np.linalg.pinv(differences) if size > 1 else None
                    faces.append((indices, first, differences, inverse))
            support_models.append((omitted, kept, kernel, drops, anchor, transverse, common, spread, faces))

        return features, support_models

    return prepare_frame, rank_tolerance


@app.cell
def _(np):
    def evaluate_grid(support_models, angles_degrees):
        radians = np.deg2rad(angles_degrees)
        directions = np.column_stack((np.cos(radians), np.sin(radians)))
        support_upper = []
        support_lower = []
        support_coefficients = []

        for _, _, _, _, anchor, transverse, common, spread, faces in support_models:
            along = directions @ anchor
            across = directions @ transverse
            safe_across = np.where(np.abs(across) > 1e-12, across, np.inf)
            shared = along[:, None] * common
            values = np.full(len(directions), np.inf)
            coefficients = np.zeros((len(directions), len(spread)))

            for indices, first, differences, inverse in faces:
                origin = shared + across[:, None] * first
                if inverse is None:
                    face_weights = np.ones((len(directions), 1))
                else:
                    tail = (-origin @ inverse.T) / safe_across[:, None]
                    face_weights = np.column_stack((1 - tail.sum(axis=1), tail))
                feasible = np.all(face_weights >= -1e-9, axis=1)
                weights = np.maximum(face_weights, 0)
                weights /= weights.sum(axis=1, keepdims=True)
                prediction = shared + across[:, None] * (weights @ spread[indices])
                candidate_values = np.sum(prediction**2, axis=1)
                improved = feasible & (candidate_values < values)
                values[improved] = candidate_values[improved]
                coefficients[improved] = 0
                coefficients[np.ix_(improved, indices)] = weights[improved]

            prediction = shared + across[:, None] * (coefficients @ spread)
            gradient = 2 * across[:, None] * (prediction @ spread.T)
            gaps = np.maximum(0, np.sum(gradient * coefficients, axis=1) - gradient.min(axis=1))
            support_upper.append(1 + values)
            support_lower.append(1 + np.maximum(0, values - gaps))
            support_coefficients.append(coefficients)

        upper = np.stack(support_upper)
        lower = np.stack(support_lower)
        return upper, lower, support_coefficients

    return (evaluate_grid,)


@app.cell
def _(combinations, np, rank_tolerance):
    def make_label_shift(features):
        # A minimum-norm fit lies in the retained feature row span.
        null_spaces = []
        for size in range(1, 7):
            for indices in combinations(range(7), size):
                _, singular, right = np.linalg.svd(features[list(indices)], full_matrices=True)
                rank = np.count_nonzero(singular > rank_tolerance)
                if rank < 5:
                    null_spaces.append(right[rank:])

        directions = np.random.default_rng(202604).normal(size=(64, 5))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances = np.min(
            [np.linalg.norm(directions @ null.T, axis=1) for null in null_spaces],
            axis=0,
        )
        index = int(np.argmax(distances))
        assert distances[index] > rank_tolerance
        shift = 2 * directions[index] / distances[index]
        floor = 1 + min(float(np.linalg.norm(null @ shift) ** 2) for null in null_spaces)
        return shift, floor

    return (make_label_shift,)


@app.cell
def _(evaluate_grid, frames, make_label_shift, np, prepare_frame):
    prepared = []
    for _identifier, _pattern, _parameter, _frame in frames:
        _features, _models = prepare_frame(_frame)
        _shift, _floor = make_label_shift(_features)
        _angles = np.arange(180, dtype=float)
        if "near control" in _pattern:
            _angles = np.unique(
                np.r_[_angles, np.round(np.arange(-1, 1.01, 0.05) % 180, 8)]
            )
        _upper, _lower, _ = evaluate_grid(_models, _angles)
        assert np.max(_upper - _lower) < 1e-7
        _angle_bounds = np.minimum(_lower.min(axis=0), _floor)
        _peak = int(np.argmax(_angle_bounds))
        prepared.append(
            {
                "frame_id": _identifier,
                "pattern": _pattern,
                "frame_parameter_degrees": _parameter,
                "frame": _frame,
                "features": _features,
                "models": _models,
                "shift": _shift,
                "rank_deficient_floor": _floor,
                "coarse_angle_degrees": float(_angles[_peak]),
                "coarse_lower_bound": float(_angle_bounds[_peak]),
                "coarse_angles": _angles,
                "coarse_scores": _angle_bounds,
            }
        )
    _control_upper, _control_lower, _ = evaluate_grid(
        prepared[0]["models"], np.array([0.0])
    )
    np.testing.assert_allclose(_control_upper.min(), 14 / 9, rtol=0, atol=1e-8)
    np.testing.assert_allclose(_control_upper, _control_lower, rtol=0, atol=1e-8)
    return (prepared,)


@app.cell
def _(evaluate_grid, np, prepared):
    _by_coarse = sorted(prepared, key=lambda row: row["coarse_lower_bound"], reverse=True)
    _refine_ids = {row["frame_id"] for row in _by_coarse[:12]}
    frame_results = []

    for _row in prepared:
        _refine = _row["frame_id"] in _refine_ids
        if _refine:
            _scores = _row["coarse_scores"]
            _peaks = np.flatnonzero((_scores >= np.roll(_scores, 1)) & (_scores >= np.roll(_scores, -1)))
            _peaks = sorted(_peaks, key=lambda index: _scores[index], reverse=True)[:4]
            _centers = _row["coarse_angles"][_peaks]
            _windows = [np.arange(center - 1, center + 1.01, 0.02) for center in _centers]
            _grid = np.unique(
                np.r_[_row["coarse_angle_degrees"], np.round(np.concatenate(_windows) % 180, 8)]
            )
        else:
            _grid = np.array([_row["coarse_angle_degrees"]])

        _upper, _lower, _coefficients = evaluate_grid(_row["models"], _grid)
        assert np.max(_upper - _lower) < 1e-7
        _bound = np.minimum(_lower.min(axis=0), _row["rank_deficient_floor"])
        _best = int(np.argmax(_bound))
        _support = int(np.argmin(_upper[:, _best]))
        _record = {
            "frame_id": _row["frame_id"],
            "pattern": _row["pattern"],
            "frame_parameter_degrees": _row["frame_parameter_degrees"],
            "coarse_angle_degrees": _row["coarse_angle_degrees"],
            "coarse_lower_bound": _row["coarse_lower_bound"],
            "refined": _refine,
            "best_angle_degrees": float(_grid[_best]),
            "weighted_lower_bound": float(_bound[_best]),
            "weighted_hull_ratio": float(_upper[_support, _best]),
            "omitted_row": _support + 1,
            "doubled_row_angles_degrees": ";".join(
                f"{angle:.12f}"
                for angle in np.rad2deg(2 * np.arctan2(_row["frame"][:, 1], _row["frame"][:, 0]))
            ),
            "rank_deficient_floor": _row["rank_deficient_floor"],
        }
        frame_results.append((_record, _coefficients[_support][_best]))

    frame_results.sort(key=lambda entry: entry[0]["weighted_lower_bound"], reverse=True)
    return (frame_results,)


@app.cell
def _(frame_results, np, prepared):
    winner, _convex_weights = next(
        (item, coefficients) for item, coefficients in frame_results
        if item["frame_id"] != "331-control"
    )
    _row = next(row for row in prepared if row["frame_id"] == winner["frame_id"])
    _, _kept, _kernel, _drops, *_ = _row["models"][winner["omitted_row"] - 1]
    _angle = np.deg2rad(winner["best_angle_degrees"])
    _residual = _row["frame"] @ np.array([np.cos(_angle), np.sin(_angle)])
    _features = _row["features"]
    _labels = _features @ _row["shift"] + _residual
    _interior = np.maximum(_convex_weights, 1e-10)
    _interior /= _interior.sum()
    _weights = np.ones(6)
    _weights[_drops] = _kernel[_drops] ** 2 / _interior
    _weights /= _weights.sum()
    _roots = np.sqrt(_weights)
    _fit = np.linalg.lstsq(_features[_kept] * _roots[:, None], _labels[_kept] * _roots, rcond=None)[0]
    _error = _labels - _features @ _fit
    direct_ratio = float(_error @ _error) / float(_residual @ _residual)
    np.testing.assert_allclose(direct_ratio, winner["weighted_hull_ratio"], rtol=0, atol=1e-7)
    return direct_ratio, winner


@app.cell
def _(csv, direct_ratio, frame_results, io, mo, winner):
    _reference = 14 / 9
    _change = winner["weighted_lower_bound"] - _reference
    _verdict = (
        "This sampled candidate exceeds the exact 14/9 control."
        if _change > 1e-8
        else "No new candidate in this sweep exceeded the exact 14/9 control."
    )
    _rows = [record for record, _ in frame_results]
    _strongest_by_pattern = {}
    for _row in _rows:
        _strongest_by_pattern.setdefault(_row["pattern"], _row)
    _summary = [
        {
            "Pattern": row["pattern"],
            "Best frame": row["frame_id"],
            "Angle": round(row["best_angle_degrees"], 5),
            "Weighted ratio": round(row["weighted_lower_bound"], 9),
        }
        for row in _strongest_by_pattern.values()
    ]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(_rows[0]))
    _writer.writeheader()
    _writer.writerows(_rows)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Exact control** · $14/9$.
                - **Strongest non-control frame** · {winner["frame_id"]} ({winner["pattern"]}).
                - **Residual angle** · {winner["best_angle_degrees"]:.4f}°.
                - **All-support numerical lower bound** · **{winner["weighted_lower_bound"]:.9f}**.
                - **Direct weighted fit** · **{direct_ratio:.9f}**.
                  It omits row {winner["omitted_row"]}.

                {_verdict} The table shows the strongest sampled case
                in each family. This search covers finitely many frames
                and response angles, so it does not prove a universal
                upper bound.
                """
            ),
            mo.ui.table(_summary, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_06_perturbation_results.csv",
                mimetype="text/csv",
                label="Download results for all 60 frames",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
