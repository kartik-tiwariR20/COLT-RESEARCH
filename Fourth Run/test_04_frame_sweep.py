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
        # Test 04 · Search across equal-leverage feature matrices

        Test 03 found a maximum near **1.2074322** for the original
        seven-row feature matrix. Here we change the feature matrix as
        well as the outputs. All cases still have five features, one
        output, and seven leverage scores equal to $5/7$.

        We build **60 feature matrices**, including the original.
        For each matrix we evaluate 180 residual angles at 1° spacing.
        We then revisit the eight strongest matrices, refining the
        strongest sampled angles and checking the winning fit directly.
        Use a CPU and run all cells. No input file is needed.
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
        ## How the feature matrices are built

        Each matrix comes from a two-dimensional residual frame $B$.
        Its seven rows have length $sqrt{2/7}$. The squared cosines and
        sines of the row directions sum to $7/2$ each, with zero
        cross term. Thus $B$ has orthonormal columns and the feature
        matrix, an orthonormal basis for the perpendicular space,
        has seven equal leverage scores.

        We impose these identities by making the seven unit vectors at
        **twice** the row angles sum to zero. Repeating directions in
        groups lets us explore structured cases that random matrices
        can miss. The four patterns are $3+2+2$, $3+3+1$,
        $3+2+1+1$, and $2+2+2+1$.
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

    _baseline = np.sqrt(2 / 7) * np.array(
        [[1, 0]] * 3
        + [[1 / np.sqrt(8), np.sqrt(7 / 8)]] * 2
        + [[1 / np.sqrt(8), -np.sqrt(7 / 8)]] * 2
    )
    frames = [("baseline", "3+2+2", None, _baseline)]

    _axis = np.array([1.0, 0.0])
    _first, _second = close_doubled_directions(3, 3, [_axis])
    frames.append(("331", "3+3+1", None, assemble_frame([(_first, 3), (_second, 3), (_axis, 1)])))

    for _index, _degrees in enumerate(np.linspace(2, 58, 29), start=1):
        _angle = np.deg2rad(_degrees)
        _fixed = [unit_vector(_angle), unit_vector(-_angle)]
        _first, _second = close_doubled_directions(3, 2, _fixed)
        _groups = [(_first, 3), (_second, 2), (_fixed[0], 1), (_fixed[1], 1)]
        frames.append((f"3211-{_index:02d}", "3+2+1+1", float(_degrees), assemble_frame(_groups)))

    for _index, _degrees in enumerate(np.linspace(5, 175, 29), start=1):
        _singleton = unit_vector(np.deg2rad(_degrees))
        _first, _second = close_doubled_directions(2, 2, [2 * _axis, _singleton])
        _groups = [(_first, 2), (_second, 2), (_axis, 2), (_singleton, 1)]
        frames.append((f"2221-{_index:02d}", "2+2+2+1", float(_degrees), assemble_frame(_groups)))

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
                "coarse_scores": _angle_bounds,
            }
        )
    _baseline_upper, _baseline_lower, _ = evaluate_grid(
        prepared[0]["models"], np.array([0.0, 66.76963806152344])
    )
    np.testing.assert_allclose(
        _baseline_upper.min(axis=0), [1.05, 1.20743218327116], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(_baseline_upper, _baseline_lower, rtol=0, atol=1e-8)
    return (prepared,)


@app.cell
def _(evaluate_grid, np, prepared):
    _by_coarse = sorted(prepared, key=lambda row: row["coarse_lower_bound"], reverse=True)
    _refine_ids = {row["frame_id"] for row in _by_coarse[:8]}
    frame_results = []

    for _row in prepared:
        _refine = _row["frame_id"] in _refine_ids
        if _refine:
            _scores = _row["coarse_scores"]
            _peaks = np.flatnonzero((_scores >= np.roll(_scores, 1)) & (_scores >= np.roll(_scores, -1)))
            _peaks = sorted(_peaks, key=lambda index: _scores[index], reverse=True)[:4]
            _grid = np.unique(
                np.round(np.concatenate([np.arange(peak - 1, peak + 1.01, 0.02) for peak in _peaks]) % 180, 8)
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
            "rank_deficient_floor": _row["rank_deficient_floor"],
        }
        frame_results.append((_record, _coefficients[_support][_best]))

    frame_results.sort(key=lambda entry: entry[0]["weighted_lower_bound"], reverse=True)
    return (frame_results,)


@app.cell
def _(frame_results, np, prepared):
    winner, _convex_weights = frame_results[0]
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
    _prior = 1.2074322291930446
    _change = winner["weighted_lower_bound"] - _prior
    _verdict = (
        "This candidate exceeds the Test 03 upper bound for its original feature matrix."
        if _change > 1e-8
        else "This sweep did not find a candidate above the Test 03 bracket."
    )
    _rows = [record for record, _ in frame_results]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(_rows[0]))
    _writer.writeheader()
    _writer.writerows(_rows)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Strongest frame** · {winner["frame_id"]} ({winner["pattern"]}).
                - **Residual angle** · {winner["best_angle_degrees"]:.4f}°.
                - **All-support numerical lower bound** · **{winner["weighted_lower_bound"]:.9f}**.
                - **Direct weighted fit** · **{direct_ratio:.9f}**.
                  It omits row {winner["omitted_row"]}.

                {_verdict} The search covers sampled matrices and angles.
                A candidate can support a stronger worst-case lower bound
                once we certify the construction and its optimal selection.
                """
            ),
            mo.ui.table(_rows[:10], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_04_frame_sweep_results.csv",
                mimetype="text/csv",
                label="Download results for all 60 frames",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## A hand-check for the strongest candidate

        The $3+3+1$ frame at angle 0° has two groups of three rows
        with residual energy $5/42$ per row. Omitting a row from either
        triple forces the other two fitted residuals in that triple
        to vanish. The reason is that the weighted residual vector
        belongs to the two-dimensional residual space and is zero at
        the omitted row. The identical row directions force the same
        zero on the two retained rows.

        Let $H=XX^	op$. The sum of the two forced prediction changes is
        $2sqrt{5/42}$. The squared length of the projection by $H$ of
        the corresponding two-row indicator is $6/7$. Cauchy–Schwarz
        therefore gives squared prediction change at least
        $(2sqrt{5/42})^2/(6/7)=5/9$.

        Omitting the singleton instead forces the weighted residuals of
        the two triples to have opposite signs, or both to vanish.
        At least one triple therefore has nonpositive fitted residuals.
        Applying the same indicator argument to that triple gives
        squared prediction change at least
        $(3sqrt{5/42})^2/(3/7)=5/2$.

        The label translation excludes improvements from rank-deficient
        fits. Smaller full-rank supports are covered by adding rows
        with weights tending to zero. This gives a lower bound of
        $1+5/9=14/9$ on the best selection ratio for this concrete
        instance. The notebook checks the matching weighted fit numerically.
        """
    )
    return


if __name__ == "__main__":
    app.run()
