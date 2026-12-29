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
        # Test 08 · Is it enough to omit an extreme direction?

        Test 07 proved that the original $3+3+1$ frame cannot do worse
        than $14/9$ for any response. We now test a possible route to a
        universal bound: restrict the selector to the two outermost
        residual directions, then compare with all seven omissions.

        We use **60 equal-leverage frames** across the five multiplicity
        patterns that can have repeated directions at both ends. We
        check a half-degree angle grid and the exact zero-residual
        directions. Run all cells on CPU. No input file is needed.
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
        ## Fixed-size equal-leverage setup

        Each example has seven rows, five features, and a budget of six
        selected rows. We generate the feature space from a planar
        residual frame with orthonormal columns and equal row norms.

        A direction can repeat at most three times. Four equal residual
        rows would contribute $4(2/7)>1$ along that direction, violating
        orthonormality. With two repeated directions and seven rows,
        this leaves multiplicity patterns $3+3+1$, $3+2+2$, $3+2+1+1$,
        $2+2+2+1$, and $2+2+1+1+1$.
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
    while _count < 14:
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

    _baseline = np.sqrt(2 / 7) * np.array(
        [[1, 0]] * 3
        + [[1 / np.sqrt(8), np.sqrt(7 / 8)]] * 2
        + [[1 / np.sqrt(8), -np.sqrt(7 / 8)]] * 2
    )
    frames.append(("322-baseline", "3+2+2", None, _baseline))

    for _index, _degrees in enumerate(np.linspace(5, 55, 10), start=1):
        _angle = np.deg2rad(_degrees)
        _fixed = [unit_vector(_angle), unit_vector(-_angle)]
        _first, _second = close_doubled_directions(3, 2, _fixed)
        _groups = [(_first, 3), (_second, 2), (_fixed[0], 1), (_fixed[1], 1)]
        frames.append((f"3211-wide-{_index:02d}", "3+2+1+1 broad", float(_degrees), assemble_frame(_groups)))

    for _index, _degrees in enumerate(np.linspace(8, 172, 10), start=1):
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

    return (prepare_frame,)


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
def _(mo):
    mo.md(
        r"""
        ## What makes a response hard?

        If a residual is zero, omit that row. The remaining feature rows
        still have full rank, and the full-data model still satisfies their
        normal equations.

        Otherwise orient each planar residual row so its inner product with
        the response direction is positive. The oriented rows lie in one
        open half-plane. If either end of their angular ordering occurs
        only once, omit that row. A vector perpendicular to it gives the
        same sign pattern as the full residual on the retained rows, so
        positive training weights recover the full fit.

        Thus a hard response needs repeated directions at **both** ends.
        We compare the best fit obtained by omitting one of those two
        extreme directions with the best fit across all seven omissions.

        We also test a simpler construction. When omitting an extreme row,
        its retained partners must have fitted residual zero. We project
        onto those constraints and check the other residual signs. When
        the signs agree, this projection gives a feasible fit or its limit.
        """
    )
    return


@app.cell
def _(np):
    def geometry_at_angles(frame, angles_degrees):
        radians = np.deg2rad(angles_degrees)
        directions = np.column_stack((np.cos(radians), np.sin(radians)))
        perpendicular = np.column_stack((-directions[:, 1], directions[:, 0]))
        residuals = directions @ frame.T
        signed_cross = (perpendicular @ frame.T) * np.sign(residuals)
        angular_order = np.arctan2(signed_cross, np.abs(residuals))
        lowest = angular_order.argmin(axis=1)
        highest = angular_order.argmax(axis=1)
        low_count = np.sum(
            np.abs(angular_order - angular_order.min(axis=1, keepdims=True)) <= 1e-8, axis=1
        )
        high_count = np.sum(
            np.abs(angular_order - angular_order.max(axis=1, keepdims=True)) <= 1e-8, axis=1
        )
        zero_residual = np.min(np.abs(residuals), axis=1) <= 1e-10
        hard_region = ~zero_residual & (low_count > 1) & (high_count > 1)
        return residuals, angular_order, lowest, highest, hard_region, zero_residual

    def projection_score(feature_projector, residual, angles, omitted):
        partners = np.flatnonzero(np.abs(angles - angles[omitted]) <= 1e-8)
        partners = partners[partners != omitted]
        signed_indicator = np.zeros(7)
        signed_indicator[partners] = np.sign(residual[partners])
        norm_factor = 1 - 2 * len(partners) / 7
        change = (abs(residual[omitted]) / norm_factor) * feature_projector @ signed_indicator
        fitted = (residual - change) * np.sign(residual)
        retained = np.delete(np.arange(7), omitted)
        if np.min(fitted[retained]) < -1e-9:
            return None
        assert np.max(np.abs(fitted[partners]), initial=0.0) < 1e-8
        return 1 + float(change @ change)

    return geometry_at_angles, projection_score


@app.cell
def _(evaluate_grid, frames, geometry_at_angles, np, prepare_frame, projection_score):
    threshold = 14 / 9
    frame_results = []

    for _identifier, _pattern, _parameter, _frame in frames:
        _features, _models = prepare_frame(_frame)
        _projector = _features @ _features.T
        _zero_angles = (np.rad2deg(np.arctan2(_frame[:, 1], _frame[:, 0])) + 90) % 180
        _angles = np.unique(np.r_[np.arange(0, 180, 0.5), _zero_angles])
        _upper, _lower, _ = evaluate_grid(_models, _angles)
        assert np.max(_upper - _lower) < 5e-7
        _all = _upper.min(axis=0)
        _residuals, _order, _low, _high, _hard, _zero = geometry_at_angles(_frame, _angles)
        _samples = np.arange(len(_angles))
        _extremes = np.minimum(_upper[_low, _samples], _upper[_high, _samples])
        _extremes[_zero] = 1
        assert np.max(np.abs(_all[~_hard] - 1), initial=0.0) < 1e-7
        assert np.max(np.abs(_extremes[~_hard] - 1), initial=0.0) < 1e-7
        assert np.min(_extremes - _all) > -1e-7

        _projection_count = 0
        _projection_ratios = []
        for _index in np.flatnonzero(_hard):
            _candidates = [
                projection_score(_projector, _residuals[_index], _order[_index], omitted)
                for omitted in (_low[_index], _high[_index])
            ]
            _feasible = [score for score in _candidates if score is not None]
            if _feasible:
                _projection_count += 1
                _projection_ratios.append(min(_feasible))

        _worst_extreme = int(np.argmax(_extremes))
        _worst_gap = int(np.argmax(_extremes - _all))
        frame_results.append(
            {
                "frame_id": _identifier,
                "pattern": _pattern,
                "angle_count": len(_angles),
                "zero_residual_count": int(_zero.sum()),
                "guaranteed_exact_count": int((~_hard).sum()),
                "repeated_extremes_count": int(_hard.sum()),
                "worst_all_omissions_ratio": float(_all.max()),
                "worst_extreme_omissions_ratio": float(_extremes[_worst_extreme]),
                "worst_extreme_angle_degrees": float(_angles[_worst_extreme]),
                "largest_extreme_penalty": float(_extremes[_worst_gap] - _all[_worst_gap]),
                "largest_penalty_angle_degrees": float(_angles[_worst_gap]),
                "all_omissions_at_largest_penalty": float(_all[_worst_gap]),
                "extreme_omissions_at_largest_penalty": float(_extremes[_worst_gap]),
                "extreme_rule_exceeds_14_over_9_count": int(np.count_nonzero(_extremes > threshold + 1e-7)),
                "all_omissions_exceed_14_over_9_count": int(np.count_nonzero(_all > threshold + 1e-7)),
                "simple_projection_feasible_count": _projection_count,
                "worst_feasible_simple_projection_ratio": max(_projection_ratios, default=None),
                "doubled_row_angles_degrees": ";".join(
                    f"{value:.12f}"
                    for value in np.rad2deg(2 * np.arctan2(_frame[:, 1], _frame[:, 0]))
                ),
            }
        )

    _control = next(row for row in frame_results if row["frame_id"] == "331-control")
    np.testing.assert_allclose(
        [_control["worst_all_omissions_ratio"], _control["worst_extreme_omissions_ratio"]],
        threshold,
        atol=1e-7,
        rtol=0,
    )
    return frame_results, threshold


@app.cell
def _(csv, frame_results, io, mo, threshold):
    _total = sum(row["angle_count"] for row in frame_results)
    _hard_total = sum(row["repeated_extremes_count"] for row in frame_results)
    _extreme_exceeds = sum(row["extreme_rule_exceeds_14_over_9_count"] for row in frame_results)
    _all_exceeds = sum(row["all_omissions_exceed_14_over_9_count"] for row in frame_results)
    _largest_gap = max(frame_results, key=lambda row: row["largest_extreme_penalty"])
    _worst_extreme = max(frame_results, key=lambda row: row["worst_extreme_omissions_ratio"])
    _simple = sum(row["simple_projection_feasible_count"] for row in frame_results)
    _max_simple = max(
        row["worst_feasible_simple_projection_ratio"]
        for row in frame_results
        if row["worst_feasible_simple_projection_ratio"] is not None
    )

    _table = sorted(frame_results, key=lambda row: row["worst_extreme_omissions_ratio"], reverse=True)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(frame_results[0]))
    _writer.writeheader()
    _writer.writerows(_table)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Cases checked** · {_total:,} angles across {len(frame_results)} frames.
                - **Repeated extremes** · {_hard_total:,} cases. All other cases
                  matched the geometry-based exact-recovery rule.
                - **Largest extreme-only ratio** · {_worst_extreme["worst_extreme_omissions_ratio"]:.9f}
                  on {_worst_extreme["frame_id"]}.
                - **Cases above 14/9 = {threshold:.9f}** · {_extreme_exceeds:,}
                  when restricted to extreme omissions and {_all_exceeds:,} with every omission allowed.
                - **Largest penalty for restricting to extremes** · {_largest_gap["largest_extreme_penalty"]:.9f}
                  on {_largest_gap["frame_id"]} at {_largest_gap["largest_penalty_angle_degrees"]:.4f}°.
                - **Simple projection** · Feasible on at least one extreme in
                  {_simple:,} of {_hard_total:,} repeated-extreme cases.
                  Its largest feasible best ratio was {_max_simple:.9f}.

                If the extreme-only rule exceeds 14/9 while the full choice
                does better, an upper-bound proof at 14/9 will need more
                than this rule in those cases. If the rule stays below 14/9,
                the sweep gives evidence for trying to prove that stronger claim.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Frame": row["frame_id"],
                        "Worst extreme-only ratio": round(row["worst_extreme_omissions_ratio"], 9),
                        "Worst all-omission ratio": round(row["worst_all_omissions_ratio"], 9),
                        "Largest penalty": round(row["largest_extreme_penalty"], 9),
                    }
                    for row in _table[:10]
                ],
                selection=None,
            ),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_08_extreme_omissions_results.csv",
                mimetype="text/csv",
                label="Download results for all 60 frames",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
