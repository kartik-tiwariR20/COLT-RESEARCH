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
        # Test 12 · First sweep of unequal leverage

        Tests 09–11 settled the equal-leverage case and verified the
        sharp examples. We now ask how much the guarantee worsens when
        one row is allowed to carry slightly more feature leverage.

        We keep **five features, seven rows, and a six-row budget**.
        The normalized cap is $\mu$, meaning every leverage is at
        most $\mu(5/7)$. We sweep 60 caps from 1 to 1.05 and search
        for a hard response direction at each cap.

        Run all cells on CPU. The notebook generates all inputs.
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
        ## A family connecting the two sharp examples

        A planar residual frame has two triples and one singleton.
        At $mu=1$ it is the equal-leverage $3+3+1$ example with
        sharp ratio $14/9$. At $mu=1.05$ the singleton joins one
        triple, creating two orthogonal groups of sizes four and three,
        with ratio $11/5$. Between those endpoints we vary the three
        groups' squared row lengths so the frame stays orthonormal
        and its maximum feature leverage equals the specified cap.

        For each response direction we optimize over every six-row
        support and weighting using the adjacent-basis convex hull.
        A separate label translation excludes rank-deficient fits.
        Each reported number comes from one admissible feature matrix
        and a sampled response direction. It is a numerical
        lower-bound candidate for the full bounded-leverage problem.
        """
    )
    return


@app.cell
def _(np):
    def unit(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    frames = []
    for _index, _blend in enumerate(np.linspace(0, 1, 60)):
        _mass_a = (1 - _blend) * (6 / 7) + _blend * (3 / 4)
        _mass_b = (1 - _blend) * (6 / 7) + _blend
        _mass_c = (1 - _blend) * (2 / 7) + _blend * (1 / 4)
        # Three mass-weighted doubled-angle directions must sum to zero.
        # Place the singleton at angle zero and solve the closing triangle.
        _projection = (_mass_b**2 - _mass_a**2 - _mass_c**2) / (2 * _mass_c)
        _side = np.sqrt(max(0.0, _mass_a**2 - _projection**2))
        if _index == 59:
            _side = 0.0
        _doubled_a = np.arctan2(_side, _projection)
        _doubled_b = np.arctan2(-_side, -_mass_c - _projection)
        _frame = np.stack(
            [np.sqrt(_mass_a / 3) * unit(_doubled_a / 2)] * 3
            + [np.sqrt(_mass_b / 3) * unit(_doubled_b / 2)] * 3
            + [np.sqrt(_mass_c) * unit(0)]
        )
        _mu = 1 + _blend / 20
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(
            np.max(1 - np.sum(_frame**2, axis=1)), _mu * (5 / 7), atol=1e-9
        )
        frames.append((_index, float(_mu), _frame))
    return (frames,)

@app.cell
def _(combinations, np):
    rank_tolerance = 1e-9

    def prepare_frame(frame):
        np.testing.assert_allclose(frame.T @ frame, np.eye(2), atol=rank_tolerance)
        features = np.linalg.qr(frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(np.sum(features**2, axis=1), 1 - np.sum(frame**2, axis=1), atol=rank_tolerance)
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
    results = []
    _seed_angle = np.rad2deg(np.arctan(np.sqrt(3 / 2)))

    for _index, _mu, _frame in frames:
        _features, _models = prepare_frame(_frame)
        _shift, _deficient_floor = make_label_shift(_features)
        _zero_angles = (np.rad2deg(np.arctan2(_frame[:, 1], _frame[:, 0])) + 90) % 180
        _grid = np.unique(np.r_[np.arange(0, 180, 0.5), _zero_angles, _seed_angle, 180 - _seed_angle])
        _upper, _lower, _ = evaluate_grid(_models, _grid)
        assert np.max(_upper - _lower) < 1e-6
        _scores = np.minimum(_lower.min(axis=0), _deficient_floor)
        _local_maxima = np.flatnonzero(
            (_scores >= np.roll(_scores, 1)) & (_scores >= np.roll(_scores, -1))
        )
        _top_peaks = sorted(_local_maxima, key=lambda position: _scores[position], reverse=True)[:3]
        _windows = [np.arange(_grid[peak] - 0.6, _grid[peak] + 0.601, 0.01) for peak in _top_peaks]
        _refined = np.unique(
            np.r_[_grid[_top_peaks], np.round(np.concatenate(_windows) % 180, 10)]
        )
        _upper, _lower, _coefficients = evaluate_grid(_models, _refined)
        assert np.max(_upper - _lower) < 1e-6
        _bounds = np.minimum(_lower.min(axis=0), _deficient_floor)
        _peak = int(np.argmax(_bounds))
        _winner = int(np.argmin(_upper[:, _peak]))
        _degrees = float(_refined[_peak])

        # Check the best hull fit by recovering actual positive weights.
        _, _kept, _kernel, _drops, *_ = _models[_winner]
        _interior = np.maximum(_coefficients[_winner][_peak], 1e-10)
        _interior /= _interior.sum()
        _weights = np.ones(6)
        _weights[_drops] = _kernel[_drops] ** 2 / _interior
        _roots = np.sqrt(_weights / _weights.sum())
        _radians = np.deg2rad(_degrees)
        _residual = _frame @ np.array([np.cos(_radians), np.sin(_radians)])
        _labels = _features @ _shift + _residual
        _fit = np.linalg.lstsq(
            _features[_kept] * _roots[:, None], _labels[_kept] * _roots, rcond=None
        )[0]
        _error = _labels - _features @ _fit
        _direct = float(_error @ _error) / float(_residual @ _residual)
        np.testing.assert_allclose(_direct, _upper[_winner, _peak], atol=1e-6, rtol=0)
        assert _bounds[_peak] <= 11 / 5 + 1e-7
        results.append(
            {
                "cap_index": _index,
                "mu": _mu,
                "max_leverage": float(np.max(np.sum(_features**2, axis=1))),
                "coarse_angles_checked": len(_grid),
                "refined_angles_checked": len(_refined),
                "candidate_residual_angle_degrees": _degrees,
                "all_support_numerical_lower_bound": float(_bounds[_peak]),
                "best_weighted_hull_ratio": float(_upper[_winner, _peak]),
                "direct_weighted_fit_ratio": _direct,
                "best_omitted_row": _winner + 1,
                "rank_deficient_ratio_floor": _deficient_floor,
            }
        )

    np.testing.assert_allclose(
        [results[0]["all_support_numerical_lower_bound"], results[-1]["all_support_numerical_lower_bound"]],
        [14 / 9, 11 / 5],
        atol=1e-7,
        rtol=0,
    )
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _selected = [results[index] for index in (0, 10, 20, 30, 40, 50, 59)]
    _largest_gap = max(
        abs(row["direct_weighted_fit_ratio"] - row["all_support_numerical_lower_bound"])
        for row in results
    )
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Results

                - **Leverage caps checked** · {len(results)}, from 1 to 1.05.
                - **Equal-leverage control** ·
                  {results[0]["all_support_numerical_lower_bound"]:.9f} (14/9).
                - **Cap 1.05 control** ·
                  {results[-1]["all_support_numerical_lower_bound"]:.9f} (11/5).
                - **Largest lower-bound to direct-fit discrepancy** · {_largest_gap:.2e}.

                Each row below gives a candidate lower bound for that
                leverage cap. A sharp formula would also need an upper
                bound covering every feature matrix allowed by the cap.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Leverage cap": round(row["mu"], 6),
                        "Max leverage": round(row["max_leverage"], 6),
                        "Best angle found": round(row["candidate_residual_angle_degrees"], 4),
                        "Candidate lower bound": round(row["all_support_numerical_lower_bound"], 9),
                    }
                    for row in _selected
                ],
                selection=None,
            ),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_12_leverage_cap_results.csv",
                mimetype="text/csv",
                label="Download the 60 leverage-cap results",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
