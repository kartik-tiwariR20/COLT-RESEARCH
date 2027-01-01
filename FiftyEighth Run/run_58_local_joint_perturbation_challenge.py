# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15", "numpy>=1.26"]
# ///

import marimo
app = marimo.App(width="medium")

@app.cell
def _():
    import csv
    import io
    import platform
    import time
    from fractions import Fraction
    from itertools import combinations
    import marimo as mo
    import numpy as np
    return (Fraction, combinations, csv, io, mo, np, platform, time)

@app.cell
def _(mo):
    mo.md(r"""
    # Run 58 · Local joint perturbations around attaining signals

    Run 57 passed 264 numerical checks and found no above-frontier
    example. Its positive-energy random cases stayed well below the
    frontier. Broad random draws can miss narrow improvements near a
    proposed extremizer, so we now deliberately search that neighborhood.

    Keep the fixed feature frames, budgets, four energy levels, and
    orthonormal feature representation from Runs 56–57. Start at each
    earlier attaining signal and balanced residual. Perturb BOTH:

    - Relative raw-signal noise sizes: **0.0001, 0.001, 0.01, 0.05, 0.2**.
    - Residual angles: **+epsilon, -epsilon, +2epsilon, -2epsilon**.
    - A fresh seeded Gaussian noise direction for every candidate.
    - Project the perturbed signal into the feature space and rescale
      it to the SAME energy before evaluating it.

    This gives **240 local candidates plus 24 controls**, across
    dimensions 5, 6, 7: **78,320 support optimizations**. The controls are
    the earlier balanced attaining example and an exact-recovery anchor
    at each energy. Zero-energy perturbations remain zero signal and
    serve as sanity checks rather than distinct signal directions.

    The target is to find a local counterexample to extending the
    balanced-residual frontier to other residuals. The earlier theorem
    fixes the residual, so an above-frontier finding is an exploration
    result, not automatically a failed numerical check or a refutation.
    The equal-leverage cap is checked separately as a draft reference.

    Signal-noise size is specified BEFORE projection and normalization.
    The CSV also records the actual physical-signal displacement.
    We use the same support-optimization reduction as Runs 55–57.
    Floating-point brackets are diagnostics, not rigorous enclosures.
    Effects below the exported acceptance tolerance are unresolved.

    Run all cells on molab CPU and download the single results CSV.
    No input file, network dataset, or GPU is required.
    """)
    return

@app.cell
def _(Fraction, np):

    def make_frame_56(dimension):
        total = dimension + 2
        k = total // 2
        odd = dimension % 2
        repeated_mass = Fraction(dimension, 2 * k * total) if odd else Fraction(1, total)
        masses = np.array([float(repeated_mass)] * (2 * k) + ([2 / total] if odd else []))
        root = np.sqrt(masses)
        signs = np.array([1.0] * k + [-1.0] * k + ([0.0] if odd else []))
        sign_norm_squared = float(np.sum(masses * signs ** 2))
        residual_frame = np.column_stack((root, root * signs / np.sqrt(sign_norm_squared)))
        features = np.linalg.qr(residual_frame, mode='complete')[0][:, 2:]
        np.testing.assert_allclose(residual_frame.T @ residual_frame, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(features.T @ features, np.eye(dimension), atol=1e-12)
        np.testing.assert_allclose(features.T @ residual_frame, 0, atol=1e-12)
        np.testing.assert_allclose(np.sum(features ** 2, axis=1), dimension / total, atol=1e-12)
        return (features, residual_frame, root, sign_norm_squared)

    def energy_controls_56(dimension):
        if dimension == 5:
            return [(Fraction(0), Fraction(1), (-1, 0, 1)), (Fraction(4, 9), Fraction(11, 9), (-1, 0, 1)), (Fraction(1), Fraction(31, 24), (-1, 0, 1)), (Fraction(28, 9), Fraction(14, 9), (-1, 0, 1))]
        q = Fraction(1, 2)
        if dimension == 6:
            energy = 8 * (1 + q * q) / (1 + 3 * q) ** 2
            bound = Fraction(3, 2) + energy * (1 - q) ** 2 / (8 * (1 + q * q))
            return [(Fraction(0), Fraction(1), (-1, -1, 1, 1)), (Fraction(1), Fraction(3, 2), (-1, -1, 1, 1)), (energy, bound, (-1, -q, q, 1)), (Fraction(20), Fraction(5, 2), (-1, Fraction(-1, 3), Fraction(1, 3), 1))]
        assert dimension == 7
        energy = Fraction(27, 5) * (1 + q * q) / (1 + 3 * q) ** 2
        bound = Fraction(27, 20) + energy * (1 - q) ** 2 / (8 * (1 + q * q))
        return [(Fraction(0), Fraction(1), (-1, -1, 1, 1)), (Fraction(1, 2), Fraction(5, 4), (-1, -1, 1, 1)), (energy, bound, (-1, -q, q, 1)), (Fraction(21, 2), Fraction(15, 8), (-1, Fraction(-1, 3), Fraction(1, 3), 1))]

    def residual_angles_56(sign_norm_squared):
        zero_angle = float(np.arctan(np.sqrt(sign_norm_squared)))
        values = [('balanced', 0.0), ('pi/12', float(np.pi / 12)), ('pi/6', float(np.pi / 6)), ('pi/3', float(np.pi / 3)), ('pi/2', float(np.pi / 2)), ('2pi/3', float(2 * np.pi / 3)), ('5pi/6', float(5 * np.pi / 6)), ('11pi/12', float(11 * np.pi / 12)), ('second_group_zero', zero_angle), ('first_group_zero', float(np.pi - zero_angle))]
        assert len({round(angle, 12) for _, angle in values}) == 10
        return sorted(values, key=lambda row: row[1])
    return (energy_controls_56, make_frame_56, residual_angles_56)

@app.cell
def _(combinations, np):

    def prepare_models_56(features):
        """Continue Run 55's interpolation-hull optimizer on these same frames.

        A proper support has row nullity zero or one. Independent supports
        have a unique minimum-norm interpolant. In the one-dependence case,
        the closure of positive-weight fits is the convex hull of the
        full-row-span basis interpolants. This is the same model reduction
        used in Run 55, not an independent proof of that reduction.
        """
        total = len(features)
        models = []
        face_cache = {}
        for size in range(1, total):
            for selected in combinations(range(total), size):
                rank = int(np.linalg.matrix_rank(features[list(selected)], tol=1e-10))
                if rank <= 0 or size - rank not in (0, 1):
                    raise ValueError("Support geometry outside this optimizer's stated scope.")
                maps = []
                for basis in combinations(selected, rank):
                    design = features[list(basis)]
                    if np.linalg.matrix_rank(design, tol=1e-10) != rank:
                        continue
                    interpolation = features @ np.linalg.pinv(design, rcond=1e-10)
                    matrix = np.zeros((total, total))
                    matrix[:, list(basis)] = interpolation
                    maps.append(matrix)
                assert maps
                count = len(maps)
                if count not in face_cache:
                    face_cache[count] = [list(face) for length in range(1, count + 1) for face in combinations(range(count), length)]
                models.append((selected, np.stack(maps), face_cache[count]))
        assert len(models) == 2 ** total - 2
        return models

    def minimize_hull_56(vertices, faces):
        if len(vertices) == 1:
            objective = float(vertices[0] @ vertices[0])
            return (objective, objective, 0.0)
        best = np.inf
        coefficients = None
        for face in faces:
            values = vertices[face]
            if len(face) == 1:
                local = np.ones(1)
            else:
                differences = (values[1:] - values[0]).T
                tail = np.linalg.lstsq(differences, -values[0], rcond=1e-12)[0]
                local = np.r_[1 - tail.sum(), tail]
            if local.min() < -1e-09:
                continue
            local = np.maximum(local, 0)
            local /= local.sum()
            prediction_error = local @ values
            objective = float(prediction_error @ prediction_error)
            if objective < best:
                best = objective
                coefficients = np.zeros(len(vertices))
                coefficients[face] = local
        assert coefficients is not None
        error = coefficients @ vertices
        gradient = 2 * (vertices @ error)
        gap = max(0.0, float(gradient @ coefficients - gradient.min()))
        return (max(0.0, best - gap), best, gap)

    def solve_all_supports_56(models, labels, residual_squared):
        lower = np.inf
        upper = np.inf
        largest_gap = 0.0
        winner = None
        for selected, maps, faces in models:
            vertices = maps @ labels - labels[None, :]
            lo, hi, gap = minimize_hull_56(vertices, faces)
            lower = min(lower, lo / residual_squared)
            if hi / residual_squared < upper:
                upper = hi / residual_squared
                winner = selected
            largest_gap = max(largest_gap, gap / residual_squared)
        assert winner is not None
        return (lower, upper, largest_gap, winner)
    return (minimize_hull_56, prepare_models_56, solve_all_supports_56)


@app.cell
def _(energy_controls_56, make_frame_56, np, platform, prepare_models_56, solve_all_supports_56, time):
    def local_audit_58():
        started = time.perf_counter()
        tolerance = 1e-7
        results = []
        summaries = []
        for dimension in (5, 6, 7):
            features, frame, root, gamma = make_frame_56(dimension)
            models = prepare_models_56(features)
            # Explicit selected fits used only for an upper reference.
            blocks = (list(range(len(root)//2)), list(range(len(root)//2, 2*(len(root)//2))))
            balanced_maps = []
            for selected in blocks:
                balanced_maps.append((selected, features @ np.linalg.pinv(features[selected], rcond=1e-12)))
            cap = 1 + dimension/4 if dimension % 2 == 0 else 1 + dimension*(dimension-1)/(6*(dimension+1))
            for energy_id, (energy, bound, pattern) in enumerate(energy_controls_56(dimension), 1):
                case_rows = []
                control_raw = np.array(list(pattern)*2 + ([0] if dimension % 2 else []), dtype=float)
                control_projected = features @ (features.T @ (root*control_raw))
                control_signal = control_projected*np.sqrt(float(energy))/np.linalg.norm(control_projected)
                draws = [("balanced attaining control", -1, 0, 0.0, control_raw, 0.0),
                         ("zero-residual control", -1, 0, float(np.arctan(np.sqrt(gamma))), control_raw, 0.0)]
                for scale_id, epsilon in enumerate((0.0001, 0.001, 0.01, 0.05, 0.2)):
                    seed = 580000 + dimension*1000 + energy_id*10 + scale_id
                    rng = np.random.default_rng(seed)
                    for draw, angle_multiple in enumerate((1, -1, 2, -2)):
                        noise = rng.normal(size=len(root))
                        noise *= np.linalg.norm(control_raw)/np.linalg.norm(noise)
                        candidate_raw = control_raw + epsilon*noise
                        draws.append(("local joint perturbation", seed, draw,
                                      angle_multiple*epsilon, candidate_raw, epsilon))
                for case_type, seed, draw, theta, raw, epsilon in draws:
                    projected = features @ (features.T @ (root*raw))
                    signal = projected * np.sqrt(float(energy)) / np.linalg.norm(projected)
                    residual = frame @ np.array([np.cos(theta), np.sin(theta)])
                    labels = signal + residual
                    full_signal = features @ (features.T @ labels)
                    full_residual = labels-full_signal
                    residual_squared = float(full_residual @ full_residual)
                    measured_energy = float(full_signal @ full_signal)/residual_squared
                    lo, hi, gap, winner = solve_all_supports_56(models, labels, residual_squared)
                    balanced_labels = signal + root
                    balanced_upper = np.inf
                    for selected, interpolation in balanced_maps:
                        error = interpolation @ balanced_labels[selected] - balanced_labels
                        balanced_upper = min(balanced_upper, float(error @ error))
                    zero_rows = np.flatnonzero(np.abs(residual) <= 1e-12)
                    anchor_ratio = None
                    if case_type == "zero-residual control":
                        assert len(zero_rows)
                        retained = [i for i in range(len(root)) if i != int(zero_rows[0])]
                        coefficient = np.linalg.lstsq(features[retained], labels[retained], rcond=1e-12)[0]
                        anchor_ratio = float(np.sum((features@coefficient-labels)**2))/residual_squared
                    baseline_ok = case_type != "balanced attaining control" or abs(hi-float(bound)) <= tolerance
                    anchor_ok = case_type != "zero-residual control" or (abs(hi-1) <= tolerance and abs(anchor_ratio-1) <= tolerance)
                    passed = bool(lo >= 1-tolerance and hi-lo <= tolerance and gap <= tolerance
                                  and hi <= cap+tolerance and baseline_ok and anchor_ok
                                  and abs(residual_squared-1) <= 1e-12
                                  and abs(measured_energy-float(energy)) <= tolerance
                                  and (energy != 0 or abs(hi-1) <= tolerance))
                    relation = ("above balanced frontier" if lo > float(bound)+tolerance else
                                "below balanced frontier" if hi < float(bound)-tolerance else
                                "within tolerance of balanced frontier")
                    row = {
                        "run":58, "python_version":platform.python_version(), "numpy_version":np.__version__,
                        "dimension":dimension, "available_rows":len(root), "selection_budget":dimension+1,
                        "energy_case":energy_id, "energy_exact":str(energy), "energy_measured":measured_energy,
                        "case_type":case_type, "seed":seed, "draw_within_seed":draw,
                        "relative_raw_noise_size":epsilon,
                        "physical_signal_displacement":float(np.linalg.norm(signal-control_signal)),
                        "relative_physical_signal_displacement":float(np.linalg.norm(signal-control_signal)/np.sqrt(float(energy))) if energy else 0.0,
                        "theta_radians":theta, "theta_degrees":float(np.degrees(theta)),
                        "raw_signal_values":";".join(format(float(v),".17g") for v in raw),
                        "physical_signal_values":";".join(format(float(v),".17g") for v in signal),
                        "residual_values":";".join(format(float(v),".17g") for v in residual),
                        "balanced_frontier_exact":str(bound), "equal_leverage_cap":cap,
                        "supports_optimized":len(models), "best_ratio_lower":lo, "best_ratio_upper":hi,
                        "ratio_interval_width":hi-lo, "largest_support_optimality_gap":gap,
                        "winning_support_one_based":";".join(str(i+1) for i in winner),
                        "balanced_two_selection_upper_reference":balanced_upper,
                        "rotation_harder_than_balanced_witness":bool(lo > balanced_upper+tolerance),
                        "delta_from_balanced_frontier_lower":lo-float(bound),
                        "delta_from_balanced_frontier_upper":hi-float(bound),
                        "frontier_comparison":relation, "direct_anchor_ratio":anchor_ratio,
                        "residual_norm_error":abs(residual_squared-1),
                        "energy_error":abs(measured_energy-float(energy)),
                        "leverage_error":float(np.max(np.abs(np.sum(features**2,axis=1)-dimension/len(root)))),
                        "acceptance_tolerance":tolerance, "passed":passed,
                    }
                    results.append(row)
                    case_rows.append(row)
                random_rows = [row for row in case_rows if row["case_type"] == "local joint perturbation"]
                worst = max(random_rows, key=lambda row: row["best_ratio_lower"])
                summaries.append({"dimension":dimension,"energy":str(energy),"balanced_frontier":str(bound),
                                  "local_candidates":len(random_rows),"largest_sampled_local_ratio_lower":worst["best_ratio_lower"],
                                  "largest_sampled_local_ratio_upper":worst["best_ratio_upper"],
                                  "largest_sampled_seed":worst["seed"],"angle_degrees":worst["theta_degrees"],"relative_raw_noise_size":worst["relative_raw_noise_size"],
                                  "above_frontier_draws":sum(row["frontier_comparison"]=="above balanced frontier" for row in random_rows),
                                  "passed":sum(row["passed"] for row in case_rows)})
        assert len(results) == 264
        assert sum(row["supports_optimized"] for row in results) == 78320
        return results, summaries, time.perf_counter()-started

    return (local_audit_58,)


@app.cell
def _(local_audit_58):
    results_58, summaries_58, elapsed_58 = local_audit_58()
    return elapsed_58, results_58, summaries_58


@app.cell
def _(csv, elapsed_58, io, mo, results_58, summaries_58):
    _passed = sum(row["passed"] for row in results_58)
    _above = [row for row in results_58 if row["frontier_comparison"] == "above balanced frontier"]
    _failed = [row for row in results_58 if not row["passed"]]
    _gap = max(row["largest_support_optimality_gap"] for row in results_58)
    _witnesses = sum(row["rotation_harder_than_balanced_witness"] for row in results_58)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results_58[0]))
    _writer.writeheader()
    _writer.writerows(results_58)
    mo.vstack([
        mo.md(f"""
        ## Run 58 results

        **{_passed}/264 numerical checks passed**, across **78,320 support
        optimizations**. There are **{len(_above)} above-frontier findings**
        and **{_witnesses} positive rotation-hardness witnesses** against
        the two-selection balanced upper reference.

        Largest support gap: **{_gap:.3e}**.
        Time on this machine: **{elapsed_58:.1f} seconds**.

        The 240 local candidates target neighborhoods of earlier attaining
        examples. The 24 controls check balanced attainment and zero-residual
        recovery. This is not an exhaustive local search, a Hessian analysis,
        or a proof of local or global optimality. A null search does not prove
        that the frontier extends to every residual direction.

        The support optimizer continues Runs 55–57 and shares their
        interpolation-hull reduction. Its floating-point brackets are
        numerical diagnostics, not outward-rounded certificates.
        An above-frontier finding needs independent recomputation and
        does not by itself refute the earlier fixed-residual theorem.
        """),
        mo.ui.table(summaries_58, selection=None),
        mo.md("### Findings/failures, or sample rows if none"),
        mo.ui.table((_failed+_above)[:20] or results_58[:5], selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_58_local_joint_perturbation_challenge.csv",
                    mimetype="text/csv", label="Download all 264 Run 58 cases"),
    ])
    return


if __name__ == "__main__":
    app.run()
