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

    return Fraction, combinations, csv, io, mo, np, platform, time


@app.cell
def _(mo):
    mo.md(r"""
    # Run 56 · Does the residual direction change the energy frontier?

    Run 55 checked all allowed training supports on our five-, six-,
    and seven-feature frames using the **balanced residual**.
    The draft's energy formulas keep that residual fixed.

    Here we keep each feature matrix fixed and rotate the residual
    inside its two-dimensional residual space. The full-data residual
    norm stays one. Each signal stays fixed during its rotation sweep,
    and so does its energy. Thus residual direction is the only change
    within a sweep.

    **Question:** can a rotated residual give a larger best-selection
    loss ratio than the balanced-residual frontier at the same energy?

    - 3 dimensions: **d = 5, 6, 7**.
    - 4 energy levels per dimension, including zero and saturation.
    - An earlier attaining control and a seeded arbitrary signal.
    - 10 residual angles per signal, including exact-recovery anchors.
    - **240 cases and 71,200 support optimizations** in total.

    A value above the earlier frontier is an exploratory finding,
    **not a failed test**: that frontier was formulated only for the fixed
    balanced residual. The equal-leverage cap from the draft remains
    a separate reference that is checked at every angle.

    Reported brackets are floating-point optimization diagnostics,
    not outward-rounded mathematical certificates.

    Run all cells on molab CPU. No GPU, previous CSV, or network data
    is needed. Download the one results CSV and send it back.
    """)
    return


@app.cell
def _(Fraction, np):
    def make_frame_56(dimension):
        total = dimension + 2
        k = total // 2
        odd = dimension % 2
        repeated_mass = (
            Fraction(dimension, 2 * k * total)
            if odd else Fraction(1, total)
        )
        masses = np.array(
            [float(repeated_mass)] * (2 * k)
            + ([2 / total] if odd else [])
        )
        root = np.sqrt(masses)
        signs = np.array([1.0] * k + [-1.0] * k + ([0.0] if odd else []))
        sign_norm_squared = float(np.sum(masses * signs**2))
        residual_frame = np.column_stack((
            root,
            root * signs / np.sqrt(sign_norm_squared),
        ))
        features = np.linalg.qr(residual_frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(residual_frame.T @ residual_frame, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(features.T @ features, np.eye(dimension), atol=1e-12)
        np.testing.assert_allclose(features.T @ residual_frame, 0, atol=1e-12)
        np.testing.assert_allclose(np.sum(features**2, axis=1), dimension / total, atol=1e-12)
        return features, residual_frame, root, sign_norm_squared

    def energy_controls_56(dimension):
        if dimension == 5:
            return [
                (Fraction(0), Fraction(1), (-1, 0, 1)),
                (Fraction(4, 9), Fraction(11, 9), (-1, 0, 1)),
                (Fraction(1), Fraction(31, 24), (-1, 0, 1)),
                (Fraction(28, 9), Fraction(14, 9), (-1, 0, 1)),
            ]
        q = Fraction(1, 2)
        if dimension == 6:
            energy = 8 * (1 + q*q) / (1 + 3*q)**2
            bound = Fraction(3, 2) + energy * (1-q)**2 / (8*(1+q*q))
            return [
                (Fraction(0), Fraction(1), (-1, -1, 1, 1)),
                (Fraction(1), Fraction(3, 2), (-1, -1, 1, 1)),
                (energy, bound, (-1, -q, q, 1)),
                (Fraction(20), Fraction(5, 2), (-1, Fraction(-1, 3), Fraction(1, 3), 1)),
            ]
        assert dimension == 7
        energy = Fraction(27, 5) * (1+q*q) / (1+3*q)**2
        bound = Fraction(27, 20) + energy * (1-q)**2 / (8*(1+q*q))
        return [
            (Fraction(0), Fraction(1), (-1, -1, 1, 1)),
            (Fraction(1, 2), Fraction(5, 4), (-1, -1, 1, 1)),
            (energy, bound, (-1, -q, q, 1)),
            (Fraction(21, 2), Fraction(15, 8), (-1, Fraction(-1, 3), Fraction(1, 3), 1)),
        ]

    def residual_angles_56(sign_norm_squared):
        # r_i(theta) = sqrt(m_i) * (cos(theta) + s_i*sin(theta)/sqrt(gamma)).
        # These two special angles make a repeated group's residual zero.
        zero_angle = float(np.arctan(np.sqrt(sign_norm_squared)))
        values = [
            ("balanced", 0.0),
            ("pi/12", float(np.pi / 12)),
            ("pi/6", float(np.pi / 6)),
            ("pi/3", float(np.pi / 3)),
            ("pi/2", float(np.pi / 2)),
            ("2pi/3", float(2*np.pi / 3)),
            ("5pi/6", float(5*np.pi / 6)),
            ("11pi/12", float(11*np.pi / 12)),
            ("second_group_zero", zero_angle),
            ("first_group_zero", float(np.pi - zero_angle)),
        ]
        assert len({round(angle, 12) for _, angle in values}) == 10
        return sorted(values, key=lambda row: row[1])

    return energy_controls_56, make_frame_56, residual_angles_56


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
                    face_cache[count] = [
                        list(face)
                        for length in range(1, count+1)
                        for face in combinations(range(count), length)
                    ]
                models.append((selected, np.stack(maps), face_cache[count]))
        assert len(models) == 2**total - 2
        return models

    def minimize_hull_56(vertices, faces):
        if len(vertices) == 1:
            objective = float(vertices[0] @ vertices[0])
            return objective, objective, 0.0
        best = np.inf
        coefficients = None
        for face in faces:
            values = vertices[face]
            if len(face) == 1:
                local = np.ones(1)
            else:
                differences = (values[1:] - values[0]).T
                tail = np.linalg.lstsq(differences, -values[0], rcond=1e-12)[0]
                local = np.r_[1-tail.sum(), tail]
            if local.min() < -1e-9:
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
        return max(0.0, best-gap), best, gap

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
        return lower, upper, largest_gap, winner

    return minimize_hull_56, prepare_models_56, solve_all_supports_56


@app.cell
def _(
    Fraction,
    energy_controls_56,
    make_frame_56,
    np,
    platform,
    prepare_models_56,
    residual_angles_56,
    solve_all_supports_56,
    time,
):
    def run_audit_56():
        started = time.perf_counter()
        seed = 5607
        rng = np.random.default_rng(seed)
        tolerance = 1e-7
        results = []
        summaries = []
        for dimension in (5, 6, 7):
            features, frame, root, gamma = make_frame_56(dimension)
            models = prepare_models_56(features)
            angles = residual_angles_56(gamma)
            cap = (
                1 + Fraction(dimension, 4) if dimension % 2 == 0
                else 1 + Fraction(dimension*(dimension-1), 6*(dimension+1))
            )
            leverages = np.sum(features**2, axis=1)
            for energy_id, (energy, balanced_bound, pattern) in enumerate(energy_controls_56(dimension), 1):
                control = np.array(list(pattern)*2 + ([0] if dimension % 2 else []), dtype=float)
                arbitrary = rng.normal(size=len(root))
                for signal_type, raw in (("attaining control", control), ("arbitrary signal", arbitrary)):
                    projected = features @ (features.T @ (root*raw))
                    assert np.linalg.norm(projected) > 1e-12
                    signal = projected * np.sqrt(float(energy)) / np.linalg.norm(projected)
                    baseline = None
                    sweep = []
                    for angle_name, theta in angles:
                        residual = frame @ np.array([np.cos(theta), np.sin(theta)])
                        labels = signal + residual
                        actual_residual = labels - features @ (features.T @ labels)
                        residual_squared = float(actual_residual @ actual_residual)
                        actual_energy = float(signal @ signal) / residual_squared
                        norm_error = abs(residual_squared - 1)
                        energy_error = abs(actual_energy - float(energy))
                        orthogonality_error = float(np.max(np.abs(features.T @ residual)))
                        lo, hi, gap, winner = solve_all_supports_56(models, labels, residual_squared)
                        if angle_name == "balanced":
                            baseline = (lo, hi)
                        assert baseline is not None
                        # There is a zero-residual row at the two targeted angles,
                        # and at pi/2 on odd frames (the singleton). Omitting such
                        # a row with equal retained weights recovers the full fit.
                        zero_expected = angle_name in ("second_group_zero", "first_group_zero") or (
                            dimension % 2 == 1 and angle_name == "pi/2"
                        )
                        zero_rows = np.flatnonzero(np.abs(residual) <= 1e-12)
                        anchor_error = None
                        anchor_ratio = None
                        if zero_expected:
                            assert len(zero_rows)
                            omitted = int(zero_rows[0])
                            retained = [i for i in range(len(root)) if i != omitted]
                            coefficient = np.linalg.lstsq(features[retained], labels[retained], rcond=1e-12)[0]
                            anchor_ratio = float(np.sum((features @ coefficient-labels)**2)) / residual_squared
                            anchor_error = abs(anchor_ratio-1)
                        delta_lo = lo - float(balanced_bound)
                        delta_hi = hi - float(balanced_bound)
                        relation = (
                            "above balanced frontier" if delta_lo > tolerance
                            else "below balanced frontier" if delta_hi < -tolerance
                            else "within tolerance of balanced frontier"
                        )
                        baseline_ok = True
                        if angle_name == "balanced":
                            baseline_ok = hi <= float(balanced_bound)+tolerance
                            if signal_type == "attaining control":
                                baseline_ok = baseline_ok and abs(hi-float(balanced_bound)) <= tolerance
                        passed = bool(
                            lo >= 1-tolerance
                            and hi-lo <= tolerance
                            and gap <= tolerance
                            and hi <= float(cap)+tolerance
                            and norm_error <= 1e-12
                            and energy_error <= tolerance
                            and orthogonality_error <= 1e-12
                            and baseline_ok
                            and (not zero_expected or (abs(hi-1) <= tolerance and anchor_error <= tolerance))
                            and (energy != 0 or abs(hi-1) <= tolerance)
                        )
                        row = {
                            "run": 56,
                            "seed": seed,
                            "python_version": platform.python_version(),
                            "numpy_version": np.__version__,
                            "dimension": dimension,
                            "available_rows": len(root),
                            "selection_budget": dimension+1,
                            "energy_case": energy_id,
                            "signal_type": signal_type,
                            "energy_exact": str(energy),
                            "energy_measured": actual_energy,
                            "balanced_frontier_exact": str(balanced_bound),
                            "equal_leverage_cap_exact": str(cap),
                            "angle_name": angle_name,
                            "theta_radians": theta,
                            "theta_degrees": float(np.degrees(theta)),
                            "raw_signal_values": ";".join(format(float(v), ".17g") for v in raw),
                            "physical_signal_values": ";".join(format(float(v), ".17g") for v in signal),
                            "residual_values": ";".join(format(float(v), ".17g") for v in residual),
                            "supports_optimized": len(models),
                            "best_ratio_lower": lo,
                            "best_ratio_upper": hi,
                            "ratio_interval_width": hi-lo,
                            "largest_support_optimality_gap": gap,
                            "winning_support_one_based": ";".join(str(i+1) for i in winner),
                            "balanced_same_signal_ratio_lower": baseline[0],
                            "balanced_same_signal_ratio_upper": baseline[1],
                            "delta_from_same_signal_balanced_lower": lo-baseline[1],
                            "delta_from_same_signal_balanced_upper": hi-baseline[0],
                            "delta_from_balanced_frontier_lower": delta_lo,
                            "delta_from_balanced_frontier_upper": delta_hi,
                            "frontier_comparison": relation,
                            "zero_residual_anchor_expected": bool(zero_expected),
                            "zero_residual_row_count": len(zero_rows),
                            "direct_anchor_loss_ratio": anchor_ratio,
                            "direct_anchor_error": anchor_error,
                            "residual_norm_error": norm_error,
                            "energy_error": energy_error,
                            "residual_orthogonality_error": orthogonality_error,
                            "leverage_error": float(np.max(np.abs(leverages-dimension/len(root)))),
                            "acceptance_tolerance": tolerance,
                            "passed": passed,
                        }
                        results.append(row)
                        sweep.append(row)
                    best = max(sweep, key=lambda item: item["best_ratio_lower"])
                    summaries.append({
                        "dimension": dimension,
                        "energy": str(energy),
                        "signal_type": signal_type,
                        "balanced_frontier": str(balanced_bound),
                        "largest_sampled_ratio_lower": best["best_ratio_lower"],
                        "largest_sampled_ratio_upper": best["best_ratio_upper"],
                        "angle_at_largest_sampled_lower": best["angle_name"],
                        "delta_from_frontier_lower": best["delta_from_balanced_frontier_lower"],
                        "all_10_checks_passed": all(item["passed"] for item in sweep),
                    })
        assert len(results) == 240
        assert sum(row["supports_optimized"] for row in results) == 71200
        elapsed = time.perf_counter()-started
        return results, summaries, elapsed

    return (run_audit_56,)


@app.cell
def _(run_audit_56):
    results_56, summaries_56, elapsed_56 = run_audit_56()
    return elapsed_56, results_56, summaries_56


@app.cell
def _(csv, elapsed_56, io, mo, results_56, summaries_56):
    _passed = sum(row["passed"] for row in results_56)
    _above = sum(row["frontier_comparison"] == "above balanced frontier" for row in results_56)
    _anchors = sum(row["zero_residual_anchor_expected"] for row in results_56)
    _gap = max(row["largest_support_optimality_gap"] for row in results_56)
    _failures = [row for row in results_56 if not row["passed"]]
    _findings = [row for row in results_56 if row["frontier_comparison"] == "above balanced frontier"]
    _preview_title = (
        "### Failures or above-frontier findings (first 20); all are in the CSV"
        if _failures or _findings else
        "### No failures or above-frontier findings; sample rows below"
    )
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results_56[0]))
    _writer.writeheader()
    _writer.writerows(results_56)
    mo.vstack([
        mo.md(f"""
        ## Run 56 results

        **{_passed} / 240 numerical checks passed.**
        There were **{_above} sampled cases above the balanced-residual
        frontier**, **{_anchors} zero-residual exact-recovery anchors**,
        and **71,200 support optimizations**.
        Largest support optimality gap: **{_gap:.3e}**.
        Computation time on this machine: **{elapsed_56:.1f} seconds**.

        An above-frontier case is a potential extension result to inspect,
        not an automatic failure. If none are found, we have evidence only
        for these sampled angles and signal directions. This run does not
        prove a global theorem over all residuals, signals, or frames.

        The optimization method continues Run 55's support model; it is
        not an independent verification of the interpolation-hull lemma.
        Passing floating-point checks do not establish formal correctness.

        Download the CSV below. All 240 cases, including numerical
        failures and any above-frontier findings, are retained.
        """),
        mo.ui.table(summaries_56, selection=None),
        mo.md(_preview_title),
        mo.ui.table((_failures + _findings)[:20] or results_56[:5], selection=None),
        mo.download(
            data=_buffer.getvalue().encode("utf-8"),
            filename="run_56_residual_direction_scope_audit.csv",
            mimetype="text/csv",
            label="Download all 240 Run 56 cases",
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
