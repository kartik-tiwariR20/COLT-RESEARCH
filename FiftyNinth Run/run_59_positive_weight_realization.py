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
def _(mo):
    mo.md(r"""
    # Run 59 · Can actual positive weights realize the optimized fits?

    Runs 56–58 used a convex hull of basis-interpolation predictions to
    optimize each training support. This run checks that bridge to the
    stipulated learner by constructing strictly positive weights and
    solving weighted least squares directly, in coefficient coordinates.

    We keep the fixed equal-leverage feature frames in dimensions 5, 6, 7.
    Each dimension has four energies, an attaining and a seeded arbitrary
    signal, and residual angles 0 and 0.3 radians: **48 dataset cases**.
    Every allowed support is audited, including deficient ones.

    For a support with one row dependence h, the barycentric coefficient
    of its basis obtained by deleting i is proportional to h_i²/q_i.
    Thus a strictly interior hull coefficient lambda_i is realized by
    q_i proportional to h_i²/lambda_i. Independent rows outside the
    circuit get positive weights too. We regularize boundary hull optima
    toward the uniform mixture at epsilon = 0.01, 0.00001, 0.00000001.

    At each epsilon the notebook constructs q, fits the ORIGINAL labels
    by positive-weight least squares, and compares predictions to the
    corresponding hull mixture. It also checks weighted stationarity,
    support rank, and the loss change toward the boundary optimum.

    All prediction comparisons use the SAME Euclidean coefficient-norm
    learner. Actual weights, support, labels, and predictions are exported.
    Tiny-epsilon fits may be ill-conditioned: diagnostics and failures
    remain in the CSV. The three epsilons are finite approximations,
    not a proof of the limiting identity for arbitrary designs.

    This is a direct numerical check of weight realization using a
    separate weighted-fit calculation; it still shares the feature frames
    and hull search with earlier runs. It cannot establish the full
    interpolation-hull theorem or universal residual-direction frontier.

    Run all cells on molab CPU. Download the support audit CSV and the
    smaller 48-case summary CSV. No input files or GPU are needed.
    """)
    return


@app.cell
def _(np):
    def hull_coefficients_59(vertices, faces):
        best = np.inf
        winner = None
        for face in faces:
            values = vertices[face]
            if len(face) == 1:
                local = np.ones(1)
            else:
                differences = (values[1:]-values[0]).T
                tail = np.linalg.lstsq(differences, -values[0], rcond=1e-12)[0]
                local = np.r_[1-tail.sum(), tail]
            if np.min(local) < -1e-9:
                continue
            local = np.maximum(local, 0)
            local /= local.sum()
            error = local@values
            objective = float(error@error)
            if objective < best:
                best = objective
                winner = np.zeros(len(vertices))
                winner[face] = local
        assert winner is not None
        return winner, best

    return (hull_coefficients_59,)


@app.cell
def _(combinations, energy_controls_56, hull_coefficients_59, make_frame_56, np, platform, prepare_models_56, time):
    def weight_audit_59():
        started = time.perf_counter()
        records = []
        cases = []
        for dimension in (5, 6, 7):
            features, frame, root, _ = make_frame_56(dimension)
            models = prepare_models_56(features)
            # Geometry is cached once; actual weighted fits are recomputed.
            geometry = []
            for selected, maps, faces in models:
                design = features[list(selected)]
                rank = int(np.linalg.matrix_rank(design, tol=1e-10))
                if len(selected) == rank:
                    geometry.append((selected, maps, faces, rank, None, None))
                else:
                    _, _, vh = np.linalg.svd(design.T, full_matrices=True)
                    dependence = vh[-1]
                    omitted_local = []
                    for basis in combinations(selected, rank):
                        if np.linalg.matrix_rank(features[list(basis)], tol=1e-10) == rank:
                            omitted_local.append(next(i for i,j in enumerate(selected) if j not in basis))
                    assert len(omitted_local) == len(maps)
                    assert all(abs(dependence[i]) > 1e-10 for i in omitted_local)
                    geometry.append((selected, maps, faces, rank, dependence, omitted_local))
            for energy_id, (energy, bound, pattern) in enumerate(energy_controls_56(dimension), 1):
                seed = 590000 + 1000*dimension + energy_id
                rng = np.random.default_rng(seed)
                control = np.array(list(pattern)*2+([0] if dimension%2 else []), dtype=float)
                for kind, raw in (("attaining signal", control), ("arbitrary signal", rng.normal(size=len(root)))):
                    signal = features@(features.T@(root*raw))
                    signal *= np.sqrt(float(energy))/np.linalg.norm(signal)
                    for theta in (0.0, 0.3):
                        labels = signal+frame@np.array([np.cos(theta),np.sin(theta)])
                        residual = labels-features@(features.T@labels)
                        residual_squared = float(residual@residual)
                        case_records = []
                        best_hull = np.inf
                        best_actual = np.inf
                        for support_id, (selected, maps, faces, rank, dependence, omitted) in enumerate(geometry, 1):
                            predictions = maps@labels
                            coefficients, objective = hull_coefficients_59(predictions-labels[None,:],faces)
                            best_hull = min(best_hull, objective/residual_squared)
                            for epsilon in ((0.0,) if dependence is None else (1e-2,1e-5,1e-8)):
                                target_coefficients = (1-epsilon)*coefficients+epsilon/len(coefficients)
                                weights = np.ones(len(selected))
                                if dependence is not None:
                                    for j, local in enumerate(omitted):
                                        weights[local] = dependence[local]**2/target_coefficients[j]
                                weights /= weights.sum()
                                design = features[list(selected)]
                                weighted_design = np.sqrt(weights)[:,None]*design
                                weighted_labels = np.sqrt(weights)*labels[list(selected)]
                                coefficient, _, numerical_rank, singular = np.linalg.lstsq(weighted_design,weighted_labels,rcond=1e-13)
                                actual = features@coefficient
                                expected = target_coefficients@predictions
                                actual_ratio = float(np.sum((actual-labels)**2))/residual_squared
                                mixture_ratio = float(np.sum((expected-labels)**2))/residual_squared
                                optimum_ratio = objective/residual_squared
                                prediction_error = float(np.linalg.norm(actual-expected)/(1+np.linalg.norm(expected)))
                                stationarity = float(np.linalg.norm(design.T@(weights*(design@coefficient-labels[list(selected)]))))
                                stationarity /= 1+float(np.linalg.norm(design.T@(weights*labels[list(selected)])))
                                approximation_gap = mixture_ratio-optimum_ratio
                                uniform_ratio = float(np.sum((predictions.mean(axis=0)-labels)**2))/residual_squared
                                convexity_upper = epsilon*max(0.0,uniform_ratio-optimum_ratio)
                                loss_tolerance = 2e-6*(1+abs(mixture_ratio))
                                passed = bool(np.all(weights>0) and numerical_rank==rank
                                              and prediction_error<=2e-6 and stationarity<=1e-10
                                              and actual_ratio>=1-1e-7
                                              and approximation_gap>=-1e-7
                                              and approximation_gap<=convexity_upper+1e-7
                                              and abs(actual_ratio-mixture_ratio)<=loss_tolerance)
                                if epsilon<=1e-8:
                                    best_actual = min(best_actual,actual_ratio)
                                row = dict(run=59,python_version=platform.python_version(),numpy_version=np.__version__,
                                           dimension=dimension,energy_case=energy_id,energy_exact=str(energy),
                                           signal_type=kind,seed=seed,residual_angle_radians=theta,
                                           support_id=support_id,support_one_based=";".join(str(i+1) for i in selected),
                                           selected_rows=len(selected),support_rank=rank,weighted_numerical_rank=int(numerical_rank),
                                           hull_vertices=len(predictions),epsilon=epsilon,
                                           selected_positive_weights=";".join(format(float(v),".17g") for v in weights),
                                           target_hull_coefficients=";".join(format(float(v),".17g") for v in target_coefficients),
                                           full_labels=";".join(format(float(v),".17g") for v in labels),
                                           actual_predictions=";".join(format(float(v),".17g") for v in actual),
                                           hull_optimum_ratio=optimum_ratio,regularized_mixture_ratio=mixture_ratio,
                                           actual_weighted_fit_ratio=actual_ratio,mixture_approximation_gap=approximation_gap,
                                           convexity_gap_upper_reference=convexity_upper,
                                           relative_prediction_error=prediction_error,scaled_stationarity_error=stationarity,
                                           largest_to_smallest_weight=float(weights.max()/weights.min()),
                                           nonzero_singular_condition=float(singular[0]/singular[rank-1]),
                                           prediction_tolerance=2e-6,passed=passed)
                                records.append(row)
                                case_records.append(row)
                        cases.append(dict(dimension=dimension,energy_exact=str(energy),signal_type=kind,
                                          residual_angle_radians=theta,supports=len(models),weighted_fits=len(case_records),
                                          best_hull_ratio=best_hull,best_actual_small_epsilon_ratio=best_actual,
                                          small_epsilon_loss_difference=best_actual-best_hull,
                                          max_relative_prediction_error=max(row['relative_prediction_error'] for row in case_records),
                                          failures=sum(not row['passed'] for row in case_records)))
        assert len(cases)==48
        assert sum(case['supports'] for case in cases)==14240
        return records, cases, time.perf_counter()-started

    return (weight_audit_59,)


@app.cell
def _(weight_audit_59):
    records_59, cases_59, elapsed_59 = weight_audit_59()
    return cases_59, elapsed_59, records_59


@app.cell
def _(cases_59, csv, elapsed_59, io, mo, records_59):
    _files = []
    for _name, _rows in (("run_59_positive_weight_support_audit.csv",records_59),
                         ("run_59_positive_weight_case_summary.csv",cases_59)):
        _buffer = io.StringIO()
        _writer = csv.DictWriter(_buffer,fieldnames=list(_rows[0]))
        _writer.writeheader()
        _writer.writerows(_rows)
        _files.append(mo.download(data=_buffer.getvalue().encode('utf-8'),filename=_name,
                                 mimetype='text/csv',label='Download '+_name))
    _passed = sum(row['passed'] for row in records_59)
    _error = max(row['relative_prediction_error'] for row in records_59)
    mo.vstack([
        mo.md(f"""
        ## Run 59 results

        **{_passed}/{len(records_59)} direct weighted-fit checks passed**
        across **48 dataset cases** and **14,240 support optimizations**.
        Maximum relative prediction discrepancy: **{_error:.3e}**.
        Time on this machine: **{elapsed_59:.1f} seconds**.

        Inspect failures together with rank, condition, weight ratios,
        and epsilon; they may indicate finite-precision trouble or an
        incorrect realization formula. A successful run supports the
        tested bridge from hull optimization to actual positive-weight
        training. It does not independently prove the bridge for all data.

        Download BOTH CSVs. All checks, including failures, are retained.
        """),
        mo.ui.table(cases_59,selection=None),
        *_files,
    ])
    return


if __name__ == '__main__':
    app.run()
