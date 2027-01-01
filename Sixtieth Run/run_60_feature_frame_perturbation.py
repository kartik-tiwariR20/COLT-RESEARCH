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
    # Run 60 · Perturb the feature frame and measure the leverage cap

    Runs 56–58 varied residuals and signals while fixing the feature frame.
    Run 59 checked actual positive-weight realization. Here the design
    itself changes. We apply seeded row-plane rotations to the two-column
    residual frame. This preserves its orthonormal columns, but generally
    changes row masses and therefore the feature leverages.

    For d = 5, 6, 7, use the original frame plus five perturbation sizes:
    **0.001, 0.01, 0.03, 0.1, 0.3 radians**. Each size uses a separately
    seeded sequence of row-plane rotations, so this is not a monotone
    perturbation path. At four energies, project the earlier attaining
    signal into the NEW feature space and restore its energy.

    **72 cases; 21,360 all-support optimizations.**

    We measure mu = max(h_i)/(d/(d+2)) and evaluate the draft C_d(mu).
    The measured cap is a separate theorem reference checked per case.
    The old fixed-frame energy frontier is only an exploratory comparison:
    exceeding it on a changed frame would NOT refute its fixed-frame claim.

    Residuals are the first rotated frame column, with norm one. Every
    feature representation is orthonormal, so the learner convention
    agrees with the earlier fixed-frame convention. We check geometry,
    energy, support optimality gaps, and zero-energy recovery. Baseline
    frames must reproduce the earlier attaining ratios.

    All frame entries, signal entries, and residual entries are exported
    for reconstruction. Tiny singular values or a failed numerical gap
    check require inspection; every failure is retained. The optimizer
    shares earlier support-hull machinery and is not an independent proof.
    This finite search establishes neither a universal energy bound over
    frames nor novelty or proof correctness of the cap theorem.

    Run all cells on molab CPU. No previous CSV or GPU is needed.
    Download the single results CSV and return it for analysis.
    """)
    return


@app.cell
def _(np):
    def cap_reference_60(dimension, mu):
        if dimension % 2 == 0:
            return 1+dimension/4, "even plateau", None
        k = (dimension+1)//2
        threshold = 1+1/((k+1)*(2*k-1))
        if mu >= threshold:
            return 1+k*(k-1)/(2*k-1), "odd plateau", threshold
        L = 1-mu*dimension/(dimension+2)
        p = (1-k*L)*((k+1)*L-1)
        if p < -1e-12:
            raise ValueError("Invalid cap-curve domain.")
        p = max(p, 0.0)
        denominator = 2+(k-2)*L-2*(k-1)*p+2*np.sqrt(p*(1+(k-1)*L+(k-1)**2*p))
        return 1+(k-1)*(1-L)/denominator, "odd subthreshold curve", threshold

    def rotate_frame_60(frame, angle_scale, seed):
        rotated = frame.copy()
        if angle_scale:
            rng = np.random.default_rng(seed)
            for _ in range(3*len(frame)):
                i, j = rng.choice(len(frame), size=2, replace=False)
                angle = rng.uniform(-angle_scale, angle_scale)
                c, s = np.cos(angle), np.sin(angle)
                old_i, old_j = rotated[i].copy(), rotated[j].copy()
                rotated[i] = c*old_i+s*old_j
                rotated[j] = -s*old_i+c*old_j
        return rotated

    return cap_reference_60, rotate_frame_60


@app.cell
def _(cap_reference_60, energy_controls_56, make_frame_56, np, platform, prepare_models_56, rotate_frame_60, solve_all_supports_56, time):
    def frame_audit_60():
        started = time.perf_counter()
        rows = []
        tolerance = 1e-7
        for dimension in (5,6,7):
            _, original_frame, original_root, _ = make_frame_56(dimension)
            total = dimension+2
            for perturbation_id, scale in enumerate((0.0,0.001,0.01,0.03,0.1,0.3)):
                seed = 600000+dimension*100+perturbation_id
                frame = rotate_frame_60(original_frame,scale,seed)
                features = np.linalg.qr(frame,mode='complete')[0][:,2:]
                leverages = np.sum(features**2,axis=1)
                mu = max(1.0,float(leverages.max()/(dimension/total)))
                cap, branch, threshold = cap_reference_60(dimension,mu)
                models = prepare_models_56(features)
                frame_error = float(np.max(np.abs(frame.T@frame-np.eye(2))))
                feature_error = float(np.max(np.abs(features.T@features-np.eye(dimension))))
                orthogonality_error = float(np.max(np.abs(features.T@frame)))
                residual = frame[:,0]
                frame_displacement = float(np.linalg.norm(frame-original_frame))
                for energy_id,(energy,balanced_bound,pattern) in enumerate(energy_controls_56(dimension),1):
                    raw = np.array(list(pattern)*2+([0] if dimension%2 else []),dtype=float)
                    projected = features@(features.T@(original_root*raw))
                    assert np.linalg.norm(projected)>1e-12
                    signal = projected*np.sqrt(float(energy))/np.linalg.norm(projected)
                    labels = signal+residual
                    full_signal = features@(features.T@labels)
                    full_residual = labels-full_signal
                    residual_squared = float(full_residual@full_residual)
                    energy_measured = float(full_signal@full_signal)/residual_squared
                    lo,hi,gap,winner = solve_all_supports_56(models,labels,residual_squared)
                    baseline_ok = scale!=0 or abs(hi-float(balanced_bound))<=tolerance
                    relation = ("above old fixed-frame frontier" if lo>float(balanced_bound)+tolerance else
                                "below old fixed-frame frontier" if hi<float(balanced_bound)-tolerance else
                                "within tolerance of old fixed-frame frontier")
                    passed = bool(lo>=1-tolerance and hi-lo<=tolerance and gap<=tolerance
                                  and hi<=cap+tolerance and baseline_ok
                                  and frame_error<=1e-12 and feature_error<=1e-12 and orthogonality_error<=1e-12
                                  and abs(residual_squared-1)<=1e-12
                                  and abs(energy_measured-float(energy))<=tolerance
                                  and (energy!=0 or abs(hi-1)<=tolerance))
                    rows.append(dict(run=60,python_version=platform.python_version(),numpy_version=np.__version__,
                                     dimension=dimension,available_rows=total,selection_budget=dimension+1,
                                     seed=seed,perturbation_id=perturbation_id,row_rotation_angle_scale=scale,
                                     frame_displacement_frobenius=frame_displacement,
                                     energy_case=energy_id,energy_exact=str(energy),energy_measured=energy_measured,
                                     measured_max_leverage=float(leverages.max()),measured_mu=mu,
                                     measured_min_residual_row_mass=float(np.min(np.sum(frame**2,axis=1))),
                                     cap_reference=cap,cap_branch=branch,odd_cap_threshold=threshold,
                                     old_fixed_frame_frontier_exact=str(balanced_bound),
                                     frame_column_one=";".join(format(float(v),'.17g') for v in frame[:,0]),
                                     frame_column_two=";".join(format(float(v),'.17g') for v in frame[:,1]),
                                     physical_signal_values=";".join(format(float(v),'.17g') for v in signal),
                                     leverages=";".join(format(float(v),'.17g') for v in leverages),
                                     supports_optimized=len(models),best_ratio_lower=lo,best_ratio_upper=hi,
                                     ratio_interval_width=hi-lo,largest_support_optimality_gap=gap,
                                     winning_support_one_based=";".join(str(i+1) for i in winner),
                                     delta_from_cap_lower=lo-cap,delta_from_cap_upper=hi-cap,
                                     delta_from_old_frontier_lower=lo-float(balanced_bound),
                                     delta_from_old_frontier_upper=hi-float(balanced_bound),
                                     old_frontier_comparison=relation,frame_orthonormality_error=frame_error,
                                     feature_orthonormality_error=feature_error,frame_feature_orthogonality_error=orthogonality_error,
                                     residual_norm_error=abs(residual_squared-1),energy_error=abs(energy_measured-float(energy)),
                                     acceptance_tolerance=tolerance,passed=passed))
        assert len(rows)==72
        assert sum(row['supports_optimized'] for row in rows)==21360
        return rows,time.perf_counter()-started

    return (frame_audit_60,)


@app.cell
def _(frame_audit_60):
    results_60,elapsed_60 = frame_audit_60()
    return elapsed_60,results_60


@app.cell
def _(csv, elapsed_60, io, mo, results_60):
    _passed = sum(row['passed'] for row in results_60)
    _above = sum(row['old_frontier_comparison']=='above old fixed-frame frontier' for row in results_60)
    _gap = max(row['largest_support_optimality_gap'] for row in results_60)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer,fieldnames=list(results_60[0]))
    _writer.writeheader()
    _writer.writerows(results_60)
    mo.vstack([
        mo.md(f"""
        ## Run 60 results

        **{_passed}/72 numerical checks passed**, with **21,360 support
        optimizations**. Largest support gap: **{_gap:.3e}**.
        There are **{_above} cases above the OLD fixed-frame frontier**.
        Time on this machine: **{elapsed_60:.1f} seconds**.

        An old-frontier exceedance on a perturbed frame is a new-scope
        finding, not a refutation of a claim that fixes the frame. Read
        it together with measured mu and the cap branch. No exceedance
        does not prove a universal energy frontier across feature frames.
        All numerical failures and all findings are exported.
        """),
        mo.ui.table(results_60,selection=None),
        mo.download(data=_buffer.getvalue().encode('utf-8'),filename='run_60_feature_frame_perturbation.csv',
                    mimetype='text/csv',label='Download all 72 frame-perturbation cases'),
    ])
    return


if __name__=='__main__':
    app.run()
