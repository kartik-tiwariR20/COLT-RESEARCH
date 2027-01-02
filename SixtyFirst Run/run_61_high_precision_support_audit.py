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
def _(np):

    def cap_reference_60(dimension, mu):
        if dimension % 2 == 0:
            return (1 + dimension / 4, 'even plateau', None)
        k = (dimension + 1) // 2
        threshold = 1 + 1 / ((k + 1) * (2 * k - 1))
        if mu >= threshold:
            return (1 + k * (k - 1) / (2 * k - 1), 'odd plateau', threshold)
        L = 1 - mu * dimension / (dimension + 2)
        p = (1 - k * L) * ((k + 1) * L - 1)
        if p < -1e-12:
            raise ValueError('Invalid cap-curve domain.')
        p = max(p, 0.0)
        denominator = 2 + (k - 2) * L - 2 * (k - 1) * p + 2 * np.sqrt(p * (1 + (k - 1) * L + (k - 1) ** 2 * p))
        return (1 + (k - 1) * (1 - L) / denominator, 'odd subthreshold curve', threshold)

    def rotate_frame_60(frame, angle_scale, seed):
        rotated = frame.copy()
        if angle_scale:
            rng = np.random.default_rng(seed)
            for _ in range(3 * len(frame)):
                i, j = rng.choice(len(frame), size=2, replace=False)
                angle = rng.uniform(-angle_scale, angle_scale)
                c, s = (np.cos(angle), np.sin(angle))
                old_i, old_j = (rotated[i].copy(), rotated[j].copy())
                rotated[i] = c * old_i + s * old_j
                rotated[j] = -s * old_i + c * old_j
        return rotated
    return (cap_reference_60, rotate_frame_60)


@app.cell
def _():
    from decimal import Decimal, localcontext
    return Decimal, localcontext


@app.cell
def _(mo):
    mo.md(r"""
    # Run 61 · High-precision audit of the Run 60 numerical gaps

    Run 60 passed its 1e-7 tolerance, but its largest support gap was
    about 1.88e-8. This run checks whether higher-precision arithmetic
    resolves those numerical gaps before using them in sharper claims.

    Rebuild the SAME original and 0.001-radian perturbed frames, using
    Run 60's seeds. For d = 5, 6, 7, use its first positive energy and
    saturation energy: **12 dataset cases and 3,560 ordinary all-support
    optimizations**. For each case select the support with the largest
    ordinary gap and the support with the smallest ordinary upper value.
    If they coincide, audit that support only: **at most 24 support audits**.

    Each selected support is recomputed three ways:
    1. A new decimal KKT face solver at 60 digits on the stored float vertices.
    2. The same solver at 90 digits, to check precision agreement.
    3. Rebuild basis-interpolation predictions from features and labels at
       90 digits, then solve the resulting hull at 90 digits.

    The decimal solver uses Gaussian elimination on equality-constrained
    Gram systems; the earlier solver uses NumPy least squares on vertex
    differences. Both enumerate hull faces, so this is a different numeric
    calculation, not a wholly independent mathematical reduction.

    Stored float inputs are converted to their EXACT decimal values.
    Increasing arithmetic precision does not add information to those
    inputs. Basis identities and rank choices remain those of the float
    model, especially on structurally deficient baseline supports. This
    is not a certified computation on the ideal real-valued feature frame.

    **Reference pass** checks decimal convergence, gap diagnostics and
    consistency with the ordinary 1e-7 bracket. A separate **1e-10 agreement
    flag** reports whether the original float answer meets a tighter
    target; it may fail and is retained as a research finding.

    Only selected supports are recomputed in decimal. Their results are
    NOT a new high-precision global optimum over every support. Decimal
    arithmetic here is not directed interval arithmetic or a formal proof.

    Run all cells on molab CPU. No previous CSV, GPU or extra math package
    is needed. Download BOTH the case and selected-support CSVs.
    """)
    return


@app.cell
def _(Decimal, combinations, localcontext):
    def decimal_solve_61(matrix, rhs):
        """Pivoted Gaussian elimination; all arithmetic uses caller context."""
        n = len(rhs)
        a = [list(row)+[rhs[i]] for i,row in enumerate(matrix)]
        for col in range(n):
            pivot = max(range(col,n),key=lambda i:abs(a[i][col]))
            if a[pivot][col] == 0:
                raise ArithmeticError('Singular face or basis system')
            a[col],a[pivot] = a[pivot],a[col]
            for i in range(col+1,n):
                factor = a[i][col]/a[col][col]
                for j in range(col+1,n+1):
                    a[i][j] -= factor*a[col][j]
                a[i][col] = Decimal(0)
        x = [Decimal(0)]*n
        for i in range(n-1,-1,-1):
            x[i] = (a[i][n]-sum(a[i][j]*x[j] for j in range(i+1,n)))/a[i][i]
        return x

    def decimal_hull_61(vertices, precision):
        with localcontext() as ctx:
            ctx.prec = precision
            m,n = len(vertices),len(vertices[0])
            gram = [[sum(vertices[i][k]*vertices[j][k] for k in range(n)) for j in range(m)] for i in range(m)]
            scale = max(Decimal(1),max(abs(v) for row in gram for v in row))
            best = None
            best_weights = None
            rejected_singular = 0
            for size in range(1,m+1):
                for face in combinations(range(m),size):
                    if size == 1:
                        local = [Decimal(1)]
                    else:
                        system = [[gram[i][j]/scale for j in face]+[Decimal(1)] for i in face]
                        system.append([Decimal(1)]*size+[Decimal(0)])
                        try:
                            local = decimal_solve_61(system,[Decimal(0)]*size+[Decimal(1)])[:-1]
                        except ArithmeticError:
                            rejected_singular += 1
                            continue
                    if min(local) < Decimal('-1e-30'):
                        continue
                    local = [max(Decimal(0),v) for v in local]
                    total = sum(local)
                    local = [v/total for v in local]
                    error = [sum(w*vertices[i][k] for w,i in zip(local,face)) for k in range(n)]
                    value = sum(v*v for v in error)
                    if best is None or value < best:
                        best = value
                        best_weights = [Decimal(0)]*m
                        for i,w in zip(face,local):
                            best_weights[i] = w
            assert best is not None
            error = [sum(best_weights[i]*vertices[i][k] for i in range(m)) for k in range(n)]
            gradient = [2*sum(vertices[i][k]*error[k] for k in range(n)) for i in range(m)]
            gap = max(Decimal(0),sum(w*g for w,g in zip(best_weights,gradient))-min(gradient))
            return best,gap,best_weights,rejected_singular

    def rebuild_vertices_61(features, labels, selected, rank, precision):
        with localcontext() as ctx:
            ctx.prec = precision
            x = [[Decimal.from_float(float(v)) for v in row] for row in features]
            y = [Decimal.from_float(float(v)) for v in labels]
            # Valid bases are passed in; the numerical rank protocol is unchanged.
            rebuilt = []
            for basis in selected:
                design = [x[i] for i in basis]
                gram = [[sum(a*b for a,b in zip(left,right)) for right in design] for left in design]
                dual = decimal_solve_61(gram,[y[i] for i in basis])
                coefficient = [sum(design[i][j]*dual[i] for i in range(rank)) for j in range(len(x[0]))]
                rebuilt.append([sum(a*b for a,b in zip(row,coefficient))-target for row,target in zip(x,y)])
            return rebuilt

    return decimal_hull_61, decimal_solve_61, rebuild_vertices_61


@app.cell
def _(Decimal, combinations, decimal_hull_61, energy_controls_56, localcontext, make_frame_56, minimize_hull_56, np, platform, prepare_models_56, rebuild_vertices_61, rotate_frame_60, time):
    def precision_audit_61():
        started = time.perf_counter()
        records = []
        cases = []
        for dimension in (5,6,7):
            _, original_frame, root, _ = make_frame_56(dimension)
            for perturbation_id,scale in ((0,0.0),(1,0.001)):
                seed = 600000+dimension*100+perturbation_id
                frame = rotate_frame_60(original_frame,scale,seed)
                features = np.linalg.qr(frame,mode='complete')[0][:,2:]
                models = prepare_models_56(features)
                controls = energy_controls_56(dimension)
                for energy_id in (1,3):
                    energy,bound,pattern = controls[energy_id]
                    raw = np.array(list(pattern)*2+([0] if dimension%2 else []),dtype=float)
                    signal = features@(features.T@(root*raw))
                    signal *= np.sqrt(float(energy))/np.linalg.norm(signal)
                    labels = signal+frame[:,0]
                    residual = labels-features@(features.T@labels)
                    residual_squared = float(residual@residual)
                    ordinary = []
                    for support_id,(selected,maps,faces) in enumerate(models):
                        vertices = maps@labels-labels[None,:]
                        lo,hi,gap = minimize_hull_56(vertices,faces)
                        ordinary.append((lo/residual_squared,hi/residual_squared,gap/residual_squared,support_id))
                    worst = max(ordinary,key=lambda item:item[2])[3]
                    winner = min(ordinary,key=lambda item:item[1])[3]
                    selected_ids = sorted({worst,winner})
                    case_records = []
                    for support_id in selected_ids:
                        selected,maps,_ = models[support_id]
                        lo,hi,gap,_ = ordinary[support_id]
                        vertices_float = maps@labels-labels[None,:]
                        vertices_decimal = [[Decimal.from_float(float(v)) for v in row] for row in vertices_float]
                        value60,gap60,_,_ = decimal_hull_61(vertices_decimal,60)
                        value90,gap90,weights90,singular90 = decimal_hull_61(vertices_decimal,90)
                        rank = int(np.linalg.matrix_rank(features[list(selected)],tol=1e-10))
                        bases = [basis for basis in combinations(selected,rank)
                                 if np.linalg.matrix_rank(features[list(basis)],tol=1e-10)==rank]
                        assert len(bases)==len(maps)
                        rebuilt = rebuild_vertices_61(features,labels,bases,rank,90)
                        rebuilt_value,rebuilt_gap,_,_ = decimal_hull_61(rebuilt,90)
                        with localcontext() as ctx:
                            ctx.prec = 90
                            denominator = Decimal.from_float(residual_squared)
                            ratio60,ratio90,rebuilt_ratio = value60/denominator,value90/denominator,rebuilt_value/denominator
                            scaled_gap60,scaled_gap90,scaled_rebuilt_gap = gap60/denominator,gap90/denominator,rebuilt_gap/denominator
                            precision_difference = abs(ratio60-ratio90)
                            vertex_drift = max(abs(a-b) for row_a,row_b in zip(vertices_decimal,rebuilt) for a,b in zip(row_a,row_b))
                            float_difference = abs(Decimal.from_float(hi)-ratio90)
                            rebuilt_difference = abs(Decimal.from_float(hi)-rebuilt_ratio)
                            bracket_ok = Decimal.from_float(lo)-Decimal('1e-7')<=ratio90<=Decimal.from_float(hi)+Decimal('1e-7')
                            tight_ok = float_difference<=Decimal('1e-10') and rebuilt_difference<=Decimal('1e-10')
                            reference_ok = bool(precision_difference<=Decimal('1e-25')
                                                and max(scaled_gap60,scaled_gap90,scaled_rebuilt_gap)<=Decimal('1e-25')
                                                and bracket_ok and rebuilt_ratio>=Decimal(1)-Decimal('1e-7'))
                        row = dict(run=61,python_version=platform.python_version(),numpy_version=np.__version__,
                                   dimension=dimension,energy_exact=str(energy),seed=seed,row_rotation_angle_scale=scale,
                                   support_id=support_id+1,support_one_based=';'.join(str(i+1) for i in selected),
                                   support_rank=rank,hull_vertices=len(maps),is_float_winner=support_id==winner,
                                   is_largest_gap_support=support_id==worst,float_lower=lo,float_upper=hi,float_support_gap=gap,
                                   decimal60_ratio=str(ratio60),decimal90_ratio=str(ratio90),rebuilt90_ratio=str(rebuilt_ratio),
                                   decimal60_gap=str(scaled_gap60),decimal90_gap=str(scaled_gap90),rebuilt90_gap=str(scaled_rebuilt_gap),
                                   precision60_to90_difference=str(precision_difference),float_to_decimal_difference=str(float_difference),
                                   float_to_rebuilt_difference=str(rebuilt_difference),largest_vertex_component_drift=str(vertex_drift),
                                   decimal90_barycentric_weights=';'.join(str(v) for v in weights90),
                                   singular_faces_skipped_at90=singular90,old_bracket_consistent=bool(bracket_ok),
                                   float_agreement_at_1e_10=bool(tight_ok),reference_passed=reference_ok,
                                   frame_column_one=';'.join(format(float(v),'.17g') for v in frame[:,0]),
                                   frame_column_two=';'.join(format(float(v),'.17g') for v in frame[:,1]),
                                   full_labels=';'.join(format(float(v),'.17g') for v in labels))
                        records.append(row)
                        case_records.append(row)
                    cases.append(dict(dimension=dimension,energy_exact=str(energy),seed=seed,row_rotation_angle_scale=scale,
                                      ordinary_supports=len(models),ordinary_global_lower=min(item[0] for item in ordinary),
                                      ordinary_global_upper=min(item[1] for item in ordinary),
                                      ordinary_largest_support_gap=max(item[2] for item in ordinary),
                                      selected_support_audits=len(case_records),
                                      reference_passed=all(row['reference_passed'] for row in case_records),
                                      float_agreement_at_1e_10=all(row['float_agreement_at_1e_10'] for row in case_records)))
        assert len(cases)==12
        assert sum(row['ordinary_supports'] for row in cases)==3560
        return records,cases,time.perf_counter()-started

    return (precision_audit_61,)


@app.cell
def _(precision_audit_61):
    supports_61,cases_61,elapsed_61 = precision_audit_61()
    return cases_61,elapsed_61,supports_61


@app.cell
def _(cases_61,csv,elapsed_61,io,mo,supports_61):
    _passed = sum(row['reference_passed'] for row in supports_61)
    _tight = sum(row['float_agreement_at_1e_10'] for row in supports_61)
    _downloads = []
    for _name,_rows in (('run_61_high_precision_case_summary.csv',cases_61),
                       ('run_61_high_precision_support_audit.csv',supports_61)):
        _buffer = io.StringIO()
        _writer = csv.DictWriter(_buffer,fieldnames=list(_rows[0]))
        _writer.writeheader()
        _writer.writerows(_rows)
        _downloads.append(mo.download(data=_buffer.getvalue().encode('utf-8'),filename=_name,
                                     mimetype='text/csv',label='Download '+_name))
    mo.vstack([
        mo.md(f"""
        ## Run 61 results

        **{_passed}/{len(supports_61)} selected supports passed reference checks.**
        **{_tight}/{len(supports_61)} met the separate 1e-10 float-agreement target.**
        There were 12 dataset cases and 3,560 ordinary all-support optimizations.
        Time on this machine: **{elapsed_61:.1f} seconds**.

        Read precision convergence, decimal gaps, and vertex-reconstruction
        drift separately. A tight-target failure can reveal float sensitivity
        even if the earlier 1e-7 check passed. A reference failure must be
        investigated rather than counted as a theorem counterexample.

        Decimal checks cover selected supports and the stored floating-point
        input model. They do not certify the ideal real-valued frame or the
        global optimum of every support. All failures are retained.
        Download BOTH CSVs for analysis.
        """),
        mo.ui.table(cases_61,selection=None),
        mo.ui.table(supports_61,selection=None),
        *_downloads,
    ])
    return


if __name__=='__main__':
    app.run()
