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
def _():
    from decimal import Decimal, localcontext
    return (Decimal, localcontext)

@app.cell
def _(Decimal, Fraction, localcontext, np):

    def threshold_fixture_62(dimension, progress):
        k = (dimension + 1) // 2
        total = dimension + 2
        threshold = 1 + Fraction(1, (k + 1) * (2 * k - 1))
        cap = 1 + progress * (threshold - 1)
        if progress >= 1:
            counts = (k + 1, k)
            frame = np.array([[1 / np.sqrt(counts[0]), 0.0]] * counts[0] + [[0.0, 1 / np.sqrt(counts[1])]] * counts[1])
            groups = np.array([0] * counts[0] + [1] * counts[1])
        else:
            L = float(1 - cap * Fraction(dimension, total))
            mass_a, mass_b = (k * L, 2 - (k + 1) * L)
            projection = (mass_b ** 2 - mass_a ** 2 - L ** 2) / (2 * L)
            vertical = np.sqrt(max(0.0, mass_a ** 2 - projection ** 2))
            angles = np.array([np.arctan2(vertical, projection), np.arctan2(-vertical, -L - projection)]) / 2
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            frame = np.array([np.sqrt(mass_a / k) * directions[0]] * k + [np.sqrt(mass_b / k) * directions[1]] * k + [[np.sqrt(L), 0.0]])
            counts = (k, k)
            groups = np.array([0] * k + [1] * k + [2])
        features = np.linalg.qr(frame, mode='complete')[0][:, 2:]
        masses = np.sum(frame ** 2, axis=1)
        group_masses = (masses[:counts[0]], masses[counts[0]:sum(counts)])
        partner = np.array([a.sum() - a.max() for a in group_masses])
        factors = partner / (1 - partner)
        directions = frame[[0, counts[0]]] / np.sqrt(masses[[0, counts[0]]])[:, None]
        response_direction = np.linalg.solve(np.sqrt(factors)[:, None] * directions, np.ones(2))
        response_direction /= np.linalg.norm(response_direction)
        residual = frame @ response_direction
        with localcontext() as ctx:
            ctx.prec = 80
            dec = lambda q: Decimal(q.numerator) / Decimal(q.denominator)
            if progress >= 1:
                reference = 1 + dec(Fraction(k * (k - 1), 2 * k - 1))
            else:
                Ld = dec(1 - cap * Fraction(dimension, total))
                p = (1 - k * Ld) * ((k + 1) * Ld - 1)
                denominator = 2 + (k - 2) * Ld - 2 * (k - 1) * p + 2 * (p * (1 + (k - 1) * Ld + (k - 1) ** 2 * p)).sqrt()
                reference = 1 + (k - 1) * (1 - Ld) / denominator
        return (features, frame, groups, residual, cap, threshold, reference)
    return (threshold_fixture_62,)

@app.cell
def _(Decimal, combinations, localcontext):

    def decimal_solve_61(matrix, rhs):
        """Pivoted Gaussian elimination; all arithmetic uses caller context."""
        n = len(rhs)
        a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
            if a[pivot][col] == 0:
                raise ArithmeticError('Singular face or basis system')
            a[col], a[pivot] = (a[pivot], a[col])
            for i in range(col + 1, n):
                factor = a[i][col] / a[col][col]
                for j in range(col + 1, n + 1):
                    a[i][j] -= factor * a[col][j]
                a[i][col] = Decimal(0)
        x = [Decimal(0)] * n
        for i in range(n - 1, -1, -1):
            x[i] = (a[i][n] - sum((a[i][j] * x[j] for j in range(i + 1, n)))) / a[i][i]
        return x

    def decimal_hull_61(vertices, precision):
        with localcontext() as ctx:
            ctx.prec = precision
            m, n = (len(vertices), len(vertices[0]))
            gram = [[sum((vertices[i][k] * vertices[j][k] for k in range(n))) for j in range(m)] for i in range(m)]
            scale = max(Decimal(1), max((abs(v) for row in gram for v in row)))
            best = None
            best_weights = None
            rejected_singular = 0
            for size in range(1, m + 1):
                for face in combinations(range(m), size):
                    if size == 1:
                        local = [Decimal(1)]
                    else:
                        system = [[gram[i][j] / scale for j in face] + [Decimal(1)] for i in face]
                        system.append([Decimal(1)] * size + [Decimal(0)])
                        try:
                            local = decimal_solve_61(system, [Decimal(0)] * size + [Decimal(1)])[:-1]
                        except ArithmeticError:
                            rejected_singular += 1
                            continue
                    if min(local) < Decimal('-1e-30'):
                        continue
                    local = [max(Decimal(0), v) for v in local]
                    total = sum(local)
                    local = [v / total for v in local]
                    error = [sum((w * vertices[i][k] for w, i in zip(local, face))) for k in range(n)]
                    value = sum((v * v for v in error))
                    if best is None or value < best:
                        best = value
                        best_weights = [Decimal(0)] * m
                        for i, w in zip(face, local):
                            best_weights[i] = w
            assert best is not None
            error = [sum((best_weights[i] * vertices[i][k] for i in range(m))) for k in range(n)]
            gradient = [2 * sum((vertices[i][k] * error[k] for k in range(n))) for i in range(m)]
            gap = max(Decimal(0), sum((w * g for w, g in zip(best_weights, gradient))) - min(gradient))
            return (best, gap, best_weights, rejected_singular)

    def rebuild_vertices_61(features, labels, selected, rank, precision):
        with localcontext() as ctx:
            ctx.prec = precision
            x = [[Decimal.from_float(float(v)) for v in row] for row in features]
            y = [Decimal.from_float(float(v)) for v in labels]
            rebuilt = []
            for basis in selected:
                design = [x[i] for i in basis]
                gram = [[sum((a * b for a, b in zip(left, right))) for right in design] for left in design]
                dual = decimal_solve_61(gram, [y[i] for i in basis])
                coefficient = [sum((design[i][j] * dual[i] for i in range(rank))) for j in range(len(x[0]))]
                rebuilt.append([sum((a * b for a, b in zip(row, coefficient))) - target for row, target in zip(x, y)])
            return rebuilt
    return (decimal_hull_61, decimal_solve_61, rebuild_vertices_61)


@app.cell
def _(mo):
    mo.md(r"""
    # Run 63 · High-precision replay of the cap-threshold warnings

    Run 62's supplied export matched the cap formula in best values,
    but two case brackets and four all-support gap flags failed their
    tolerances. We replay the four warning cases, plus exact-threshold
    controls: d=5,7 and progress = 1-1e-8, 1-1e-10, 1.

    **6 datasets; all 158 structurally full-rank supports.**
    We repeat the float calculation, rebuild each basis-interpolation
    prediction at 60 and 90 digits, and solve each hull at both precisions.
    We also solve the stored float-vertex hull at 90 digits. Thus errors
    from forming vertices can be distinguished from hull optimization.

    The same 60/90-digit KKT implementation as Run 61 is reused; precision
    agreement is not an independent algorithmic or formal proof. Inputs
    are the exact decimal values of the generated binary64 features and
    labels, not an exact symbolic encoding of the ideal frame.

    Full-data least-squares loss is recomputed at each decimal precision
    for normalization. Supports and bases are chosen by the ideal frame's
    known direction-group structure. This audits ALL structurally full-rank
    supports in these six cases, not all datasets or all real-valued frames.

    Structurally deficient supports and their translated-label distance
    bounds remain those of Run 62; they are not re-certified here.
    Rounding can break exact dependencies in stored features, so this
    audit must not be described as a full exact-rank theorem certificate.

    A support reference pass requires decimal gap and precision agreement
    at 1e-25. Old-float absolute bracket consistency at 1e-7 is a SEPARATE
    diagnostic, as is relative float agreement at 1e-10. Very costly,
    nonwinning supports can have substantial absolute drift despite small
    relative drift; no such flags are removed. The case-level cap-reference
    check is 5e-7. Decimal arithmetic is not interval arithmetic.

    Run all cells on molab CPU. No CSV input, GPU, or additional numerical
    package is required. Download BOTH CSVs for analysis.
    """)
    return


@app.cell
def _(Decimal, decimal_solve_61, localcontext):
    def full_loss_decimal_63(features, labels, precision):
        with localcontext() as ctx:
            ctx.prec=precision
            x=[[Decimal.from_float(float(v)) for v in row] for row in features]
            y=[Decimal.from_float(float(v)) for v in labels]
            d=len(x[0])
            gram=[[sum(row[i]*row[j] for row in x) for j in range(d)] for i in range(d)]
            rhs=[sum(row[j]*value for row,value in zip(x,y)) for j in range(d)]
            w=decimal_solve_61(gram,rhs)
            residual=[value-sum(a*b for a,b in zip(row,w)) for row,value in zip(x,y)]
            return sum(v*v for v in residual)

    return (full_loss_decimal_63,)


@app.cell
def _(Decimal, Fraction, combinations, decimal_hull_61, full_loss_decimal_63, localcontext, minimize_hull_56, np, platform, rebuild_vertices_61, threshold_fixture_62, time):
    def threshold_replay_63():
        started=time.perf_counter()
        records=[]
        cases=[]
        for dimension in (5,7):
            for old_case_id,progress in ((5,1-Fraction(1,10**8)),(6,1-Fraction(1,10**10)),(7,Fraction(1))):
                features,frame,groups,labels,cap,threshold,target=threshold_fixture_62(dimension,progress)
                total=len(features)
                denominator60=full_loss_decimal_63(features,labels,60)
                denominator90=full_loss_decimal_63(features,labels,90)
                float_residual=labels-features@(features.T@labels)
                float_denominator=float(float_residual@float_residual)
                case_records=[]
                for size in (dimension,dimension+1):
                    for selected in combinations(range(total),size):
                        omitted=[i for i in range(total) if i not in selected]
                        expected_rank=size-2+(1 if len(set(groups[omitted]))==1 else 2)
                        if expected_rank!=dimension:
                            continue
                        bases=[]
                        float_predictions=[]
                        for basis in combinations(selected,dimension):
                            missing=[i for i in range(total) if i not in basis]
                            if len(set(groups[missing]))<2:
                                continue
                            bases.append(basis)
                            float_predictions.append(features@np.linalg.solve(features[list(basis)],labels[list(basis)]))
                        vertices=np.array(float_predictions)-labels[None,:]
                        faces=[list(face) for n in range(1,len(vertices)+1) for face in combinations(range(len(vertices)),n)]
                        flo,fhi,fgap=minimize_hull_56(vertices,faces)
                        flo,fhi,fgap=flo/float_denominator,fhi/float_denominator,fgap/float_denominator
                        stored=[[Decimal.from_float(float(v)) for v in row] for row in vertices]
                        stored_value,stored_gap,_,_=decimal_hull_61(stored,90)
                        rebuilt60=rebuild_vertices_61(features,labels,bases,dimension,60)
                        rebuilt90=rebuild_vertices_61(features,labels,bases,dimension,90)
                        value60,gap60,_,_=decimal_hull_61(rebuilt60,60)
                        value90,gap90,coefficients90,_=decimal_hull_61(rebuilt90,90)
                        with localcontext() as ctx:
                            ctx.prec=90
                            ratio60,ratio90=value60/denominator60,value90/denominator90
                            scaled_gap60,scaled_gap90=gap60/denominator60,gap90/denominator90
                            lower90=ratio90-scaled_gap90
                            stored_ratio=stored_value/denominator90
                            precision_difference=abs(ratio60-ratio90)
                            vertex_drift=max(abs(a-b) for ra,rb in zip(stored,rebuilt90) for a,b in zip(ra,rb))
                            float_difference=abs(Decimal.from_float(fhi)-ratio90)
                            stored_difference=abs(stored_ratio-ratio90)
                            bracket_ok=Decimal.from_float(flo)-Decimal('1e-7')<=ratio90<=Decimal.from_float(fhi)+Decimal('1e-7')
                            scaled_float_difference=float_difference/(1+abs(ratio90))
                            scaled_float_ok=scaled_float_difference<=Decimal('1e-10')
                            reference_ok=bool(precision_difference<=Decimal('1e-25')
                                              and max(scaled_gap60,scaled_gap90,stored_gap/denominator90)<=Decimal('1e-25')
                                              and ratio90>=1-Decimal('1e-10'))
                        row=dict(run=63,python_version=platform.python_version(),numpy_version=np.__version__,
                                 dimension=dimension,run62_case_id=old_case_id,progress_exact=str(progress),
                                 cap_exact=str(cap),threshold_exact=str(threshold),theorem_reference_decimal=str(target),
                                 support_one_based=';'.join(str(i+1) for i in selected),hull_vertices=len(bases),
                                 float_lower=flo,float_upper=fhi,float_support_gap=fgap,
                                 rebuilt60_ratio=str(ratio60),rebuilt90_ratio=str(ratio90),rebuilt90_lower=str(lower90),
                                 rebuilt60_gap=str(scaled_gap60),rebuilt90_gap=str(scaled_gap90),
                                 stored_vertices90_ratio=str(stored_ratio),stored_vertices90_gap=str(stored_gap/denominator90),
                                 precision60_to90_difference=str(precision_difference),
                                 float_to_rebuilt_difference=str(float_difference),
                                 scaled_float_to_rebuilt_difference=str(scaled_float_difference),
                                 float_scaled_agreement_at_1e_10=bool(scaled_float_ok),
                                 stored_to_rebuilt_difference=str(stored_difference),
                                 largest_vertex_component_drift=str(vertex_drift),
                                 full_data_residual_squared90=str(denominator90),
                                 decimal90_barycentric_weights=';'.join(str(v) for v in coefficients90),
                                 old_float_bracket_consistent=bool(bracket_ok),reference_passed=reference_ok)
                        records.append(row)
                        case_records.append(row)
                with localcontext() as ctx:
                    ctx.prec=90
                    best_lower=min(Decimal(row['rebuilt90_lower']) for row in case_records)
                    best_upper=min(Decimal(row['rebuilt90_ratio']) for row in case_records)
                    delta=best_upper-target
                    global_gap=best_upper-best_lower
                    case_ok=all(row['reference_passed'] for row in case_records) and abs(delta)<=Decimal('5e-7') and global_gap<=Decimal('1e-25')
                cases.append(dict(run=63,dimension=dimension,run62_case_id=old_case_id,progress_exact=str(progress),
                                  cap_exact=str(cap),threshold_exact=str(threshold),full_rank_supports=len(case_records),
                                  theorem_reference_decimal=str(target),best_full_rank_rebuilt90_lower=str(best_lower),
                                  best_full_rank_rebuilt90_upper=str(best_upper),best_full_rank_decimal_width=str(global_gap),
                                  best_value_minus_reference=str(delta),
                                  largest_float_support_gap=max(row['float_support_gap'] for row in case_records),
                                  largest_rebuilt90_gap=str(max(Decimal(row['rebuilt90_gap']) for row in case_records)),
                                  maximum_precision_difference=str(max(Decimal(row['precision60_to90_difference']) for row in case_records)),
                                  all_selected_support_references_passed=all(row['reference_passed'] for row in case_records),
                                  old_float_absolute_bracket_failures=sum(not row['old_float_bracket_consistent'] for row in case_records),
                                  float_scaled_agreement_at_1e_10=all(row['float_scaled_agreement_at_1e_10'] for row in case_records),
                                  case_reference_passed=bool(case_ok),
                                  frame_column_one=';'.join(format(float(v),'.17g') for v in frame[:,0]),
                                  frame_column_two=';'.join(format(float(v),'.17g') for v in frame[:,1]),
                                  residual_labels=';'.join(format(float(v),'.17g') for v in labels)))
        assert len(cases)==6 and len(records)==158
        return cases,records,time.perf_counter()-started

    return (threshold_replay_63,)


@app.cell
def _(threshold_replay_63):
    cases_63,supports_63,elapsed_63=threshold_replay_63()
    return cases_63,elapsed_63,supports_63


@app.cell
def _(cases_63,csv,elapsed_63,io,mo,supports_63):
    _passed=sum(row['reference_passed'] for row in supports_63)
    _case_passed=sum(row['case_reference_passed'] for row in cases_63)
    _float_absolute_failures=sum(not row['old_float_bracket_consistent'] for row in supports_63)
    _float_scaled_passes=sum(row['float_scaled_agreement_at_1e_10'] for row in supports_63)
    _downloads=[]
    for _name,_rows in (('run_63_threshold_decimal_case_summary.csv',cases_63),
                       ('run_63_threshold_decimal_support_audit.csv',supports_63)):
        _buffer=io.StringIO()
        _writer=csv.DictWriter(_buffer,fieldnames=list(_rows[0]))
        _writer.writeheader()
        _writer.writerows(_rows)
        _downloads.append(mo.download(data=_buffer.getvalue().encode('utf-8'),filename=_name,
                                     mimetype='text/csv',label='Download '+_name))
    mo.vstack([
        mo.md(f"""
        ## Run 63 results

        **{_passed}/158 structurally full-rank supports passed reference checks.**
        **{_case_passed}/6 cases passed summary checks.**
        **{_float_absolute_failures} old-float absolute bracket flags** remain;
        **{_float_scaled_passes}/158** meet the separate scaled float target.
        Time on this machine: **{elapsed_63:.1f} seconds**.

        Inspect high-precision gap, 60-to-90-digit agreement, and formula
        discrepancy separately. Passing results address the tested float
        input model and structurally full-rank support family. They do not
        independently certify deficient-support translation bounds, exact
        rank in the ideal frame, or the universal cap theorem.

        All failures are retained. Download BOTH CSVs.
        """),
        mo.ui.table(cases_63,selection=None),
        *_downloads,
    ])
    return


if __name__=='__main__':
    app.run()
