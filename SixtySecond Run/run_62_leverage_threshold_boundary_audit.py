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
def _(mo):
    mo.md(r"""
    # Run 62 · Leverage-threshold boundary and rank audit

    Run 61's high-precision checks supported the optimized values on its
    selected supports. We now stress the draft's predicted discontinuity
    in the leverage-cap law for d=5 and d=7, with N=d+2 and budget d+1.

    Write mu = 1 + progress*(mu_star-1). Use progress values
    **0, 1/2, 0.99, 0.9999, 1-1e-8, 1-1e-10, 1, 1+1e-10, 1+1e-8**.
    This gives **18 datasets and 5,724 support audits**. Caps and the
    theorem reference use exact rational inputs and 80-digit decimal
    evaluation. Features and optimization remain floating point.

    Below the threshold, construct the proposed three-direction hard
    frame. At/above it, use the orthogonal two-group hard frame; those
    above-threshold cases reuse the threshold frame and are boundary
    checks, not independent new examples. Equalize the two extreme scores.

    Audit every allowed support. Its theoretical row rank is determined
    by the known residual direction groups, and compared with the numeric
    rank at 1e-12. Full-rank supports are optimized using basis-fit hulls.
    For deficient supports, a seeded coefficient direction gives a
    numerical distance to each row span. An explicitly recorded large
    signal scale makes the resulting distance lower bound exceed the
    reference. We do NOT form or fit those large translated labels.

    The deficient-support argument uses the fact that a minimum Euclidean
    norm fit lies in its selected row span; it is a numerical check of the
    distance bound, not a fresh independent proof. The target is a sharp
    cap law, not a fixed-energy result: the label translation is unbounded.

    Reference agreement, rank consistency, and each support's optimizer
    gap are reported separately. A large nonwinning-support gap can flag
    precision sensitivity even when the best value matches. Every failure
    is retained. These diagnostics are not rigorous interval certificates.

    The summary reference check allows 5e-7 best-value/bracket error;
    the separate all-support gap flag uses 1e-7. Local preflight found
    wide-bracket flags in some very-near-threshold cases, with the best
    computed values still agreeing closely. Do not interpret an optimizer
    precision flag alone as a counterexample to the theorem.

    Run all cells on molab CPU. No CSV input or GPU is needed.
    Download BOTH the 18-case summary and the all-support audit CSVs.
    """)
    return


@app.cell
def _(Decimal, Fraction, localcontext, np):
    def threshold_fixture_62(dimension, progress):
        k = (dimension+1)//2
        total = dimension+2
        threshold = 1+Fraction(1,(k+1)*(2*k-1))
        cap = 1+progress*(threshold-1)
        if progress >= 1:
            counts = (k+1,k)
            frame = np.array([[1/np.sqrt(counts[0]),0.0]]*counts[0]
                             +[[0.0,1/np.sqrt(counts[1])]]*counts[1])
            groups = np.array([0]*counts[0]+[1]*counts[1])
        else:
            L = float(1-cap*Fraction(dimension,total))
            mass_a, mass_b = k*L, 2-(k+1)*L
            projection = (mass_b**2-mass_a**2-L**2)/(2*L)
            vertical = np.sqrt(max(0.0,mass_a**2-projection**2))
            angles = np.array([np.arctan2(vertical,projection),np.arctan2(-vertical,-L-projection)])/2
            directions = np.column_stack((np.cos(angles),np.sin(angles)))
            frame = np.array([np.sqrt(mass_a/k)*directions[0]]*k
                             +[np.sqrt(mass_b/k)*directions[1]]*k+[[np.sqrt(L),0.0]])
            counts = (k,k)
            groups = np.array([0]*k+[1]*k+[2])
        features = np.linalg.qr(frame,mode='complete')[0][:,2:]
        masses = np.sum(frame**2,axis=1)
        group_masses = (masses[:counts[0]],masses[counts[0]:sum(counts)])
        partner = np.array([a.sum()-a.max() for a in group_masses])
        factors = partner/(1-partner)
        directions = frame[[0,counts[0]]]/np.sqrt(masses[[0,counts[0]]])[:,None]
        response_direction = np.linalg.solve(np.sqrt(factors)[:,None]*directions,np.ones(2))
        response_direction /= np.linalg.norm(response_direction)
        residual = frame@response_direction
        with localcontext() as ctx:
            ctx.prec=80
            dec=lambda q: Decimal(q.numerator)/Decimal(q.denominator)
            if progress>=1:
                reference=1+dec(Fraction(k*(k-1),2*k-1))
            else:
                Ld=dec(1-cap*Fraction(dimension,total))
                p=(1-k*Ld)*((k+1)*Ld-1)
                denominator=2+(k-2)*Ld-2*(k-1)*p+2*(p*(1+(k-1)*Ld+(k-1)**2*p)).sqrt()
                reference=1+(k-1)*(1-Ld)/denominator
        return features,frame,groups,residual,cap,threshold,reference

    return (threshold_fixture_62,)


@app.cell
def _(Fraction, combinations, minimize_hull_56, np, platform, threshold_fixture_62, time):
    def boundary_audit_62():
        started=time.perf_counter()
        support_rows=[]
        cases=[]
        progresses=[Fraction(0),Fraction(1,2),Fraction(99,100),Fraction(9999,10000),
                    1-Fraction(1,10**8),1-Fraction(1,10**10),Fraction(1),
                    1+Fraction(1,10**10),1+Fraction(1,10**8)]
        for dimension in (5,7):
            for case_id,progress in enumerate(progresses,1):
                features,frame,groups,residual,cap,threshold,reference=threshold_fixture_62(dimension,progress)
                total=len(features)
                norm=float(residual@residual)
                target=float(reference)
                rng=np.random.default_rng(620000+dimension*100+case_id)
                direction=rng.normal(size=dimension)
                direction/=np.linalg.norm(direction)
                pending=[]
                full_values=[]
                distances=[]
                for size in range(1,total):
                    for selected in combinations(range(total),size):
                        omitted=[i for i in range(total) if i not in selected]
                        complement_rank=1 if len(set(groups[omitted]))==1 else 2
                        expected_rank=size-2+complement_rank
                        design=features[list(selected)]
                        numerical_rank=int(np.linalg.matrix_rank(design,tol=1e-12))
                        row=dict(run=62,python_version=platform.python_version(),numpy_version=np.__version__,
                                 dimension=dimension,case_id=case_id,progress_exact=str(progress),cap_exact=str(cap),
                                 threshold_exact=str(threshold),theorem_reference_decimal=str(reference),
                                 support_one_based=';'.join(str(i+1) for i in selected),
                                 expected_rank=expected_rank,numerical_rank=numerical_rank,
                                 rank_agreement=numerical_rank==expected_rank,
                                 centered_ratio_lower=None,centered_ratio_upper=None,centered_support_gap=None,
                                 generic_direction_distance_squared=None,translated_ratio_lower_reference=None)
                        if expected_rank==dimension:
                            predictions=[]
                            for basis in combinations(selected,dimension):
                                missing=[i for i in range(total) if i not in basis]
                                if len(set(groups[missing]))<2:
                                    continue
                                predictions.append(features@np.linalg.solve(features[list(basis)],residual[list(basis)]))
                            vertices=np.array(predictions)-residual[None,:]
                            faces=[list(f) for length in range(1,len(vertices)+1) for f in combinations(range(len(vertices)),length)]
                            lo,hi,gap=minimize_hull_56(vertices,faces)
                            row.update(centered_ratio_lower=lo/norm,centered_ratio_upper=hi/norm,centered_support_gap=gap/norm)
                            full_values.append((lo/norm,hi/norm,gap/norm))
                        else:
                            _,_,vh=np.linalg.svd(design,full_matrices=False)
                            basis=vh[:expected_rank]
                            missed=direction-basis.T@(basis@direction)
                            distance=float(missed@missed)
                            row['generic_direction_distance_squared']=distance
                            distances.append(distance)
                        pending.append(row)
                minimum_distance=min(distances)
                distance_resolved=minimum_distance>1e-12
                shift_squared=(target+1)*norm/minimum_distance if minimum_distance>0 else float('inf')
                for row in pending:
                    if row['generic_direction_distance_squared'] is not None:
                        row['translated_ratio_lower_reference']=1+shift_squared*row['generic_direction_distance_squared']/norm
                    row['optimizer_gap_below_1e_7']=row['centered_support_gap'] is None or row['centered_support_gap']<=1e-7
                    support_rows.append(row)
                lower=min(v[0] for v in full_values)
                upper=min(v[1] for v in full_values)
                largest_gap=max(v[2] for v in full_values)
                measured_mu=float(np.max(np.sum(features**2,axis=1))/(dimension/total))
                frame_error=float(np.max(np.abs(frame.T@frame-np.eye(2))))
                rank_ok=all(row['rank_agreement'] for row in pending)
                reference_ok=bool(abs(upper-target)<=5e-7 and upper-lower<=5e-7
                                  and measured_mu<=float(cap)+1e-10 and frame_error<=1e-12
                                  and rank_ok and distance_resolved)
                cases.append(dict(run=62,dimension=dimension,case_id=case_id,progress_exact=str(progress),
                                  cap_exact=str(cap),threshold_exact=str(threshold),measured_mu=measured_mu,
                                  branch='subthreshold' if progress<1 else 'threshold_or_above',
                                  theorem_reference_decimal=str(reference),full_rank_best_lower=lower,full_rank_best_upper=upper,
                                  best_value_minus_reference=upper-target,largest_full_rank_support_gap=largest_gap,
                                  all_support_gaps_below_1e_7=largest_gap<=1e-7,
                                  all_support_ranks_agree=rank_ok,deficient_supports=len(distances),
                                  minimum_direction_distance_squared=minimum_distance,distance_numerically_resolved=distance_resolved,
                                  chosen_signal_scale_squared=shift_squared,
                                  minimum_translated_ratio_lower_reference=1+shift_squared*minimum_distance/norm,
                                  coefficient_direction=';'.join(format(float(v),'.17g') for v in direction),
                                  full_rank_supports=len(full_values),all_supports=len(pending),
                                  frame_column_one=';'.join(format(float(v),'.17g') for v in frame[:,0]),
                                  frame_column_two=';'.join(format(float(v),'.17g') for v in frame[:,1]),
                                  residual_values=';'.join(format(float(v),'.17g') for v in residual),
                                  frame_error=frame_error,reference_passed=reference_ok))
        assert len(cases)==18
        assert len(support_rows)==5724
        return cases,support_rows,time.perf_counter()-started

    return (boundary_audit_62,)


@app.cell
def _(boundary_audit_62):
    cases_62,supports_62,elapsed_62=boundary_audit_62()
    return cases_62,elapsed_62,supports_62


@app.cell
def _(cases_62,csv,elapsed_62,io,mo,supports_62):
    _passed=sum(row['reference_passed'] for row in cases_62)
    _gap_cases=sum(row['all_support_gaps_below_1e_7'] for row in cases_62)
    _downloads=[]
    for _name,_rows in (('run_62_threshold_case_summary.csv',cases_62),('run_62_threshold_support_audit.csv',supports_62)):
        _buffer=io.StringIO()
        _writer=csv.DictWriter(_buffer,fieldnames=list(_rows[0]))
        _writer.writeheader()
        _writer.writerows(_rows)
        _downloads.append(mo.download(data=_buffer.getvalue().encode('utf-8'),filename=_name,mimetype='text/csv',label='Download '+_name))
    mo.vstack([
        mo.md(f"""
        ## Run 62 results

        **{_passed}/18 cases passed reference checks.**
        **{_gap_cases}/18 cases had every full-rank support gap below 1e-7.**
        Audited **5,724 supports**. Runtime: **{elapsed_62:.1f} seconds**.

        Reference checks and all-support gap diagnostics are separate.
        Near-threshold rank loss or large nonwinning gaps require further
        precision review. Full-rank ratios use centered labels; the
        deficient-support lower reference uses a numerically estimated
        row-span distance and a recorded theoretical label translation.
        It is not a direct fit of large translated labels or an exact proof.

        The threshold frame changes direction-group structure; the jump
        is not being asserted for a single smoothly varying fixed dataset.
        A successful finite audit supports these constructed examples,
        not every dataset allowed by the cap. Download BOTH CSVs.
        """),
        mo.ui.table(cases_62,selection=None),
        *_downloads,
    ])
    return


if __name__=='__main__':
    app.run()
