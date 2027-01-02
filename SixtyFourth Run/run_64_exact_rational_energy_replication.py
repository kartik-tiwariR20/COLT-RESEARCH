# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import io
    import platform
    import random
    import time
    from fractions import Fraction
    from itertools import combinations

    import marimo as mo

    return Fraction, combinations, csv, io, mo, platform, random, time


@app.cell
def _(mo):
    mo.md(r"""
    # Run 64 · Exact rational replication of the energy formulas

    Run 63 checked near-threshold full-rank supports in high precision.
    This run returns to the fixed equal-leverage energy frontiers and
    checks them with a separately written Fraction-based implementation.
    No NumPy, binary64 feature matrix, SVD, or numerical optimizer is used.

    Work directly in the ideal weighted-coordinate feature space:
    V = {z : <z,1>_m = <z,s>_m = 0}, with the earlier rational masses.
    The evaluation kernel is
    K(i,j) = delta(i,j)/m_i - 1 - s_i*s_j/<s,s>_m.
    It represents row evaluation in this space and specifies the exact
    geometry without constructing irrational orthonormal feature columns.

    For every support, enumerate its exact independent row bases. Build
    the centered-label interpolation predictions by rational elimination.
    Minimize their weighted squared norm by exact rational hull-face KKT
    systems, and check the simplex first-order optimality gap is EXACTLY
    zero. Missing signal components give the separate energy term.

    **890 exact support models** across dimensions 5,6,7 are built once.
    **24 dataset cases** then perform **7,120 case-support evaluations**:
    12 earlier attaining controls and 12 seeded integer signal directions
    projected into V, at the same energy budgets as Runs 56–59.

    The energy term uses the support-translation identity from the draft.
    Thus all final comparisons are rational even when normalizing a signal
    to a specified energy would require an irrational scalar. This run
    evaluates the identity, rather than explicitly generating those labels.

    This implementation is separate from the NumPy pipeline, but the
    interpolation-hull and support-translation assumptions are SHARED.
    Exact arithmetic verifies the encoded finite models and selected
    energies, not the universal theorems, their novelty, every energy,
    arbitrary residuals, or perturbed feature frames.

    The learner corresponds to minimum prediction norm, equivalently
    minimum coefficient norm in an orthonormal feature basis. It does not
    assert invariance for arbitrary coefficient-coordinate tie breaking.

    Run all cells on molab CPU. Download BOTH CSV exports. No input file,
    GPU, NumPy, SymPy, or additional mathematics package is required.
    """)
    return


@app.cell
def _(Fraction):
    def inverse_exact_64(matrix):
        n = len(matrix)
        a = [list(row)+[Fraction(int(i==j)) for j in range(n)] for i,row in enumerate(matrix)]
        for col in range(n):
            pivot = next((i for i in range(col,n) if a[i][col]),None)
            if pivot is None:
                raise ArithmeticError('Exactly singular matrix')
            a[col],a[pivot] = a[pivot],a[col]
            value = a[col][col]
            a[col] = [v/value for v in a[col]]
            for i in range(n):
                if i==col:
                    continue
                factor = a[i][col]
                if factor:
                    a[i] = [x-factor*y for x,y in zip(a[i],a[col])]
        return [row[n:] for row in a]

    def matvec_exact_64(matrix, vector):
        return tuple(sum(a*b for a,b in zip(row,vector)) for row in matrix)

    def inner_exact_64(left, right, masses):
        return sum(m*a*b for m,a,b in zip(masses,left,right))

    return inner_exact_64, inverse_exact_64, matvec_exact_64


@app.cell
def _(Fraction, combinations, inner_exact_64, inverse_exact_64, matvec_exact_64):
    def geometry_exact_64(dimension):
        total = dimension+2
        k = total//2
        odd = dimension%2
        repeated = Fraction(dimension,2*k*total) if odd else Fraction(1,total)
        masses = (repeated,)*(2*k)+((Fraction(2,total),) if odd else ())
        signs = (1,)*k+(-1,)*k+((0,) if odd else ())
        gamma = sum(m*s*s for m,s in zip(masses,signs))
        kernel = tuple(tuple(Fraction(int(i==j),1)/masses[i]-1-Fraction(signs[i]*signs[j],1)/gamma
                             for j in range(total)) for i in range(total))
        assert sum(masses)==1 and sum(m*s for m,s in zip(masses,signs))==0
        assert all(masses[i]*kernel[i][i]==Fraction(dimension,total) for i in range(total))
        return masses, signs, gamma, kernel

    def project_exact_64(vector,masses,signs,gamma):
        average = sum(m*x for m,x in zip(masses,vector))
        slope = sum(m*s*x for m,s,x in zip(masses,signs,vector))/gamma
        return tuple(Fraction(x)-average-slope*s for x,s in zip(vector,signs))

    def centered_hull_exact_64(vertices,masses):
        count = len(vertices)
        gram = [[inner_exact_64(a,b,masses) for b in vertices] for a in vertices]
        best = None
        best_weights = None
        singular = 0
        for size in range(1,count+1):
            for face in combinations(range(count),size):
                if size==1:
                    weights = (Fraction(1),)
                else:
                    matrix = [[gram[i][j] for j in face]+[Fraction(1)] for i in face]
                    matrix.append([Fraction(1)]*size+[Fraction(0)])
                    try:
                        inverse = inverse_exact_64(matrix)
                    except ArithmeticError:
                        singular += 1
                        continue
                    weights = tuple(inverse[i][-1] for i in range(size))
                if min(weights)<0:
                    continue
                value = sum(w*z*gram[i][j] for i,w in zip(face,weights) for j,z in zip(face,weights))
                if best is None or value<best:
                    best=value
                    best_weights=[Fraction(0)]*count
                    for i,w in zip(face,weights):
                        best_weights[i]=w
        assert best_weights is not None
        gradient = [2*sum(gram[i][j]*best_weights[j] for j in range(count)) for i in range(count)]
        gap = sum(w*g for w,g in zip(best_weights,gradient))-min(gradient)
        return best, gap, singular

    def support_models_exact_64(dimension):
        masses,signs,gamma,kernel = geometry_exact_64(dimension)
        total = len(masses)
        ones = (Fraction(1),)*total
        models=[]
        for size in range(1,total):
            for selected in combinations(range(total),size):
                omitted=[i for i in range(total) if i not in selected]
                rank=size-2+(1 if len({signs[i] for i in omitted})==1 else 2)
                maps=[]
                for basis in combinations(selected,rank):
                    matrix=[[kernel[i][j] for j in basis] for i in basis]
                    try:
                        inverse=inverse_exact_64(matrix)
                    except ArithmeticError:
                        continue
                    mapping=tuple(tuple(sum(kernel[i][basis[t]]*inverse[t][j] for t in range(rank))
                                        for j in range(rank)) for i in range(total))
                    maps.append((basis,mapping))
                assert maps
                centered=[matvec_exact_64(mapping,tuple(ones[i] for i in basis)) for basis,mapping in maps]
                c,gap,singular=centered_hull_exact_64(centered,masses)
                assert gap==0,(dimension,selected,gap)
                models.append((selected,rank,maps,c,gap,singular))
        assert len(models)==2**total-2
        return masses,signs,gamma,models

    return centered_hull_exact_64, geometry_exact_64, project_exact_64, support_models_exact_64


@app.cell
def _(Fraction):
    def controls_exact_64(dimension):
        if dimension==5:
            return [(Fraction(0),Fraction(1),(-1,0,1)),
                    (Fraction(4,9),Fraction(11,9),(-1,0,1)),
                    (Fraction(1),Fraction(31,24),(-1,0,1)),
                    (Fraction(28,9),Fraction(14,9),(-1,0,1))]
        q=Fraction(1,2)
        if dimension==6:
            energy=8*(1+q*q)/(1+3*q)**2
            value=Fraction(3,2)+energy*(1-q)**2/(8*(1+q*q))
            return [(Fraction(0),Fraction(1),(-1,-1,1,1)),
                    (Fraction(1),Fraction(3,2),(-1,-1,1,1)),
                    (energy,value,(-1,-q,q,1)),
                    (Fraction(20),Fraction(5,2),(-1,Fraction(-1,3),Fraction(1,3),1))]
        assert dimension==7
        energy=Fraction(27,5)*(1+q*q)/(1+3*q)**2
        value=Fraction(27,20)+energy*(1-q)**2/(8*(1+q*q))
        return [(Fraction(0),Fraction(1),(-1,-1,1,1)),
                (Fraction(1,2),Fraction(5,4),(-1,-1,1,1)),
                (energy,value,(-1,-q,q,1)),
                (Fraction(21,2),Fraction(15,8),(-1,Fraction(-1,3),Fraction(1,3),1))]

    return (controls_exact_64,)


@app.cell
def _(Fraction, controls_exact_64, inner_exact_64, matvec_exact_64, platform, project_exact_64, random, support_models_exact_64, time):
    def replicate_exact_64():
        started=time.perf_counter()
        models_export=[]
        case_export=[]
        for dimension in (5,6,7):
            masses,signs,gamma,models=support_models_exact_64(dimension)
            total=len(masses)
            for selected,rank,maps,centered,gap,singular in models:
                models_export.append(dict(run=64,dimension=dimension,
                                          support_one_based=';'.join(str(i+1) for i in selected),
                                          rank=rank,basis_interpolants=len(maps),
                                          centered_excess_exact=str(centered),exact_hull_optimality_gap=str(gap),
                                          exactly_singular_faces_skipped=singular))
            for energy_id,(energy,bound,pattern) in enumerate(controls_exact_64(dimension),1):
                seed=640000+dimension*100+energy_id
                rng=random.Random(seed)
                arbitrary=tuple(rng.randint(-9,9) for _ in range(total))
                control=tuple(pattern)*2+((0,) if dimension%2 else ())
                for kind,raw in (('attaining control',control),('seeded integer direction',arbitrary)):
                    signal=project_exact_64(raw,masses,signs,gamma)
                    signal_norm=inner_exact_64(signal,signal,masses)
                    assert signal_norm>0
                    values=[]
                    projection_consistency=True
                    interpolation_consistency=True
                    for selected,rank,maps,centered,gap,singular in models:
                        projected=None
                        for basis,mapping in maps:
                            candidate=matvec_exact_64(mapping,tuple(signal[i] for i in basis))
                            if projected is None:
                                projected=candidate
                            else:
                                projection_consistency=projection_consistency and candidate==projected
                            interpolation_consistency=interpolation_consistency and all(candidate[i]==signal[i] for i in selected)
                        missed=tuple(a-b for a,b in zip(signal,projected))
                        distance=inner_exact_64(missed,missed,masses)
                        ratio=1+centered+energy*distance/signal_norm
                        values.append((ratio,selected))
                    best,winner=min(values)
                    expected_ok=best==bound if kind=='attaining control' else best<=bound
                    passed=bool(expected_ok and projection_consistency and interpolation_consistency and best>=1)
                    case_export.append(dict(run=64,python_version=platform.python_version(),
                                            dimension=dimension,energy_case=energy_id,energy_exact=str(energy),
                                            signal_type=kind,seed=seed,raw_signal_values=';'.join(map(str,raw)),
                                            projected_signal_values=';'.join(map(str,signal)),
                                            projected_signal_norm_squared_exact=str(signal_norm),
                                            normalized_signal_constructed_explicitly=False,
                                            exact_best_ratio=str(best),frontier_reference_exact=str(bound),
                                            exact_difference_from_frontier=str(best-bound),
                                            winning_support_one_based=';'.join(str(i+1) for i in winner),
                                            case_support_evaluations=len(values),
                                            all_basis_signal_projections_agree=projection_consistency,
                                            all_selected_signal_values_interpolate=interpolation_consistency,
                                            comparison_type='exact equality' if kind=='attaining control' else 'exact upper-bound check',
                                            passed=passed))
        assert len(models_export)==890
        assert len(case_export)==24
        assert sum(row['case_support_evaluations'] for row in case_export)==7120
        return case_export,models_export,time.perf_counter()-started

    return (replicate_exact_64,)


@app.cell
def _(replicate_exact_64):
    cases_64,models_64,elapsed_64=replicate_exact_64()
    return cases_64,elapsed_64,models_64


@app.cell
def _(cases_64,csv,elapsed_64,io,mo,models_64):
    _passed=sum(row['passed'] for row in cases_64)
    _zero_gaps=sum(row['exact_hull_optimality_gap']=='0' for row in models_64)
    _downloads=[]
    for _name,_rows in (('run_64_exact_energy_case_summary.csv',cases_64),
                       ('run_64_exact_support_models.csv',models_64)):
        _buffer=io.StringIO()
        _writer=csv.DictWriter(_buffer,fieldnames=list(_rows[0]))
        _writer.writeheader()
        _writer.writerows(_rows)
        _downloads.append(mo.download(data=_buffer.getvalue().encode('utf-8'),filename=_name,
                                     mimetype='text/csv',label='Download '+_name))
    mo.vstack([
        mo.md(f"""
        ## Run 64 results

        **{_passed}/24 exact case checks passed.**
        **{_zero_gaps}/890 support models have exactly zero hull-optimality gap.**
        There were **7,120 case-support evaluations** using cached models.
        Runtime on this machine: **{elapsed_64:.1f} seconds**.

        Exact equalities and inequalities concern the ideal rational model,
        the listed signals/energies, and the encoded support reductions.
        They are not a proof over every signal, energy, residual or frame,
        and do not settle novelty. A failed construction assertion should
        be investigated before trusting the case comparisons.
        Download BOTH CSVs for the evidence archive.
        """),
        mo.ui.table(cases_64,selection=None),
        *_downloads,
    ])
    return


if __name__=='__main__':
    app.run()
