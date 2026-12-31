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
    from fractions import Fraction
    from itertools import combinations

    import marimo as mo
    import numpy as np

    return Fraction, combinations, csv, io, mo, np


@app.cell
def _(mo):
    mo.md(r"""
    # Run 54 · Independently challenge the global seven-feature bound

    Run 53 checked symmetric signals without frozen cost coefficients.
    This run uses the direct feature-matrix solver on arbitrary
    signals: one-group contrasts, the group-mean/singleton direction,
    and generic random mixtures, alongside sharp symmetric controls.

    Six energies, ten signals per energy, and all 510 allowed
    supports give 60 cases and 30,600 support optimizations.
    The signals are projected into the feature space and normalized
    to the prescribed energy.

    Each computed best ratio must obey the global curve.
    Sharp controls must attain it. This finite numerical check uses
    interpolation fits and convex hulls, without the energy-decomposition
    argument used in the theorem. Run on CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Optimize weights through attainable predictions

    Every selected design in this frame has either independent
    rows or exactly one linear dependence. When rows are independent,
    its minimum-norm interpolant is fixed for every positive weighting.

    When the support has one dependence, enumerate its maximal
    independent row subsets and their minimum-norm interpolation
    predictions. The closure of the weighted least-squares
    predictions is their convex hull. This follows by expressing
    the weighted normal equations in the support's rank-dimensional
    feature span, using the adjacent-basis argument.

    We minimize full-data squared error on that hull by enumerating
    its faces. A first-order convexity bound gives a lower bound
    as well as the feasible upper bound for each support.
    Taking minima across all supports brackets the best ratio.
    The theorem bounds the best ratio from above; only the sharp
    controls must attain it. The tolerance is 10^-7.

    An orthonormal full feature basis is used to preserve the
    stipulated Euclidean minimum-norm convention. The residual
    has squared norm one, so the full-data loss ratio equals the
    unnormalized squared prediction error.
    """)
    return


@app.cell
def _(combinations, np):
    _build_masses=np.array([7/72]*8+[2/9])
    root=np.sqrt(_build_masses)
    _build_signs=np.array([1]*4+[-1]*4+[0])
    _build_residual_frame=np.column_stack((root,root*_build_signs/np.sqrt(7/9)))
    features=np.linalg.qr(_build_residual_frame,mode="complete")[0][:,2:]
    support_models=[]
    _build_face_cache={}
    for _build_size in range(1,9):
        for _build_selected in combinations(range(9),_build_size):
            _build_omitted=set(range(9))-set(_build_selected)
            _build_omitted_types={int(_build_signs[_build_i]) for _build_i in _build_omitted}
            _build_known_rank=_build_size-1 if len(_build_omitted_types)==1 else _build_size
            assert _build_known_rank<=7
            _build_rank=int(np.linalg.matrix_rank(features[list(_build_selected)],tol=1e-10))
            assert _build_rank==_build_known_rank
            _build_maps=[]
            for _build_basis in combinations(_build_selected,_build_rank):
                _build_design=features[list(_build_basis)]
                if np.linalg.matrix_rank(_build_design,tol=1e-10)!=_build_rank:
                    continue
                _build_prediction_map=features@np.linalg.pinv(_build_design,rcond=1e-10)
                _build_full_map=np.zeros((9,9))
                _build_full_map[:,list(_build_basis)]=_build_prediction_map
                _build_maps.append(_build_full_map)
            assert _build_maps
            _build_count=len(_build_maps)
            if _build_count not in _build_face_cache:
                _build_face_cache[_build_count]=[
                    list(_build_face) for _build_face_size in range(1,_build_count+1)
                    for _build_face in combinations(range(_build_count),_build_face_size)
                ]
            support_models.append((_build_selected,np.stack(_build_maps),_build_face_cache[_build_count]))
    assert len(support_models)==510
    return features, root, support_models


@app.cell
def _(np):
    def minimize_hull(vertices,faces):
        count=len(vertices)
        if count==1:
            value=float(vertices[0]@vertices[0])
            return value,value,0.0
        best=np.inf
        coefficients=None
        for face in faces:
            values=vertices[face]
            if len(face)==1:
                local=np.ones(1)
            else:
                differences=(values[1:]-values[0]).T
                tail=np.linalg.lstsq(differences,-values[0],rcond=1e-12)[0]
                local=np.r_[1-tail.sum(),tail]
            if local.min() < -1e-9:
                continue
            local=np.maximum(local,0)
            local/=local.sum()
            prediction=local@values
            objective=float(prediction@prediction)
            if objective<best:
                best=objective
                coefficients=np.zeros(count)
                coefficients[face]=local
        assert coefficients is not None
        prediction=coefficients@vertices
        gradient=2*(vertices@prediction)
        gap=max(0.0,float(gradient@coefficients-gradient.min()))
        return max(0.0,best-gap),best,gap

    return (minimize_hull,)



@app.cell
def _(Fraction, features, minimize_hull, np, root, support_models):
    rng=np.random.default_rng(5407)
    parameters=tuple(map(Fraction,("1/3","2/5","1/2","3/5","3/4","9/10")))
    tolerance=1e-7
    results=[]
    for q in parameters:
        energy=27*(1+q*q)/(5*(1+3*q)**2)
        bound=Fraction(27,20)+energy*(1-q)**2/(8*(1+q*q))
        assert bound==Fraction(9,8)+energy*(1+3*q*q)/(6*(1+q*q))
        assert bound<=1+energy/2
        cases=[
            ("sharp symmetric control",np.array([-1,-float(q),float(q),1]*2+[0])),
            ("first-group contrast",np.array([-3,-1,1,3]+[0]*5,dtype=float)),
            ("second-group contrast",np.array([0]*4+[-3,-1,1,3]+[0],dtype=float)),
            ("group means and singleton",np.array([1]*8+[-3.5],dtype=float)),
        ]
        for trial in range(6):
            cases.append((f"independent mixture {trial+1}",rng.normal(size=9)))
        for name,raw in cases:
            projected=features@(features.T@(root*raw))
            norm=float(np.linalg.norm(projected))
            assert norm>1e-12
            signal=projected*np.sqrt(float(energy))/norm
            labels=root+signal
            global_lower=np.inf
            global_upper=np.inf
            best_support=None
            worst_gap=0.0
            for selected,maps,faces in support_models:
                vertices=maps@labels-labels[None,:]
                lower,upper,gap=minimize_hull(vertices,faces)
                global_lower=min(global_lower,lower)
                if upper<global_upper:
                    global_upper=upper
                    best_support=selected
                worst_gap=max(worst_gap,gap)
            control=name=="sharp symmetric control"
            passed=(
                global_upper<=float(bound)+tolerance
                and global_upper-global_lower<=tolerance
                and worst_gap<=tolerance
            )
            if control:
                passed=passed and abs(global_upper-float(bound))<=tolerance
            results.append({
                "seed":5407,"numpy_version":np.__version__,
                "reference_q":str(q),"energy":str(energy),
                "signal_case":name,
                "raw_signal_values":";".join(format(x,".17g") for x in raw),
                "is_attaining_control":control,
                "supports_optimized":len(support_models),
                "exact_global_bound":str(bound),
                "numerical_lower_bound":global_lower,
                "numerical_upper_bound":global_upper,
                "global_bracket_width":global_upper-global_lower,
                "largest_support_optimality_gap":worst_gap,
                "upper_bound_minus_theorem":global_upper-float(bound),
                "attaining_support_one_based":";".join(str(i+1) for i in best_support),
                "acceptance_tolerance":tolerance,
                "passed":passed,
            })
    assert len(results)==60
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _passed=sum(row["passed"] for row in results)
    _excess=max(row["upper_bound_minus_theorem"] for row in results)
    _controls=sum(row["is_attaining_control"] and row["passed"] for row in results)
    _gap=max(row["largest_support_optimality_gap"] for row in results)
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack([
        mo.md(f"""
        ## Independent global-bound validation results

        **{_passed} of 60 cases** passed across **30,600 support
        optimizations**. All **{_controls} attaining controls**
        matched the bound. The largest upper bound minus the theorem
        was **{_excess:.2e}**. The largest per-support optimality
        gap was **{_gap:.2e}**.

        All outcomes are exported. The solver used feature matrices
        and attainable predictions, without the frozen support-cost
        certificate. The attainable-hull characterization is a shared
        mathematical assumption of this computational check.
        """),
        mo.ui.table(results[::10],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_54_independent_global_bound_checks.csv",
                    mimetype="text/csv",label="Download all 60 independent checks"),
    ])
    return


if __name__=="__main__":
    app.run()
