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
    from fractions import Fraction
    from itertools import combinations

    import marimo as mo
    import numpy as np

    return Fraction, combinations, csv, io, mo, np, platform


@app.cell
def _(mo):
    mo.md(r"""
    # Run 55 · Final computational reproducibility check

    This completes the planned Runs 46–55 validation batch.

    Recreate the five-, six-, and seven-feature controls from their
    residual frames. For each dimension, use ten attaining signal
    cases and ten arbitrary signal cases at the same energies.
    Optimize all allowed supports directly from features and labels.
    Then rebuild the support models from a row-permuted design and
    repeat each optimization.

    The batch contains **60 cases**, including zero energy,
    transitions, intermediate shapes, and saturation. It performs
    **35,600 support optimizations** across the original and
    permuted designs. All failures are retained in the export.

    These checks validate the specified fixed frames, residuals,
    orthonormal feature representation, and Euclidean minimum-norm
    learner. They do not independently validate novelty or every
    theorem developed during the project.

    Run on molab CPU. No previous CSV or network access is needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What must agree

    Each attaining control has a rational expected ratio. Arbitrary
    signals at the same energy must obey that global fixed-frame
    bound. Supports are solved using interpolation fits and their
    convex hulls, including deficient supports.

    Both row orders must produce the same best ratio. The
    first-order convex optimality gaps must be small on every
    support. The acceptance tolerance is 10^-7.

    The CSV records seeds, versions, exact reference bounds,
    both row orders' ratios, optimality gaps, and pass/fail.
    A successful run supports freezing this computational batch
    for the subsequent mathematical review.
    """)
    return



@app.cell
def _(combinations, np):
    def prepare_supports(features):
        row_count=len(features)
        models=[]
        face_cache={}
        for size in range(1,row_count):
            for selected in combinations(range(row_count),size):
                rank=int(np.linalg.matrix_rank(features[list(selected)],tol=1e-10))
                assert rank>0 and size-rank in (0,1)
                maps=[]
                for basis in combinations(selected,rank):
                    design=features[list(basis)]
                    if np.linalg.matrix_rank(design,tol=1e-10)!=rank:
                        continue
                    interpolation=features@np.linalg.pinv(design,rcond=1e-10)
                    matrix=np.zeros((row_count,row_count))
                    matrix[:,list(basis)]=interpolation
                    maps.append(matrix)
                assert maps
                count=len(maps)
                if count not in face_cache:
                    face_cache[count]=[
                        list(face) for size in range(1,count+1)
                        for face in combinations(range(count),size)
                    ]
                models.append((np.stack(maps),face_cache[count]))
        assert len(models)==2**row_count-2
        return models

    return (prepare_supports,)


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
def _(Fraction, np):
    def controls(dimension):
        if dimension==5:
            pattern=(-1,0,1)
            cases=[]
            for energy in map(Fraction,("0","1/10","4/9","1","2","3","28/9","4","6","10")):
                bound=min(1+energy/2,Fraction(7,6)+energy/8,Fraction(14,9))
                cases.append((energy,bound,pattern))
            return cases

        if dimension==6:
            cases=[
                (Fraction(0),Fraction(1),(-1,-1,1,1)),
                (Fraction(1,2),Fraction(5,4),(-1,-1,1,1)),
                (Fraction(1),Fraction(3,2),(-1,-1,1,1)),
            ]
            for energy in map(Fraction,("20/9","4","20")):
                cases.append((energy,min(Fraction(3,2)+energy/20,Fraction(5,2)),
                              (-1,Fraction(-1,3),Fraction(1,3),1)))
            multiplier=Fraction(8)
        else:
            assert dimension==7
            cases=[
                (Fraction(0),Fraction(1),(-1,-1,1,1)),
                (Fraction(1,4),Fraction(9,8),(-1,-1,1,1)),
                (Fraction(1,2),Fraction(5,4),(-1,-1,1,1)),
            ]
            for energy in map(Fraction,("3/2","4","21/2")):
                cases.append((energy,min(Fraction(27,20)+energy/20,Fraction(15,8)),
                              (-1,Fraction(-1,3),Fraction(1,3),1)))
            multiplier=Fraction(27,5)

        for q in map(Fraction,("2/5","1/2","3/5","3/4")):
            energy=multiplier*(1+q*q)/(1+3*q)**2
            intercept=Fraction(3,2) if dimension==6 else Fraction(27,20)
            bound=intercept+energy*(1-q)**2/(8*(1+q*q))
            cases.append((energy,bound,(-1,-q,q,1)))
        assert len(cases)==10
        return cases

    def fixture(dimension):
        total=dimension+2
        k=total//2
        odd=dimension%2
        mass=Fraction(dimension,2*k*total) if odd else Fraction(1,total)
        masses=[float(mass)]*(2*k)+([2/total] if odd else [])
        root=np.sqrt(np.array(masses))
        signs=np.array([1]*k+[-1]*k+([0] if odd else []))
        frame=np.column_stack((root,root*signs/np.sqrt(np.sum(root**2*signs**2))))
        features=np.linalg.qr(frame,mode="complete")[0][:,2:]
        np.testing.assert_allclose(frame.T@frame,np.eye(2),atol=1e-12)
        np.testing.assert_allclose(np.sum(features**2,axis=1),dimension/total,atol=1e-12)
        return features,root

    return controls,fixture


@app.cell
def _(Fraction, controls, fixture, minimize_hull, np, platform, prepare_supports):
    def solve(models,labels):
        lower=np.inf
        upper=np.inf
        largest_gap=0.0
        for maps,faces in models:
            vertices=maps@labels-labels[None,:]
            lo,hi,gap=minimize_hull(vertices,faces)
            lower=min(lower,lo)
            upper=min(upper,hi)
            largest_gap=max(largest_gap,gap)
        return lower,upper,largest_gap

    seed=5507
    rng=np.random.default_rng(seed)
    tolerance=1e-7
    results=[]
    for dimension in (5,6,7):
        features,root=fixture(dimension)
        permutation=rng.permutation(len(root))
        original_models=prepare_supports(features)
        permuted_models=prepare_supports(features[permutation])
        for case_id,(energy,bound,pattern) in enumerate(controls(dimension),1):
            raw_control=np.array(list(pattern)*2+([0] if dimension%2 else []),dtype=float)
            random_signal=rng.normal(size=len(root))
            for kind,raw in (("attaining control",raw_control),("arbitrary signal",random_signal)):
                projected=features@(features.T@(root*raw))
                assert np.linalg.norm(projected)>1e-12
                signal=projected*np.sqrt(float(energy))/np.linalg.norm(projected)
                labels=root+signal
                lo,hi,gap=solve(original_models,labels)
                perm_lo,perm_hi,perm_gap=solve(permuted_models,labels[permutation])
                bound_value=float(bound)
                passed=(
                    hi<=bound_value+tolerance and perm_hi<=bound_value+tolerance
                    and hi-lo<=tolerance and perm_hi-perm_lo<=tolerance
                    and gap<=tolerance and perm_gap<=tolerance
                    and abs(hi-perm_hi)<=tolerance
                )
                if kind=="attaining control":
                    passed=passed and abs(hi-bound_value)<=tolerance and abs(perm_hi-bound_value)<=tolerance
                results.append({
                    "seed":seed,
                    "python_version":platform.python_version(),
                    "numpy_version":np.__version__,
                    "dimension":dimension,
                    "case_id":case_id,
                    "signal_type":kind,
                    "energy":str(energy),
                    "exact_fixed_frame_bound":str(bound),
                    "raw_signal_values":";".join(format(v,".17g") for v in raw),
                    "permutation_one_based":";".join(str(i+1) for i in permutation),
                    "supports_per_optimization":len(original_models),
                    "original_lower_bound":lo,
                    "original_upper_bound":hi,
                    "permuted_lower_bound":perm_lo,
                    "permuted_upper_bound":perm_hi,
                    "row_permutation_discrepancy":abs(hi-perm_hi),
                    "largest_original_support_gap":gap,
                    "largest_permuted_support_gap":perm_gap,
                    "upper_bound_minus_theorem":hi-bound_value,
                    "acceptance_tolerance":tolerance,
                    "passed":passed,
                })
    assert len(results)==60
    assert sum(2*r["supports_per_optimization"] for r in results)==35600
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _passed=sum(row["passed"] for row in results)
    _control_passed=sum(row["passed"] and row["signal_type"]=="attaining control" for row in results)
    _permutation_error=max(row["row_permutation_discrepancy"] for row in results)
    _gap=max(max(row["largest_original_support_gap"],row["largest_permuted_support_gap"]) for row in results)
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack([
        mo.md(f"""
        ## Final batch results

        **{_passed} of 60 cases** passed, including
        **{_control_passed} of 30 attaining controls**.
        The largest row-permutation discrepancy was
        **{_permutation_error:.2e}**. The largest support
        optimality gap was **{_gap:.2e}**.

        This is the planned final computational run. A passing
        export completes the reproducibility batch for these
        fixtures. The next stage is formulation, proof, novelty,
        and manuscript review.
        """),
        mo.ui.table(results[::10],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_55_final_reproducibility_checks.csv",
                    mimetype="text/csv",label="Download all 60 final checks"),
    ])
    return


if __name__=="__main__":
    app.run()
