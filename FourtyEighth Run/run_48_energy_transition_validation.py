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

    import marimo as mo
    import numpy as np

    return Fraction, csv, io, mo, np, platform


@app.cell
def _(mo):
    mo.md(r"""
    # Run 48 · Audit both sides of the energy transitions

    Run 47 validated attaining supports across the equal-spacing
    energy curve. This run checks points immediately below, at,
    and above its three transition energies: 5/12, 3/2, and 21/2.
    It also includes zero signal energy.

    There are ten exact energy values and six fresh coordinate
    transformations per value: **60 configurations and 120 fits**.
    Two implementations recover the attaining predictions using
    independently known ranks.

    The winning support and the gap to the next branch are chosen
    with fractions. Numerical agreement checks the resulting fit;
    it does not resolve tiny branch gaps by floating-point ranking.
    This is the fixed q=1/3 curve, not the optimized curve that
    changes signal direction at each energy.

    Run on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Exact transitions, independent numerical fits

    The four candidate ratios are
    1+e/2, 9/8+e/5, 27/20+e/20, and 15/8.
    Their lower envelope changes support at 5/12, 3/2, and 21/2.

    At each transition t, use energies t(1-10^-8), t,
    and t(1+10^-8). All are represented as fractions.
    At a tie, select the support with more retained rows.
    Store the exact runner-up gap so a tie can be distinguished
    from a very small positive difference.

    The prediction reference is constructed by projection, as in
    Run 47. QR/SVD and SVD/eigen computations are compared with
    that reference on every transformed design. The numerical
    acceptance tolerance remains 10^-6. Both implementations
    use the fixture's selected rank, rather than estimating it
    from numerical singular-value cutoffs.
    """)
    return


@app.cell
def _(np):
    def qr_svd_prediction(design,labels,weights,known_rank):
        basis,_=np.linalg.qr(design,mode="reduced")
        roots=np.sqrt(weights)
        left,singular,right=np.linalg.svd(basis*roots[:,None],full_matrices=False)
        assert singular[known_rank-1]>0
        z=right[:known_rank].T@(
            (left[:,:known_rank].T@(labels*roots))/singular[:known_rank]
        )
        return basis@z,basis@basis.T,float(singular[known_rank-1])

    def svd_eigen_prediction(design,labels,weights,known_rank):
        basis,full_singular,_=np.linalg.svd(design,full_matrices=False)
        assert full_singular[-1]>0
        selected_gram=basis.T@(basis*weights[:,None])
        eigenvalues,eigenvectors=np.linalg.eigh(selected_gram)
        retained_values=eigenvalues[-known_rank:]
        retained_vectors=eigenvectors[:,-known_rank:]
        assert retained_values[0]>0
        rhs=basis.T@(weights*labels)
        z=retained_vectors@((retained_vectors.T@rhs)/retained_values)
        return basis@z,basis@basis.T,float(retained_values[0])

    return qr_svd_prediction, svd_eigen_prediction

@app.cell
def _(Fraction, np, platform, qr_svd_prediction, svd_eigen_prediction):
    mass=np.array([7/72]*8+[2/9])
    residual=np.sqrt(mass)
    signs=np.array([1]*4+[-1]*4+[0])
    frame=np.column_stack((residual,residual*signs/np.sqrt(7/9)))
    features=np.linalg.qr(frame,mode="complete")[0][:,2:]
    projector=features@features.T
    raw_signal=residual*np.array([-3,-1,1,3]*2+[0])
    unit_signal=raw_signal/np.linalg.norm(raw_signal)
    normal=np.array([-frame[4,1],frame[4,0]])
    if frame[0]@normal<0:
        normal=-normal

    problems=[]
    perturbation=Fraction(1,100_000_000)
    energy_cases=[(Fraction(0),"zero energy","")]
    for boundary in map(Fraction,("5/12","3/2","21/2")):
        for side,multiplier in (
            ("below",1-perturbation),("at",Fraction(1)),("above",1+perturbation)
        ):
            energy_cases.append((boundary*multiplier,side,str(boundary)))
    assert len(energy_cases)==10
    energies=tuple(case[0] for case in energy_cases)
    for energy in energies:
        exact_costs={
            4:1+energy/2,
            3:Fraction(9,8)+energy/5,
            2:Fraction(27,20)+energy/20,
            1:Fraction(15,8),
        }
        omissions=min(exact_costs,key=lambda j:(exact_costs[j],j))
        selected=np.array(list(range(4))+list(range(4,8-omissions))+[8])
        rank=8-omissions
        partners=np.zeros(9)
        partners[list(range(4,8-omissions))]=1
        partner_count=4-omissions
        centered_change=residual[4]/(1-2*partner_count/9)*(projector@partners)
        centered_residual=residual-centered_change
        weights=np.zeros(9)
        weights[list(range(4,8-omissions))]=1
        outside=np.array([0,1,2,3,8])
        weights[outside]=(frame[outside]@normal)/centered_residual[outside]
        weights/=weights.sum()
        assert np.all(weights[selected]>0)
        _,singular,right=np.linalg.svd(features[selected],full_matrices=True)
        assert np.count_nonzero(singular>1e-10)==rank
        row_projector=right[:rank].T@right[:rank]
        signal=unit_signal*np.sqrt(float(energy))
        labels=residual+signal
        reference=centered_change+features@row_projector@(features.T@signal)
        target=float(exact_costs[omissions])
        np.testing.assert_allclose(np.linalg.norm(labels-reference)**2,target,atol=1e-12,rtol=0)
        sorted_costs=sorted(exact_costs.values())
        gap=sorted_costs[1]-sorted_costs[0]
        if energy in (Fraction(5,12),Fraction(3,2),Fraction(21,2)):
            assert gap==0
        else:
            assert gap>0
        problems.append((energy,rank,weights,labels,reference,target,exact_costs[omissions],gap))
    assert {problem[1] for problem in problems}=={4,5,6,7}

    rng=np.random.default_rng(4807)
    transforms=[]
    for exponent in (0,4,8):
        for trial in range(2):
            left=np.linalg.qr(rng.normal(size=(7,7)))[0]
            right=np.linalg.qr(rng.normal(size=(7,7)))[0]
            transform=left@np.diag(np.geomspace(1,10.0**exponent,7))@right
            transforms.append((exponent,trial+1,transform))

    tolerance=1e-6
    results=[]
    for energy,rank,weights,labels,reference,target,exact_target,exact_gap in problems:
        for exponent,trial,transform in transforms:
            design=features@transform
            first,first_projection,singular_floor=qr_svd_prediction(design,labels,weights,rank)
            second,second_projection,eigen_floor=svd_eigen_prediction(design,labels,weights,rank)
            first_ratio=float(np.linalg.norm(labels-first)**2)
            second_ratio=float(np.linalg.norm(labels-second)**2)
            first_error=float(np.linalg.norm(first-reference))
            second_error=float(np.linalg.norm(second-reference))
            disagreement=float(np.linalg.norm(first-second))
            projection_error=max(
                float(np.linalg.norm(first_projection-projector)),
                float(np.linalg.norm(second_projection-projector)),
            )
            passed=max(
                first_error,second_error,disagreement,projection_error,
                abs(first_ratio-target),abs(second_ratio-target),
            )<=tolerance
            results.append({
                "seed":4807,
                "relative_energy_perturbation":str(perturbation),
                "transition_side":next(case[1] for case in energy_cases if case[0]==energy),
                "transition_energy":next(case[2] for case in energy_cases if case[0]==energy),
                "exact_runner_up_gap":str(exact_gap),
                "numpy_version":np.__version__,
                "python_version":platform.python_version(),
                "energy":str(energy),
                "selected_rank":rank,
                "selected_rows":int(np.count_nonzero(weights)),
                "condition_exponent":exponent,
                "trial":trial,
                "measured_condition":float(np.linalg.cond(design)),
                "exact_reference_ratio":str(exact_target),
                "qr_svd_ratio":first_ratio,
                "svd_eigen_ratio":second_ratio,
                "qr_svd_prediction_error":first_error,
                "svd_eigen_prediction_error":second_error,
                "implementation_agreement_error":disagreement,
                "projection_error":projection_error,
                "retained_singular_floor":singular_floor,
                "retained_eigenvalue_floor":eigen_floor,
                "absolute_acceptance_tolerance":tolerance,
                "passed":passed,
            })
    assert len(results)==60
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _passed=sum(row["passed"] for row in results)
    _worst=max(max(row["qr_svd_prediction_error"],row["svd_eigen_prediction_error"]) for row in results)
    mo.vstack([
        mo.md(f"""
        ## Transition validation results

        **{_passed} of 60 configurations** passed the fixed tolerance.
        The two implementations produced **120 fits** across ten
        energies and four selected ranks. The largest prediction
        error was **{_worst:.2e}**.

        All outcomes are exported. These checks concern attaining
        supports on the fixed equal-spacing curve, using independently
        known fixture ranks and prediction-norm tie-breaking.
        """),
        mo.ui.table(results[::6],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_48_energy_transition_validation.csv",
                    mimetype="text/csv",label="Download all 60 validation configurations"),
    ])
    return


if __name__=="__main__":
    app.run()
