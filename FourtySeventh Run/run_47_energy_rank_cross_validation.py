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
    # Run 47 · Independent fits across signal energies and ranks

    Run 46 cross-checked one deficient and one full-rank support.
    Here we verify attaining supports on the seven-feature
    equal-spacing energy curve at six energies.

    The winning supports have ranks 4, 5, 6, and 7. Ten fresh
    feature transformations are tested per energy, reaching
    condition number 10⁸. This gives **60 configurations and 120 fits**
    using the QR/SVD and SVD/eigen implementations.

    The reference ratio comes from the exact four-cost formula.
    A separate projection construction supplies the reference
    prediction. The signal family is fixed at q=1/3; this run
    checks the curve for that direction, rather than choosing
    a new optimal direction at each energy.

    Run on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reference and attaining weights

    For energy e the equal-spacing ratio is
    min(1+e/2, 9/8+e/5, 27/20+e/20, 15/8).
    Omit j rows from the second repeated group, choosing j
    from 4, 3, 2, or 1 to attain the corresponding cost.
    The selected rank is 8-j, known from the frame geometry.

    If retained partners remain in that group, their centered
    residuals are forced to zero. Their projected indicator
    constructs the minimum-norm centered prediction change.
    A vector perpendicular to the omitted group's residual
    direction then gives positive weights on the other groups.
    The retained partners receive positive weights of their own.

    Adding the signal shifts the selected fit by its projection
    onto the selected feature span. This gives the reference
    prediction independently of the two weighted fitting paths.
    Every reference ratio must match the exact formula before
    any feature transformation is tested.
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
    energies=tuple(map(Fraction,("1/10","1/2","1","2","5","21/2")))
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
        problems.append((energy,rank,weights,labels,reference,target,exact_costs[omissions]))
    assert {problem[1] for problem in problems}=={4,5,6,7}

    rng=np.random.default_rng(4707)
    transforms=[]
    for exponent in (0,2,4,6,8):
        for trial in range(2):
            left=np.linalg.qr(rng.normal(size=(7,7)))[0]
            right=np.linalg.qr(rng.normal(size=(7,7)))[0]
            transform=left@np.diag(np.geomspace(1,10.0**exponent,7))@right
            transforms.append((exponent,trial+1,transform))

    tolerance=1e-6
    results=[]
    for energy,rank,weights,labels,reference,target,exact_target in problems:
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
                "seed":4707,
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
        ## Independent validation results

        **{_passed} of 60 configurations** passed the fixed tolerance.
        The two implementations produced **120 fits** across six
        energies and four selected ranks. The largest prediction
        error was **{_worst:.2e}**.

        All outcomes are exported. These checks concern attaining
        supports on the fixed equal-spacing curve, using independently
        known fixture ranks and prediction-norm tie-breaking.
        """),
        mo.ui.table(results[::10],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_47_energy_rank_cross_validation.csv",
                    mimetype="text/csv",label="Download all 60 validation configurations"),
    ])
    return


if __name__=="__main__":
    app.run()
