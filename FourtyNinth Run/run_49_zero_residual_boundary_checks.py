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

    import marimo as mo
    import numpy as np

    return csv, io, mo, np, platform


@app.cell
def _(mo):
    mo.md(r"""
    # Run 49 · Realizable, zero-residual, and near-zero cases

    Run 48 checked energy-transition boundaries. This run tests
    the exact-recovery cases used in our regression arguments.

    On the seven-feature frame, use six label cases:
    - Zero residual on every row of the first repeated group.
    - Zero residual on every row of the second repeated group.
    - Zero residual on the singleton.
    - A small positive or negative singleton residual.
    - Fully realizable labels, with no residual.

    Ten fresh feature transformations per case give **60 configurations
    and 120 fits**, using the two independent fitting implementations.
    The supports all have full column rank. Run on molab CPU.
    No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Recovery predictions are known before fitting

    When a row has zero full-data residual, deleting it preserves
    the normal equations. Its leverage is 7/9, below one, so the
    remaining design has full rank and recovers the same prediction.

    For a small nonzero residual r_j, the prediction after deleting
    row j and fitting equal weights is
    $p^\star-H_{\cdot j}r_j/(1-h_j)$.
    Its ratio is
    $1+h_jr_j^2/((1-h_j)^2\lVert r\rVert^2)$.
    We check both formulas directly.

    In the realizable case, retain a feature basis of seven rows.
    The ratio column is left empty because the optimal loss is zero.
    Recovery is assessed by the full-data prediction error.

    Tiny excess ratios in near-zero cases can be obscured by floating
    point. The displacement formula is checked as well as the ratio.
    The numerical tolerance is 10^-6; this run does not claim relative
    accuracy on excesses of order 10^-12.
    """)
    return



@app.cell
def _(np):
    _fixture_masses=np.array([7/72]*8+[2/9])
    _fixture_root=np.sqrt(_fixture_masses)
    _fixture_signs=np.array([1]*4+[-1]*4+[0])
    _fixture_frame=np.column_stack((_fixture_root,_fixture_root*_fixture_signs/np.sqrt(7/9)))
    features=np.linalg.qr(_fixture_frame,mode="complete")[0][:,2:]
    _fixture_projector=features@features.T
    signal=features@np.array([1,-2,3,-1,2,-3,1],dtype=float)

    def _fixture_perpendicular(vector):
        return np.array([-vector[1],vector[0]])/np.linalg.norm(vector)

    _fixture_singleton_direction=_fixture_frame[8]/np.linalg.norm(_fixture_frame[8])
    _fixture_singleton_normal=_fixture_perpendicular(_fixture_frame[8])
    _fixture_definitions=(
        ("first group zero",_fixture_perpendicular(_fixture_frame[0]),0),
        ("second group zero",_fixture_perpendicular(_fixture_frame[4]),4),
        ("singleton zero",_fixture_singleton_normal,8),
        ("singleton near zero positive",_fixture_singleton_normal+1e-6*_fixture_singleton_direction,8),
        ("singleton near zero negative",_fixture_singleton_normal-1e-6*_fixture_singleton_direction,8),
        ("realizable",None,None),
    )
    cases=[]
    for _fixture_name,_fixture_direction,_fixture_omitted in _fixture_definitions:
        _fixture_weights=np.ones(9)
        if _fixture_direction is None:
            _fixture_residual=np.zeros(9)
            _fixture_selected=np.array([0,1,2,4,5,6,8])
            _fixture_weights[:]=0
            _fixture_weights[_fixture_selected]=1
            _fixture_reference=signal.copy()
            _fixture_expected_ratio=None
            _fixture_exact_zero=True
        else:
            _fixture_direction=_fixture_direction/np.linalg.norm(_fixture_direction)
            _fixture_residual=_fixture_frame@_fixture_direction
            _fixture_weights[_fixture_omitted]=0
            _fixture_h=_fixture_projector[_fixture_omitted,_fixture_omitted]
            _fixture_reference=signal-_fixture_projector[:,_fixture_omitted]*_fixture_residual[_fixture_omitted]/(1-_fixture_h)
            _fixture_expected_ratio=1+_fixture_h*_fixture_residual[_fixture_omitted]**2/((1-_fixture_h)**2*(_fixture_residual@_fixture_residual))
            _fixture_exact_zero="near zero" not in _fixture_name
            if _fixture_exact_zero:
                assert abs(_fixture_residual[_fixture_omitted])<1e-12
                np.testing.assert_allclose(_fixture_reference,signal,atol=1e-12)
        _fixture_weights/=_fixture_weights.sum()
        assert np.linalg.matrix_rank(features[_fixture_weights>0])==7
        cases.append((_fixture_name,_fixture_residual,_fixture_weights,signal+_fixture_residual,_fixture_reference,_fixture_expected_ratio,_fixture_exact_zero))
    return cases,features,signal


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
def _(cases, features, np, platform, qr_svd_prediction, signal, svd_eigen_prediction):
    rng=np.random.default_rng(4907)
    transforms=[]
    for exponent in (0,2,4,6,8):
        for trial in range(2):
            left=np.linalg.qr(rng.normal(size=(7,7)))[0]
            right=np.linalg.qr(rng.normal(size=(7,7)))[0]
            transforms.append((exponent,trial+1,left@np.diag(np.geomspace(1,10.0**exponent,7))@right))
    results=[]
    tolerance=1e-6
    for name,residual,weights,labels,reference,expected_ratio,exact_zero in cases:
        irreducible=float(residual@residual)
        for exponent,trial,transform in transforms:
            design=features@transform
            first,_,_=qr_svd_prediction(design,labels,weights,7)
            second,_,_=svd_eigen_prediction(design,labels,weights,7)
            first_error=float(np.linalg.norm(first-reference))
            second_error=float(np.linalg.norm(second-reference))
            displacement_error=max(
                float(np.linalg.norm((first-signal)-(reference-signal))),
                float(np.linalg.norm((second-signal)-(reference-signal))),
            )
            first_ratio=float(np.linalg.norm(labels-first)**2/irreducible) if irreducible else None
            second_ratio=float(np.linalg.norm(labels-second)**2/irreducible) if irreducible else None
            ratio_error=max(abs(first_ratio-expected_ratio),abs(second_ratio-expected_ratio)) if irreducible else 0.0
            passed=max(first_error,second_error,displacement_error,ratio_error)<=tolerance
            results.append({
                "seed":4907,
                "python_version":platform.python_version(),
                "numpy_version":np.__version__,
                "case":name,
                "condition_exponent":exponent,
                "trial":trial,
                "measured_condition":float(np.linalg.cond(design)),
                "selected_rank":7,
                "selected_rows":int(np.count_nonzero(weights)),
                "zero_optimal_loss":irreducible==0,
                "exact_recovery_case":exact_zero,
                "expected_ratio":expected_ratio,
                "qr_svd_ratio":first_ratio,
                "svd_eigen_ratio":second_ratio,
                "qr_svd_prediction_error":first_error,
                "svd_eigen_prediction_error":second_error,
                "prediction_displacement_error":displacement_error,
                "expected_prediction_displacement":float(np.linalg.norm(reference-signal)),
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
        ## Boundary-case results

        **{_passed} of 60 configurations** passed. The largest
        prediction error was **{_worst:.2e}**.

        Zero-residual and realizable cases check exact recovery.
        Near-zero cases check the analytic deletion displacement.
        Every outcome, including any failure, is retained in the CSV.
        """),
        mo.ui.table(results[::10],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_49_zero_residual_boundary_checks.csv",
                    mimetype="text/csv",label="Download all 60 boundary checks"),
    ])
    return


if __name__=="__main__":
    app.run()
