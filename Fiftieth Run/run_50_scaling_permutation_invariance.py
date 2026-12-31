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
    # Run 50 · Scaling and row-order invariance

    Run 49 checked recovery at zero and near-zero residuals. This
    run checks that the implementation respects changes of units
    and row order on the independently verified rank-six fixture.

    Combine ten feature/label scaling settings with six row
    permutations: **60 configurations and 120 fits**. Include label
    sign reversal, factors from 10^-6 to 10^6, combined scaling,
    and zero labels. Both numerical implementations use the
    independently known selected rank of six.

    For nonzero label scaling, the reference loss ratio remains
    1377/1000. For zero labels, recovery is assessed by prediction
    and loss, with the ratio left empty. Run on molab CPU.
    No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Quantities that must be preserved

    Uniformly scaling feature columns by a nonzero scalar leaves
    the feature prediction space and leverage scores unchanged.
    Scaling all labels by b scales the fitted predictions by b
    and the squared losses by b², leaving a nonzero-denominator
    loss ratio unchanged. Reordering feature rows, labels, and
    training weights together must simply reorder the predictions.

    The checks compare the transformed fits with the independently
    reconstructed reference from Run 46. Prediction error is divided
    by max(1,abs(b)), and ratio error is checked absolutely, using
    tolerance 10^-8. Raw errors and scale factors are exported too.

    These tests validate the fixed support and weight vector, and
    prediction-norm tie-breaking. They do not search over new supports.
    """)
    return


@app.cell
def _(np):
    row_mass=np.array([7/72]*8+[2/9])
    residual=np.sqrt(row_mass)
    group_sign=np.array([1]*4+[-1]*4+[0])
    frame=np.column_stack((residual,residual*group_sign/np.sqrt(7/9)))
    features=np.linalg.qr(frame,mode="complete")[0][:,2:]
    projection=features@features.T
    raw_signal=residual*np.array([-1,-0.5,0.5,1]*2+[0])
    signal=raw_signal*np.sqrt((27/25)/(raw_signal@raw_signal))
    labels=residual+signal
    np.testing.assert_allclose(residual@residual,1,atol=1e-12)
    np.testing.assert_allclose(features.T@residual,0,atol=1e-12)
    np.testing.assert_allclose(np.diag(projection),7/9,atol=1e-12)

    deficient_rows=np.array([0,1,2,3,4,5,8])
    partner_indicator=np.zeros(9)
    partner_indicator[[4,5]]=1
    centered_change=residual[4]/(1-4/9)*(projection@partner_indicator)
    centered_residual=residual-centered_change
    normal=np.array([-frame[6,1],frame[6,0]])
    if frame[0]@normal<0:
        normal=-normal
    deficient_weights=np.zeros(9)
    deficient_weights[[4,5]]=1
    outside_group=np.array([0,1,2,3,8])
    deficient_weights[outside_group]=(frame[outside_group]@normal)/centered_residual[outside_group]
    deficient_weights/=deficient_weights.sum()
    assert np.all(deficient_weights[deficient_rows]>0)

    # The certified rank comes from the repeated residual directions.
    # SVD here constructs the row-span projector for the reference.
    _,reference_singular,reference_right=np.linalg.svd(features[deficient_rows],full_matrices=False)
    assert reference_singular[5]>0.1 and reference_singular[6]<1e-12
    span=reference_right[:6].T@reference_right[:6]
    coefficients_signal=features.T@signal
    deficient_reference=centered_change+features@span@coefficients_signal
    np.testing.assert_allclose(np.linalg.norm(labels-deficient_reference)**2,1377/1000,atol=1e-12)

    roots=np.sqrt(deficient_weights)
    baseline=features@np.linalg.lstsq(features*roots[:,None],labels*roots,rcond=1e-10)[0]
    np.testing.assert_allclose(baseline,deficient_reference,atol=1e-12)

    full_rows=np.array([0,1,2,3,4,5,6,8])
    assert np.linalg.matrix_rank(features[full_rows])==7
    full_weights=np.zeros(9)
    full_weights[full_rows]=1/len(full_rows)
    full_reference=features@np.linalg.lstsq(features[full_rows],labels[full_rows],rcond=None)[0]
    support_cases=(
        ("deficient",6,deficient_weights,deficient_reference),
        ("full rank",7,full_weights,full_reference),
    )
    return features, labels, projection, signal, support_cases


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
def _(features, labels, np, platform, projection, qr_svd_prediction, support_cases, svd_eigen_prediction):
    _,known_rank,training_weights,reference=support_cases[0]
    assert known_rank==6
    reference_ratio=float(np.linalg.norm(labels-reference)**2)
    np.testing.assert_allclose(reference_ratio,1377/1000,atol=1e-12)
    settings=(
        (1.0,1.0),(1e-6,1.0),(1e6,1.0),(1.0,1e-6),(1.0,1e6),
        (1.0,-1.0),(1e-6,1e6),(1e6,1e-6),(1e-3,-1e3),(1.0,0.0),
    )
    rng=np.random.default_rng(5007)
    permutations=[np.arange(9)]+[rng.permutation(9) for _ in range(5)]
    tolerance=1e-8
    results=[]
    for setting_id,(feature_scale,label_scale) in enumerate(settings,1):
        for permutation_id,permutation in enumerate(permutations,1):
            design=feature_scale*features[permutation]
            response=label_scale*labels[permutation]
            weights=training_weights[permutation]
            expected=label_scale*reference[permutation]
            expected_projection=projection[np.ix_(permutation,permutation)]
            first,first_projection,_=qr_svd_prediction(design,response,weights,known_rank)
            second,second_projection,_=svd_eigen_prediction(design,response,weights,known_rank)
            raw_first_error=float(np.linalg.norm(first-expected))
            raw_second_error=float(np.linalg.norm(second-expected))
            prediction_error=max(raw_first_error,raw_second_error)/max(1,abs(label_scale))
            projection_error=max(
                float(np.linalg.norm(first_projection-expected_projection)),
                float(np.linalg.norm(second_projection-expected_projection)),
            )
            leverage_error=max(
                float(np.max(np.abs(np.diag(first_projection)-7/9))),
                float(np.max(np.abs(np.diag(second_projection)-7/9))),
            )
            if label_scale:
                # The original residual energy is one.
                optimal_squared_loss=label_scale**2
                first_ratio=float(np.linalg.norm(response-first)**2/optimal_squared_loss)
                second_ratio=float(np.linalg.norm(response-second)**2/optimal_squared_loss)
                ratio_error=max(abs(first_ratio-reference_ratio),abs(second_ratio-reference_ratio))
                zero_label_loss=None
            else:
                first_ratio=second_ratio=None
                ratio_error=0.0
                zero_label_loss=max(float(np.linalg.norm(first)**2),float(np.linalg.norm(second)**2))
            passed=max(prediction_error,projection_error,leverage_error,ratio_error)<=tolerance
            if not label_scale:
                passed=passed and zero_label_loss<=tolerance
            results.append({
                "seed":5007,
                "numpy_version":np.__version__,
                "python_version":platform.python_version(),
                "setting":setting_id,
                "feature_scale":feature_scale,
                "label_scale":label_scale,
                "permutation":permutation_id,
                "row_order_one_based":";".join(str(i+1) for i in permutation),
                "known_selected_rank":known_rank,
                "qr_svd_ratio":first_ratio,
                "svd_eigen_ratio":second_ratio,
                "raw_qr_svd_prediction_error":raw_first_error,
                "raw_svd_eigen_prediction_error":raw_second_error,
                "scale_normalized_prediction_error":prediction_error,
                "projection_error":projection_error,
                "max_leverage_error":leverage_error,
                "absolute_ratio_error":ratio_error,
                "zero_label_squared_loss":zero_label_loss,
                "acceptance_tolerance":tolerance,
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
    _prediction=max(row["scale_normalized_prediction_error"] for row in results)
    _ratio=max(row["absolute_ratio_error"] for row in results)
    mo.vstack([
        mo.md(f"""
        ## Invariance validation results

        **{_passed} of 60 configurations** passed, covering
        **120 fits**. The largest normalized prediction error was
        **{_prediction:.2e}**, and the largest ratio error was
        **{_ratio:.2e}**.

        The six zero-label configurations assess exact-fit recovery
        without dividing by zero. Every outcome is exported.
        """),
        mo.ui.table(results[::6],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_50_scaling_permutation_invariance.csv",
                    mimetype="text/csv",label="Download all 60 invariance checks"),
    ])
    return


if __name__=="__main__":
    app.run()
