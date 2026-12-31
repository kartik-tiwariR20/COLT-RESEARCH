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
    # Run 46 · Independent numerical validation after Run 45

    Run 45 recovered the prediction-norm fit using the fixture's
    known selected rank of six. Here we reconstruct the same fixture
    and compare two implementations on **fresh transformations**:

    1. Full-design QR, followed by truncated selected-design SVD.
    2. Full-design SVD, followed by a selected Gram eigensolve.

    We test 30 feature transformations, with condition numbers from
    1 to 10⁸, on both the rank-six support and a full-rank support:
    **60 configurations and 120 fits**.

    This run starts the final computational validation batch. It
    continues Run 45 without requiring its CSV as input. It checks
    the prediction-norm convention, using ranks independently known
    from this exact fixture. It does not estimate unknown ranks in
    arbitrary datasets or optimize over other training supports.

    Run all cells on molab CPU and download the CSV.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What makes the check independent?

    Both implementations describe the same full-data prediction space
    by an orthonormal basis. The QR implementation solves the selected
    problem using singular vectors. The second implementation obtains
    its full basis by SVD and solves with eigenvectors of the selected
    weighted Gram matrix. That Gram matrix is formed only after
    orthonormalizing the full design.

    For the deficient fixture, the reference is reconstructed from
    its centered prediction change plus the orthogonal projection of
    its signal onto the selected row span. This differs from the
    weighted fitting paths under test. Its ratio must equal 1377/1000.
    A direct baseline weighted fit checks that reconstruction.

    Each transformed prediction is compared with its reference and
    with the other implementation. We also verify the full-data
    projection, leverage scores, and full-data fitted predictions.
    The acceptance tolerance is 10⁻⁶ in absolute prediction norm,
    ratio error, or projection Frobenius norm. Errors are exported
    even when a configuration fails. This is a fixture stress test.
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
def _(features, labels, np, platform, projection, qr_svd_prediction, signal, support_cases, svd_eigen_prediction):
    seed=4607
    rng=np.random.default_rng(seed)
    tolerance=1e-6
    results=[]
    for exponent in (0,2,4,6,7,8):
        for trial in range(5):
            left=np.linalg.qr(rng.normal(size=(7,7)))[0]
            right=np.linalg.qr(rng.normal(size=(7,7)))[0]
            transform=left@np.diag(np.geomspace(1,10.0**exponent,7))@right
            design=features@transform
            condition=float(np.linalg.cond(design))
            for name,rank,weights,reference in support_cases:
                first,first_projection,singular_floor=qr_svd_prediction(design,labels,weights,rank)
                second,second_projection,eigen_floor=svd_eigen_prediction(design,labels,weights,rank)
                reference_ratio=float(np.linalg.norm(labels-reference)**2)
                first_ratio=float(np.linalg.norm(labels-first)**2)
                second_ratio=float(np.linalg.norm(labels-second)**2)
                first_error=float(np.linalg.norm(first-reference))
                second_error=float(np.linalg.norm(second-reference))
                agreement=float(np.linalg.norm(first-second))
                projection_error=max(
                    float(np.linalg.norm(first_projection-projection)),
                    float(np.linalg.norm(second_projection-projection)),
                )
                leverage_error=max(
                    float(np.max(np.abs(np.diag(first_projection)-np.diag(projection)))),
                    float(np.max(np.abs(np.diag(second_projection)-np.diag(projection)))),
                )
                full_data_error=max(
                    float(np.linalg.norm(first_projection@labels-signal)),
                    float(np.linalg.norm(second_projection@labels-signal)),
                )
                passed=max(
                    first_error,second_error,agreement,projection_error,leverage_error,full_data_error,
                    abs(first_ratio-reference_ratio),abs(second_ratio-reference_ratio),
                )<=tolerance
                results.append({
                    "seed":seed,
                    "numpy_version":np.__version__,
                    "python_version":platform.python_version(),
                    "condition_exponent":exponent,
                    "trial":trial+1,
                    "measured_feature_condition":condition,
                    "support_type":name,
                    "known_rank":rank,
                    "reference_ratio":reference_ratio,
                    "qr_svd_ratio":first_ratio,
                    "svd_eigen_ratio":second_ratio,
                    "qr_svd_prediction_error":first_error,
                    "svd_eigen_prediction_error":second_error,
                    "implementation_agreement_error":agreement,
                    "projection_error":projection_error,
                    "leverage_error":leverage_error,
                    "full_data_prediction_error":full_data_error,
                    "retained_singular_floor":singular_floor,
                    "retained_eigenvalue_floor":eigen_floor,
                    "absolute_acceptance_tolerance":tolerance,
                    "passed":passed,
                })
    assert len(results)==60
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _passed=sum(row["passed"] for row in results)
    _largest=max(max(row["qr_svd_prediction_error"],row["svd_eigen_prediction_error"]) for row in results)
    _agreement=max(row["implementation_agreement_error"] for row in results)
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack([
        mo.md(f"""
        ## Independent validation results

        **{_passed} of 60 configurations** passed the fixed tolerance.
        Two implementations produced **120 fits**. The largest
        prediction error was **{_largest:.2e}**, and the largest
        disagreement between implementations was **{_agreement:.2e}**.

        Every outcome is retained in the CSV. The known ranks are
        supplied by this fixture; these results do not validate a
        rank-estimation algorithm for general data.
        """),
        mo.ui.table(results[-12:],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="run_46_independent_rank_recovery.csv",
                    mimetype="text/csv",label="Download all 60 validation configurations"),
    ])
    return


if __name__ == "__main__":
    app.run()
