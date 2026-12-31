# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15", "numpy>=1.26"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import csv
    import io

    return csv, io, mo, np


@app.cell
def _(mo):
    mo.md(r"""
    # Test 45 · Recover the fit using independently known rank

    Test 44 found that strict numerical cutoffs can treat an exact
    null direction as a nonzero singular direction. That produces
    very large prediction errors on some ill-conditioned bases.

    This run repeats the same 60 configurations and compares
    cutoff-based fits with QR fitting truncated to the independently
    known selected rank of six. The fixture's rank comes from its
    exact frame geometry, not from the noisy singular values.

    We test whether the rank-informed fit recovers the original
    prediction and ratio. This supplies a reliable fixture check;
    arbitrary datasets still need a justified numerical rank decision.
    Run on CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## A controlled repair of rank detection

    First factor the full design as X=QR, where Q has orthonormal
    columns. Fit the selected weighted rows of Q using their SVD.
    Keep exactly the six singular directions that the fixture's
    geometry says are nonzero. The seventh direction is discarded.

    The same rank-six truncation is used at every conditioning and
    cutoff setting. It prevents division by numerical remnants of
    the exact zero singular value. The sixth singular value and
    the sixth-to-seventh separation are recorded for inspection.

    We also repeat the cutoff-based QR and Gram fits. Their failures
    remain in the output to show which cases the rank-informed
    implementation repairs. The theorem is unchanged; these checks
    concern its numerical verification on this known-rank fixture.
    """)
    return


@app.cell
def _(np):
    mass=np.array([7/72]*8+[2/9])
    residual=np.sqrt(mass)
    signs=np.array([1]*4+[-1]*4+[0])
    frame=np.column_stack((residual,residual*signs/np.sqrt(7/9)))
    features=np.linalg.qr(frame,mode="complete")[0][:,2:]
    q=0.5
    direction=residual*np.array([-1,-q,q,1]*2+[0])
    signal=direction*np.sqrt((27/25)/(direction@direction))
    labels=residual+signal
    projector=features@features.T

    # Omit the final pair in group B and interpolate its retained partners.
    selected=np.array([0,1,2,3,4,5,8])
    partners=np.zeros(9)
    partners[[4,5]]=1
    centered_change=residual[4]/(1-4/9)*(projector@partners)
    centered_residual=residual-centered_change
    perpendicular=np.array([-frame[6,1],frame[6,0]])
    if (frame[0]@perpendicular)<0:
        perpendicular=-perpendicular
    weights=np.zeros(9)
    weights[[4,5]]=1
    outside=np.array([0,1,2,3,8])
    weights[outside]=(frame[outside]@perpendicular)/centered_residual[outside]
    weights/=weights.sum()
    assert np.all(weights[selected]>0)
    assert np.linalg.matrix_rank(features[selected])==6

    full_selected=np.array([0,1,2,3,4,5,6,8])
    assert np.linalg.matrix_rank(features[full_selected])==7

    def fit(design,training_weights):
        roots=np.sqrt(training_weights)
        coefficients=np.linalg.lstsq(design*roots[:,None],labels*roots,rcond=None)[0]
        return design@coefficients

    reference=fit(features,weights)
    reference_ratio=float(np.linalg.norm(labels-reference)**2)
    np.testing.assert_allclose(reference_ratio,1377/1000,atol=1e-10,rtol=0)
    full_weights=np.zeros(9)
    full_weights[full_selected]=1/len(full_selected)
    reference_full=fit(features,full_weights)
    assert np.linalg.norm(features.T@residual)<1e-10
    np.testing.assert_allclose(np.diag(projector),7/9,atol=1e-10)
    return features, fit, full_weights, labels, projector, reference, reference_full, reference_ratio, signal, weights



@app.cell
def _(features, labels, np, reference, reference_ratio, weights):
    def fit_coordinates(coordinates,cutoff):
        roots=np.sqrt(weights)
        coefficients,_,rank,singular=np.linalg.lstsq(
            coordinates*roots[:,None],labels*roots,rcond=cutoff
        )
        return coordinates@coefficients,int(rank),singular

    def rank_informed_fit(coordinates):
        roots=np.sqrt(weights)
        weighted=coordinates*roots[:,None]
        left,singular,right=np.linalg.svd(weighted,full_matrices=False)
        known_rank=6
        assert singular[known_rank-1]>0
        coefficients=right[:known_rank].T@(
            (left[:,:known_rank].T@(labels*roots))/singular[:known_rank]
        )
        return coordinates@coefficients,singular

    rng=np.random.default_rng(4407)
    results=[]
    for exponent in range(6):
        left=np.linalg.qr(rng.normal(size=(7,7)))[0]
        right=np.linalg.qr(rng.normal(size=(7,7)))[0]
        transform=left@np.diag(np.geomspace(1,10**exponent,7))@right
        design=features@transform
        qr_basis,_=np.linalg.qr(design,mode="reduced")
        gram=design.T@design
        try:
            cholesky=np.linalg.cholesky(gram)
            gram_basis=np.linalg.solve(cholesky,design.T).T
            gram_status="computed"
        except np.linalg.LinAlgError:
            gram_basis=None
            gram_status="Cholesky failed"

        for cutoff_exponent in range(6,16):
            cutoff=10.0**(-cutoff_exponent)
            qr_prediction,qr_rank,qr_singular=fit_coordinates(qr_basis,cutoff)
            repaired_prediction,repaired_singular=rank_informed_fit(qr_basis)
            repaired_error=float(np.linalg.norm(repaired_prediction-reference))
            repaired_ratio=float(np.linalg.norm(labels-repaired_prediction)**2)
            assert repaired_error<1e-7
            assert abs(repaired_ratio-reference_ratio)<1e-7
            qr_error=float(np.linalg.norm(qr_prediction-reference))
            qr_ratio=float(np.linalg.norm(labels-qr_prediction)**2)
            # Preserve failures as measured outcomes at strict cutoffs.
            assert np.isfinite(qr_ratio) and np.isfinite(qr_error)
            if exponent==0:
                assert qr_rank==6 and qr_error<1e-7

            record={
                "feature_condition_number":float(np.linalg.cond(design)),
                "relative_singular_cutoff":cutoff,
                "known_selected_rank":6,
                "rank_informed_prediction_error":repaired_error,
                "rank_informed_loss_ratio":repaired_ratio,
                "sixth_singular_value":float(repaired_singular[5]),
                "seventh_singular_value":float(repaired_singular[6]),
                "qr_detected_rank":qr_rank,
                "qr_prediction_error":qr_error,
                "qr_loss_ratio":qr_ratio,
                "qr_smallest_relative_singular_value":float(qr_singular[-1]/qr_singular[0]),
                "gram_status":gram_status,
                "gram_detected_rank":None,
                "gram_prediction_error":None,
                "gram_loss_ratio":None,
                "gram_smallest_relative_singular_value":None,
            }
            if gram_basis is not None:
                try:
                    prediction,rank,singular=fit_coordinates(gram_basis,cutoff)
                    record.update(
                        gram_detected_rank=rank,
                        gram_prediction_error=float(np.linalg.norm(prediction-reference)),
                        gram_loss_ratio=float(np.linalg.norm(labels-prediction)**2),
                        gram_smallest_relative_singular_value=float(singular[-1]/singular[0]),
                    )
                except np.linalg.LinAlgError:
                    record["gram_status"]="least squares failed"
            results.append(record)

    assert len(results)==60
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _bad=[r for r in results if r["gram_detected_rank"]!=6
          or r["gram_prediction_error"] is None or r["gram_prediction_error"]>=1e-7]
    _qr_error=max(r["qr_prediction_error"] for r in results)
    _repaired_error=max(r["rank_informed_prediction_error"] for r in results)
    _qr_bad=[r for r in results if r["qr_detected_rank"]!=6 or r["qr_prediction_error"]>=1e-7]
    mo.vstack([
        mo.md(f"""
        ## Rank-informed recovery checks passed

        Checked **60 configurations**. The rank-informed QR fit
        recovered the reference ratio 1.377 throughout, with maximum
        prediction error **{_repaired_error:.2e}**.

        The cutoff-based QR implementation had a rank or accuracy
        issue in **{len(_qr_bad)} cases**. Its largest prediction
        error was **{_qr_error:.2e}**.

        The Gram implementation had a rank or accuracy issue in
        **{len(_bad)} configurations** under the displayed criteria.
        All results, including failed checks, are retained in the CSV.
        The repair uses the certified rank of this exact fixture.
        It does not infer the rank of arbitrary noisy datasets.
        """),
        mo.ui.table(results[-12:],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="test_45_rank_informed_recovery.csv",
                    mimetype="text/csv",label="Download all 60 stability checks"),
    ])
    return


if __name__=="__main__":
    app.run()
