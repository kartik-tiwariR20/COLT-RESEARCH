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
    # Test 43 · A coordinate-independent tie-breaking rule

    Test 42 showed that Euclidean minimum-coefficient-norm fits on
    deficient subsets can change under invertible feature coordinates.
    This notebook checks a coordinate-independent alternative:
    among the selected least-squares minimizers, choose the one
    with minimum full-data prediction norm.

    The rule minimizes wᵀGw, where G=XᵀX uses all feature rows,
    while the selected training loss still uses only the retained
    rows and their training weights. This is a different tie-breaking
    convention when X is not orthonormal. It agrees with the
    Euclidean convention on the orthonormal frames studied earlier.

    We compare both rules across the same 60 feature-basis changes
    as Test 42. Run on CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Why the alternative is invariant

    For full-column-rank X, G=XᵀX is positive definite. With a
    Cholesky factor G=LLᵀ, set z=Lᵀw. The prediction-norm
    problem becomes ordinary minimum-norm least squares on
    the whitened design XL⁻ᵀ. The full-data Gram matrix of that
    whitened design is the identity.

    An invertible feature transformation leaves both the set of
    possible full-data predictions and every selected squared loss
    unchanged. Minimizing the squared norm of the prediction
    therefore picks the same prediction in any such coordinates.
    Strict convexity on the prediction subspace gives uniqueness.

    The calculation below obtains this fit from the transformed
    Gram matrix and compares it with the original orthonormal
    reference. A relative singular-value cutoff of 10^-10 preserves\n    the intended deficient rank after numerical whitening. It also\n    repeats the Euclidean fit to show the
    difference between the two conventions on deficient subsets.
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

    def prediction_norm_fit(design,training_weights):
        gram=design.T@design
        cholesky=np.linalg.cholesky(gram)
        # Right multiplication by L^-T via a solve avoids explicit inversion.
        whitened=np.linalg.solve(cholesky,design.T).T
        roots=np.sqrt(training_weights)
        # Cholesky roundoff can turn an exact null singular value into a tiny
        # nonzero one. Retain the intended deficient rank after whitening.
        z=np.linalg.lstsq(whitened*roots[:,None],labels*roots,rcond=1e-10)[0]
        coefficients=np.linalg.solve(cholesky.T,z)
        prediction=design@coefficients
        np.testing.assert_allclose(whitened.T@whitened,np.eye(7),atol=1e-8,rtol=0)
        return prediction

    reference=fit(features,weights)
    reference_ratio=float(np.linalg.norm(labels-reference)**2)
    np.testing.assert_allclose(reference_ratio,1377/1000,atol=1e-10,rtol=0)
    full_weights=np.zeros(9)
    full_weights[full_selected]=1/len(full_selected)
    reference_full=fit(features,full_weights)
    assert np.linalg.norm(features.T@residual)<1e-10
    np.testing.assert_allclose(np.diag(projector),7/9,atol=1e-10)
    return prediction_norm_fit, features, fit, full_weights, labels, projector, reference, reference_full, reference_ratio, signal, weights


@app.cell
def _(features, fit, full_weights, labels, np, prediction_norm_fit, projector, reference, reference_full, reference_ratio, signal, weights):
    rng=np.random.default_rng(4207)
    transforms=[("identity",np.eye(7))]
    for index in range(9):
        rotation=np.linalg.qr(rng.normal(size=(7,7)))[0]
        transforms.append((f"orthogonal {index+1}",rotation))
    for index in range(50):
        left=np.linalg.qr(rng.normal(size=(7,7)))[0]
        right=np.linalg.qr(rng.normal(size=(7,7)))[0]
        scales=10**rng.uniform(-1.5,1.5,size=7)
        transforms.append((f"anisotropic {index+1}",left@np.diag(scales)@right))

    results=[]
    for name,transform in transforms:
        design=features@transform
        projection=design@np.linalg.pinv(design)
        full_prediction=design@np.linalg.lstsq(design,labels,rcond=None)[0]
        np.testing.assert_allclose(projection,projector,atol=1e-9,rtol=0)
        np.testing.assert_allclose(full_prediction,signal,atol=1e-9,rtol=0)
        deficient_prediction=fit(design,weights)
        full_rank_prediction=fit(design,full_weights)
        invariant_prediction=prediction_norm_fit(design,weights)
        invariant_full=prediction_norm_fit(design,full_weights)
        invariant_ratio=float(np.linalg.norm(labels-invariant_prediction)**2)
        np.testing.assert_allclose(invariant_prediction,reference,atol=1e-7,rtol=0)
        np.testing.assert_allclose(invariant_full,reference_full,atol=1e-7,rtol=0)
        np.testing.assert_allclose(invariant_ratio,1377/1000,atol=1e-7,rtol=0)
        np.testing.assert_allclose(full_rank_prediction,reference_full,atol=1e-8,rtol=0)
        ratio=float(np.linalg.norm(labels-deficient_prediction)**2)
        if name=="identity" or name.startswith("orthogonal"):
            np.testing.assert_allclose(deficient_prediction,reference,atol=1e-9,rtol=0)
        results.append({
            "basis_change":name,
            "condition_number":float(np.linalg.cond(transform)),
            "prediction_norm_ratio":invariant_ratio,
            "prediction_norm_prediction_change":float(np.linalg.norm(invariant_prediction-reference)),
            "prediction_norm_full_rank_change":float(np.linalg.norm(invariant_full-reference_full)),
            "fixed_deficient_support_ratio":ratio,
            "orthonormal_reference_ratio":reference_ratio,
            "difference_from_reference":ratio-reference_ratio,
            "deficient_prediction_change":float(np.linalg.norm(deficient_prediction-reference)),
            "full_rank_prediction_change":float(np.linalg.norm(full_rank_prediction-reference_full)),
            "max_leverage_change":float(np.max(np.abs(np.diag(projection)-np.diag(projector)))),
        })
    assert len(results)==60
    assert any(row["deficient_prediction_change"]>1e-5 for row in results)
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _lowest=min(results,key=lambda _entry:_entry["fixed_deficient_support_ratio"])
    _highest=max(results,key=lambda _entry:_entry["fixed_deficient_support_ratio"])
    mo.vstack([
        mo.md(f"""
        ## Coordinate-invariance checks passed

        All 60 changes preserved leverage and full-data predictions.
        Under prediction-norm tie-breaking, the deficient fit retained
        the reference ratio **{_lowest["orthonormal_reference_ratio"]:.9f}**
        in every coordinate system.

        Under Euclidean tie-breaking, the same support and weights
        gave ratios from **{_lowest["fixed_deficient_support_ratio"]:.9f}**
        to **{_highest["fixed_deficient_support_ratio"]:.9f}**.

        The prediction-norm convention transports the earlier fixed-frame
        energy results to other coordinates describing the same prediction
        space. The Euclidean minimum-norm convention in the original COLT
        problem retains its dependence on the feature representation.
        """),
        mo.ui.table(sorted(results,key=lambda _entry:_entry["fixed_deficient_support_ratio"])[:10],
                    selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="test_43_prediction_norm_invariance.csv",
                    mimetype="text/csv",label="Download all 60 basis changes"),
    ])
    return


if __name__=="__main__":
    app.run()
