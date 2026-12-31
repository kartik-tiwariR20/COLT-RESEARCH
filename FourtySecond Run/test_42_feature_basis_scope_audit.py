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
    # Test 42 · Audit the feature-basis assumption

    Tests 26–41 studied signal energy on fixed frames with an
    orthonormal feature basis. This run checks why that assumption
    matters under minimum-Euclidean-norm tie-breaking.

    We use the seven-feature control at q=1/2 and energy 27/25.
    Its exact optimum in the orthonormal representation is 1377/1000.
    Apply 60 invertible changes of feature coordinates while keeping
    the labels, full prediction space, leverage scores, and signal
    energy fixed. Check one attaining deficient support and a
    full-rank control, using fixed positive training weights.

    Each fitted ratio is a feasible-selection upper bound for its
    representation. We do not optimize all supports after changing
    the basis. Run on CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What is tested

    Replacing X by XT for invertible T preserves its column space
    and the full-data least-squares prediction. It also preserves
    leverage because the feature projection matrix is unchanged.

    A full-rank selected problem has a unique prediction, so its
    predictions must also be invariant under the basis change.
    A deficient problem has multiple minimizers. Minimizing the
    Euclidean coefficient norm in the new coordinates can select
    a different full-data prediction from those minimizers.

    The experiment fixes the support and training weights throughout.
    A changed deficient-support ratio therefore isolates the effect
    of minimum-norm tie-breaking. An orthogonal basis change should
    preserve both fits and supplies an additional control.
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
def _(features, fit, full_weights, labels, np, projector, reference, reference_full, reference_ratio, signal, weights):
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
        np.testing.assert_allclose(full_rank_prediction,reference_full,atol=1e-8,rtol=0)
        ratio=float(np.linalg.norm(labels-deficient_prediction)**2)
        if name=="identity" or name.startswith("orthogonal"):
            np.testing.assert_allclose(deficient_prediction,reference,atol=1e-9,rtol=0)
        results.append({
            "basis_change":name,
            "condition_number":float(np.linalg.cond(transform)),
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
        ## Scope audit passed

        All 60 changes preserved full-data predictions and leverage.
        The identity and nine orthogonal controls preserved the
        deficient fit. Every full-rank control preserved its predictions.

        The fixed deficient-support ratio ranged from
        **{_lowest["fixed_deficient_support_ratio"]:.9f}** to
        **{_highest["fixed_deficient_support_ratio"]:.9f}**, compared with
        **{_lowest["orthonormal_reference_ratio"]:.9f}** in the original basis.

        These are feasible fixed-support fits. The experiment shows why
        the feature representation and coefficient norm must be specified
        when stating the signal-energy results.
        """),
        mo.ui.table(sorted(results,key=lambda _entry:_entry["fixed_deficient_support_ratio"])[:10],
                    selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="test_42_feature_basis_scope_audit.csv",
                    mimetype="text/csv",label="Download all 60 basis changes"),
    ])
    return


if __name__=="__main__":
    app.run()
