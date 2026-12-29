# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15", "numpy>=1.26"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Test 10 · The sharp even–odd law for equal leverage

        Test 09 proved the sharp ratio $14/9$ for five features.
        We now keep two residual dimensions by taking $N=d+2$
        available rows and selecting at most $d+1$.

        For full-column-rank scalar least squares with leverage
        $d/(d+2)$ on every row, the sharp worst-case loss ratio is

        $$
        egin{cases}
        1+d/4, & d 	ext{ even},\[2pt]
        1+dfrac{d(d-1)}{6(d+1)}, & d 	ext{ odd}.
        end{cases}
        $$

        The notebook gives a proof for every integer $dge2$ and
        checks the constructive selector on 60 frames in 12 dimensions.
        The proof covers all admissible datasets. The computational
        checks exercise the formulas and training weights.
        """
    )
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction

    import numpy as np

    return Fraction, csv, io, np


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. Which omission gives a realizable fit?

        Let $B$ span the two-dimensional residual space, with
        orthonormal columns. Each row has length $sqrt{2/N}$.
        Normalize the full-data residual to unit norm. If it is zero
        on one row, omit that row and the normal equations still
        hold. If the entire dataset is realizable, a basis suffices.

        Orient the residual rows so each residual is positive.
        Their unit directions $v_i$ are now in one open half-plane
        and satisfy $sum_i v_iv_i^	op=(N/2)I$. If either end of
        the angular ordering occurs only once, omit that row.
        A perpendicular vector gives positive inner products on all
        retained rows. Dividing those inner products by the residuals
        gives positive training weights with zero weighted gradient.

        Otherwise let $m,n$ be the multiplicities of the two
        extreme directions, with angle cosines $x_m,x_n>0$ relative
        to the normalized response. If we omit a row from the group
        of size $m$, the projection from Test 09 that zeros the
        remaining $m-1$ partners has excess
        $$E_m=kappa_m x_m^2,qquad
          kappa_m=rac{2(m-1)}{N-2(m-1)}.$$
        The fitted residual at the other endpoint, divided by
        $sqrt{2/N}$, is $x_n+kappa_m x_m c$, where $c$ is the inner
        product of the extreme unit directions.

        The frame identity makes
        $(N/2)I-mv_mv_m^	op-nv_nv_n^	op$ positive semidefinite.
        Its determinant gives
        $$c^2lerac{(N/2-m)(N/2-n)}{mn},qquad
          kappa_mkappa_n c^2<1.$$
        The strict inequality follows by substituting the two
        $kappa$ values. If the fitted residual at the other
        endpoint were nonpositive, we would have
        $x_nlekappa_m x_m|c|$ and therefore $E_n<E_m$.
        Thus choosing the **smaller** of $E_m$ and $E_n$ guarantees
        positive fitted residual at the other endpoint.

        The residual-sign expression is linear in the planar unit
        directions outside the chosen group. Every intermediate
        direction is a positive combination of the two endpoints,
        so its sign is positive too. The perpendicular-vector
        construction then produces positive weights. All deletions
        preserve rank because every leverage is below 1.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Bound the smaller score by looking at the farther endpoint

        The doubled-angle unit vectors sum to zero. Their original
        angle interval must therefore have width at least $pi/2$.
        The endpoint farther from the horizontal has absolute angle
        $agepi/4$ and $cos^2 ale1/2$. Every group has size at
        most $lfloor N/2
floor$ by the frame identity.

        For even $N=2k$, the largest possible $kappa_m$ is $k-1$.
        The farther endpoint has excess at most $(k-1)/2=d/4$.
        The selector uses the smaller of the two endpoint scores.

        For odd $N=2k+1$, if the farther endpoint has at most $k-1$
        rows, its score is at most $(k-2)/5$, below
        $(k-1)(2k-1)/(6k)$. It remains to consider a group of size $k$.

        Define $a_0=arccossqrt{(2k-1)/(4k)}$ and suppose $a<a_0$.
        Rotate the doubled angles so the farther endpoint is at
        angle zero. The remaining $k+1$ unit vectors lie at angles
        $gamma_iin[0,4a]$ and sum to $(-k,0)$. Their real parts
        are all nonpositive, since any positive real part plus $k$
        other real parts at least $-1$ cannot sum to $-k$.
        Thus $phi_i=gamma_i-piin[-pi/2,pi/2]$.

        Let $s_0=sqrt{4k^2-1}/(2k^2)=sin(4a_0-pi)$. The vector
        with entries $z_i=sinphi_i$ has zero sum and $z_i<s_0$.
        Its convex coefficients $(s_0-z_i)/((k+1)s_0)$ put it in
        the interior of the simplex with vertices given by the
        permutations of $(-ks_0,s_0,ldots,s_0)$.
        The function $sum_isqrt{1-z_i^2}$ is strictly concave and
        equals $k$ at each vertex because
        $$sqrt{1-k^2s_0^2}+ksqrt{1-s_0^2}
          =rac{1}{2k}+kleft(1-rac{1}{2k^2}
ight)=k.$$
        Its interior value must exceed $k$, contradicting
        $sum_icosphi_i=k$. Therefore $age a_0$ and the
        group of size $k$ has excess at most
        $$(2(k-1)/3)cos^2 a_0
          =rac{(k-1)(2k-1)}{6k}
          =rac{d(d-1)}{6(d+1)}.$$
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Match both upper bounds

        In even $N=2k$, use $k$ rows at each of $-pi/4$ and
        $pi/4$. In odd $N=2k+1$, use $k$ rows at each of
        $-a_0$ and $a_0$, plus a singleton at zero. Give every
        frame row length $sqrt{2/N}$ and take the response
        direction horizontal. Both frames have orthonormal columns.

        Deleting a member of a repeated group forces all $k-1$
        retained partners to have fitted residual zero. The norm
        of the required prediction change is at least the endpoint
        score $kappa_kcos^2 a$ by the projected-indicator
        Cauchy–Schwarz bound. It is $d/4$ in the even case and
        $d(d-1)/(6(d+1))$ in the odd case.

        In the odd case, omitting the singleton forces at least one
        entire group to have nonpositive fitted residuals. The
        squared norm of its projected indicator is $k/N$.
        Its $k$ identical positive full-data residuals then give
        excess at least $d/2$, which is above the claimed minimum.

        As in Test 05, adding a large generic linear term to the
        labels excludes rank-deficient supports under minimum-norm
        tie-breaking. For smaller full-rank supports, pad to $d+1$
        with weights tending to zero. This supplies a matching
        lower bound in every dimension.
        """
    )
    return


@app.cell
def _(Fraction):
    def sharp_ratio(dimension):
        if dimension % 2 == 0:
            return 1 + Fraction(dimension, 4)
        return 1 + Fraction(dimension * (dimension - 1), 6 * (dimension + 1))

    for _k in range(2, 101):
        _s_squared = Fraction(4 * _k**2 - 1, 4 * _k**4)
        assert 1 - _k**2 * _s_squared == Fraction(1, 2 * _k) ** 2
        assert 1 - _s_squared == (1 - Fraction(1, 2 * _k**2)) ** 2
        _odd_excess = Fraction(2 * (_k - 1), 3) * Fraction(2 * _k - 1, 4 * _k)
        assert 1 + _odd_excess == sharp_ratio(2 * _k - 1)
        assert Fraction(_k - 2, 5) < _odd_excess < Fraction(2 * _k - 1, 2)
        assert 1 + Fraction(_k - 1, 2) == sharp_ratio(2 * _k - 2)

    assert sharp_ratio(5) == Fraction(14, 9)
    assert sharp_ratio(7) == Fraction(15, 8)
    assert sharp_ratio(9) == Fraction(11, 5)
    return (sharp_ratio,)


@app.cell
def _(np):
    def unit(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def close_groups(first_count, second_count, fixed):
        resultant = np.sum(fixed, axis=0)
        length = np.linalg.norm(resultant)
        direction = resultant / length
        perpendicular = np.array([-direction[1], direction[0]])
        projection = (second_count**2 - first_count**2 - length**2) / (2 * length)
        side = np.sqrt(max(0, first_count**2 - projection**2))
        first = projection * direction + side * perpendicular
        return first / first_count, (-resultant - first) / second_count

    def create_frame(groups, row_count):
        rows = [
            unit(np.arctan2(direction[1], direction[0]) / 2)
            for direction, count in groups
            for _ in range(count)
        ]
        return np.sqrt(2 / row_count) * np.stack(rows)

    dimensions = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15)
    frames = []
    _rng = np.random.default_rng(202610)

    for _dimension in dimensions:
        _total = _dimension + 2
        _half = _total // 2
        _odd = _total % 2
        _axis = unit(0)
        _angle = np.arccos(-1 / (2 * _half)) if _odd else np.pi / 2
        _control = [(unit(-_angle), _half), (unit(_angle), _half)]
        if _odd:
            _control.append((_axis, 1))
        frames.append((_dimension, "sharp control", create_frame(_control, _total)))

        for _delta in (-0.6, 0.3):
            _epsilon = np.deg2rad(_delta)
            _extras = [unit(-_angle + _epsilon)]
            if _odd:
                _extras.append(_axis)
                _large = _half
            else:
                _extras.append(unit(_angle - _epsilon))
                _large = _half - 1
            _first, _second = close_groups(_large, _half - 1, _extras)
            _groups = [(_first, _large), (_second, _half - 1), *[(v, 1) for v in _extras]]
            frames.append((_dimension, f"perturbation {_delta:+.1f}", create_frame(_groups, _total)))

        _remaining = _total - 2 * (_half - 1)
        while True:
            _extras = [unit(angle) for angle in _rng.uniform(-np.pi, np.pi, _remaining)]
            _length = np.linalg.norm(np.sum(_extras, axis=0))
            if 0.05 < _length < 2 * (_half - 1):
                break
        _first, _second = close_groups(_half - 1, _half - 1, _extras)
        _groups = [(_first, _half - 1), (_second, _half - 1), *[(v, 1) for v in _extras]]
        frames.append((_dimension, "smaller groups", create_frame(_groups, _total)))

        _groups = [(unit(2 * np.pi * index / _total), 1) for index in range(_total)]
        frames.append((_dimension, "regular directions", create_frame(_groups, _total)))

    assert len(frames) == 60
    return (frames,)


@app.cell
def _(np):
    def select_rows(frame, features, angle):
        row_count = len(frame)
        unit_direction = np.array([np.cos(angle), np.sin(angle)])
        perpendicular = np.array([-unit_direction[1], unit_direction[0]])
        residual = frame @ unit_direction
        zeros = np.flatnonzero(np.abs(residual) < 1e-10)
        if zeros.size:
            weights = np.ones(row_count)
            weights[zeros[0]] = 0
            return weights, 1.0

        orientation = np.sign(residual)
        angles = np.arctan2((frame @ perpendicular) * orientation, np.abs(residual))
        ends = (int(np.argmin(angles)), int(np.argmax(angles)))
        groups = [np.flatnonzero(np.abs(angles - angles[end]) < 1e-8) for end in ends]
        scores = [
            (len(group) - 1) * residual[end] ** 2 / (1 - 2 * (len(group) - 1) / row_count)
            for end, group in zip(ends, groups)
        ]
        choice = int(np.argmin(scores))
        omitted = ends[choice]
        group = groups[choice]
        partners = group[group != omitted]
        outside = np.ones(row_count, dtype=bool)
        outside[group] = False
        indicator = np.zeros(row_count)
        indicator[partners] = orientation[partners]
        scale = abs(residual[omitted]) / (1 - 2 * len(partners) / row_count)
        change = scale * (features @ (features.T @ indicator))
        fitted = (residual - change) * orientation
        assert np.all(fitted[outside] > 0)
        assert np.max(np.abs(fitted[partners]), initial=0) < 1e-8

        side = 1 if choice == 0 else -1
        weights = np.ones(row_count)
        weights[omitted] = 0
        weights[outside] = np.sin(side * (angles[outside] - angles[omitted])) / fitted[outside]
        assert np.all(weights[np.arange(row_count) != omitted] > 0)
        weights /= weights.sum()
        assert np.linalg.norm(features.T @ (weights * (residual - change))) < 1e-8
        ratio = 1 + float(change @ change)
        np.testing.assert_allclose(ratio, 1 + scores[choice], atol=1e-8, rtol=0)
        return weights, ratio

    return (select_rows,)


@app.cell
def _(frames, np, select_rows, sharp_ratio):
    results = []
    for _dimension, _name, _frame in frames:
        _row_count = len(_frame)
        _bound = float(sharp_ratio(_dimension))
        _features = np.linalg.qr(_frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(np.sum(_features**2, axis=1), _dimension / _row_count, atol=1e-9)
        _zero_angles = (np.rad2deg(np.arctan2(_frame[:, 1], _frame[:, 0])) + 90) % 180
        _angles = np.unique(np.r_[np.arange(180, dtype=float), _zero_angles])
        _largest_ratio = 0
        _largest_gap = 0
        for _degrees in _angles:
            _radians = np.deg2rad(_degrees)
            _weights, _ratio = select_rows(_frame, _features, _radians)
            _residual = _frame @ np.array([np.cos(_radians), np.sin(_radians)])
            _roots = np.sqrt(_weights / _weights.sum())
            _fit = np.linalg.lstsq(_features * _roots[:, None], _residual * _roots, rcond=None)[0]
            _direct = float(np.linalg.norm(_residual - _features @ _fit) ** 2)
            assert _ratio <= _bound + 1e-8
            _largest_ratio = max(_largest_ratio, _ratio)
            _largest_gap = max(_largest_gap, abs(_direct - _ratio))
        assert _largest_gap < 1e-7
        if _name == "sharp control":
            np.testing.assert_allclose(_largest_ratio, _bound, atol=1e-8, rtol=0)
        results.append(
            {
                "dimension": _dimension,
                "available_rows": _row_count,
                "frame": _name,
                "angles_checked": len(_angles),
                "exact_worst_case_ratio": str(sharp_ratio(_dimension)),
                "largest_constructed_ratio": _largest_ratio,
                "max_direct_fit_gap": _largest_gap,
            }
        )
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _controls = [row for row in results if row["frame"] == "sharp control"]
    _checks = sum(row["angles_checked"] for row in results)
    _largest_error = max(row["max_direct_fit_gap"] for row in results)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification passed

                - **Frames** · {len(results)} across {len(_controls)} dimensions.
                - **Direct weighted fits** · {_checks:,}.
                - **Sharp controls** · All {len(_controls)} attain the predicted ratio.
                - **Largest direct-fit discrepancy** · {_largest_error:.2e}.

                These checks verify the selector on the sampled cases.
                The proof establishes the even–odd formula for every
                full-rank equal-leverage dataset in this fixed-size family.
                """
            ),
            mo.ui.table(_controls, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_10_sharp_parity_law_results.csv",
                mimetype="text/csv",
                label="Download the 60 frame results",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
