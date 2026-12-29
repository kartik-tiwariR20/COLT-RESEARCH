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
        # Test 09 · The sharp guarantee is $14/9$

        **Claim.** With seven labeled rows, five independent feature
        columns, one numerical output, and leverage $5/7$ on every row,
        there is a positively weighted selection of at most six rows
        whose full-data loss is at most **$14/9$ times optimal**. The
        $3+3+1$ construction from Test 05 proves this constant is sharp.

        This notebook contains a proof for every admissible dataset.
        The calculations below check the sharp constants exactly and
        exercise the constructive selector on the frame family from
        Test 08. The proof does not depend on the sampled cases.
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
        ## 1. Reduce to two residual dimensions

        Let $X$ have rank five, let $w^star$ be the full-data fit, and
        let $r=y-Xw^star$. If $r=0$, a basis of five feature rows gives
        an exact fit. Otherwise normalize the responses and residual
        by $lVert r
Vert_2$, so $lVert r
Vert_2=1$.

        Let $B$ have two orthonormal columns spanning $ker X^	op$,
        and let $H=I-BB^	op$ be the feature-space projector. Since
        $H_{ii}=5/7$, the length of every row $b_i$ of $B$ is
        $sqrt{2/7}$. Deleting any one row preserves feature rank:
        a deletion loses rank only when its leverage equals 1.
        If $r_i=0$ for some row $i$, delete it and keep equal weights.
        The original fit still satisfies the normal equations.

        Otherwise flip the signs of both $x_i$ and $y_i$ whenever
        $r_i<0$. This preserves every squared loss, including weighted
        losses, and orients the residual rows so their projections onto
        the response direction are all positive. In coordinates with
        that direction as the horizontal axis, write
        $b_i=sqrt{2/7}(cos	heta_i,sin	heta_i)$, where
        $-pi/2<	heta_i<pi/2$ and $r_i=sqrt{2/7}cos	heta_i$.

        If either extreme angle is a singleton, omit its row. Choose a
        vector perpendicular to that row pointing into the half-plane
        of all the retained rows. Its inner products with the retained
        rows are positive. Dividing each by $r_i$ gives positive
        training weights whose weighted residual lies in $ker X^	op$.
        The weighted fit is therefore exactly $w^star$.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Construct weights when both extremes repeat

        Choose the extreme with the larger absolute angle. Reflect the
        vertical coordinate if necessary so this angle is $-a$ and the
        other end is $b$, with $ble a$. All angles lie in $[-a,a]$.
        Write $m$ for the multiplicity of the chosen direction.
        The identity $B^	op B=I_2$ implies $m(2/7)le1$, so $m$ is 2 or 3.

        Omit one row at $-a$. Let $g$ be the indicator of the $k=m-1$
        retained partners at $-a$. Put $r_j=sqrt{2/7}cos a$ and set
        the prediction change to
        $$p=rac{r_j}{1-2k/7}Hg.$$
        This lies in the feature space and zeros the fitted residual on
        all retained partners. Its squared norm, which is also the
        excess loss ratio, is
        $$lVert p
Vert_2^2=rac{2k}{7-2k}cos^2 a.$$

        On every retained row outside that group the fitted residual is
        $$sqrt{2/7}left[
          cos	heta_i+rac{2k}{7-2k}cos a,cos(	heta_i+a)
        
ight].$$
        For $m=2$ this is positive because $cos	heta_igecos a>0$
        and $2k/(7-2k)=2/5$. For $m=3$, the frame identity gives
        $sum_i cos^2(	heta_i+a)=7/2$. The chosen triple uses 3 of
        that total. Since the other extreme occurs at least twice,
        $|cos(a+b)|le1/2$. For every row in the angular interval,
        $cos(	heta_i+a)gecos(a+b)ge-1/2$. With coefficient $4/3$,
        the fitted residual is again positive outside the partner group.

        Choose a vector perpendicular to the omitted direction with
        positive inner products on the other directions. Divide those
        inner products by the positive fitted residuals. Give each
        zero-residual partner any positive weight. The weighted
        residual belongs to $ker X^	op$, so the normal equations
        verify that the unique weighted fit has prediction change $p$.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Bound the angle of a triple

        A repeated pair already gives excess at most $2/5<5/9$.
        For a triple it suffices to show $cos^2 ale 5/12$.
        Define $a_0=arccossqrt{5/12}$ and suppose $a<a_0$.

        The $B^	op B=I_2$ identities imply that the seven unit
        vectors with angles $2	heta_i$ sum to zero. Rotate them by
        $2a$, so the chosen triple sits at angle zero. The other four
        unit vectors have angles $gamma_iin[0,4a]$ and sum to
        $(-3,0)$. Each of their real parts must be nonpositive:
        one positive real part plus three real parts at least $-1$
        cannot sum to $-3$. Consequently
        $phi_i=gamma_i-piin[-pi/2,pi/2]$,
        $sum_isinphi_i=0$, and $sum_icosphi_i=3$.

        Put $s_0=sin(4a_0-pi)=sqrt{35}/18$. Since $a<a_0$,
        the numbers $z_i=sinphi_i$ all satisfy $z_i<s_0$ and sum
        to zero. They lie in the interior of the simplex whose four
        vertices are the permutations of $(-3s_0,s_0,s_0,s_0)$.
        Indeed, the convex coefficients are $(s_0-z_i)/(4s_0)$.

        On this simplex the function
        $sum_isqrt{1-z_i^2}$ is strictly concave. At every vertex its
        value is
        $$sqrt{1-9s_0^2}+3sqrt{1-s_0^2}=rac16+3cdotrac{17}{18}=3.$$
        At an interior point the value must exceed 3. This contradicts
        $sum_icosphi_i=3$. Thus $age a_0$, giving excess at most
        $(4/3)(5/12)=5/9$. Together the cases give the universal
        upper bound **$1+5/9=14/9$**.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4. Match the upper bound

        Use three residual rows at each of $-a_0$ and $a_0$, plus
        a singleton at angle zero. Their common length is
        $sqrt{2/7}$, and their two columns are orthonormal.
        Take the response direction horizontal. Each triple row
        has squared residual $5/42$.

        Omitting a triple member forces the fitted residuals of
        its two retained partners to be zero. The squared norm of
        the projection of their indicator onto the feature space
        is $6/7$, so every such fit has excess at least
        $(2sqrt{5/42})^2/(6/7)=5/9$.
        Omitting the singleton forces one whole triple to have
        nonpositive fitted residuals. Its projected indicator has
        squared norm $3/7$, giving excess at least $5/2$.

        Smaller full-rank fits are covered by adding rows with weights
        tending to zero. To exclude rank-deficient fits, choose an
        orthonormal feature basis and a full-data coefficient outside
        every proper selected row span, then scale it by a large
        constant. This label translation leaves the residual and
        leverages unchanged. By minimum-norm tie-breaking, every
        rank-deficient fit stays in its selected feature span and
        incurs a uniformly large error. This is the construction
        verified exactly in Test 05.

        The worst-case loss ratio over this class of seven-row
        datasets is therefore **exactly $14/9$**.
        """
    )
    return


@app.cell
def _(Fraction):
    cos_a_squared = Fraction(5, 12)
    cos_double = 2 * cos_a_squared - 1
    cos_quadruple = 2 * cos_double**2 - 1
    s_zero_squared = 1 - cos_quadruple**2
    assert cos_double == Fraction(-1, 6)
    assert cos_quadruple == Fraction(-17, 18)
    assert s_zero_squared == Fraction(35, 324)
    assert 9 * s_zero_squared < 1
    assert 1 - 9 * s_zero_squared == Fraction(1, 6) ** 2
    assert 1 - s_zero_squared == Fraction(17, 18) ** 2
    assert Fraction(1, 6) + 3 * Fraction(17, 18) == 3
    pair_excess_cap = Fraction(2, 5)
    triple_excess_cap = Fraction(4, 3) * cos_a_squared
    lower_bound = 1 + 4 * Fraction(5, 42) / Fraction(6, 7)
    assert pair_excess_cap < triple_excess_cap
    assert 1 + triple_excess_cap == lower_bound == Fraction(14, 9)
    return (lower_bound,)


@app.cell
def _(np):
    def unit_vector(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def close_doubled_directions(first_mass, second_mass, fixed_vectors):
        """Return unit directions whose weighted sum closes the polygon."""
        resultant = np.sum(fixed_vectors, axis=0)
        length = np.linalg.norm(resultant)
        axis = resultant / length
        perpendicular = np.array([-axis[1], axis[0]])
        first_projection = (
            second_mass**2 - first_mass**2 - length**2
        ) / (2 * length)
        offset = np.sqrt(max(0.0, first_mass**2 - first_projection**2))
        first = first_projection * axis + offset * perpendicular
        second = -resultant - first
        return first / first_mass, second / second_mass

    def assemble_frame(groups):
        directions = []
        for vector, count in groups:
            direction = unit_vector(np.arctan2(vector[1], vector[0]) / 2)
            directions.extend([direction] * count)
        return np.sqrt(2 / 7) * np.stack(directions)

    _axis = np.array([1.0, 0.0])
    _first, _second = close_doubled_directions(3, 3, [_axis])
    _control = assemble_frame([(_first, 3), (_second, 3), (_axis, 1)])
    frames = [("331-control", "3+3+1 control", 0.0, _control)]
    _triplet_angle = np.arccos(-1 / 6)

    # Split one row away from one triple, then both triples. Re-close the
    # doubled-angle polygon each time to preserve exact equal leverage.
    for _distance in (-1, -0.5, -0.25, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.25, 0.5, 1):
        _radians = np.deg2rad(_distance)
        _detached = unit_vector(-_triplet_angle + _radians)
        _first, _second = close_doubled_directions(3, 2, [_axis, _detached])
        _groups = [(_first, 3), (_second, 2), (_axis, 1), (_detached, 1)]
        frames.append((f"split-one-{_distance:+.2f}", "3+2+1+1 near control", _distance, assemble_frame(_groups)))

        _other_detached = unit_vector(_triplet_angle - _radians)
        _first, _second = close_doubled_directions(2, 2, [_axis, _detached, _other_detached])
        _groups = [(_first, 2), (_second, 2), (_axis, 1), (_detached, 1), (_other_detached, 1)]
        frames.append((f"split-both-{_distance:+.2f}", "2+2+1+1+1 near control", _distance, assemble_frame(_groups)))

    _rng = np.random.default_rng(202606)
    _count = 0
    while _count < 14:
        _angles = np.sort(_rng.uniform(-np.pi, np.pi, size=2))
        _fixed = [_axis, *(unit_vector(angle) for angle in _angles)]
        if np.linalg.norm(np.sum(_fixed, axis=0)) < 0.1:
            continue
        _first, _second = close_doubled_directions(2, 2, _fixed)
        _groups = [(_first, 2), (_second, 2), *((vector, 1) for vector in _fixed)]
        _group_angles = np.sort([np.arctan2(vector[1], vector[0]) for vector, _ in _groups])
        _separation = np.min(np.diff(np.r_[_group_angles, _group_angles[0] + 2 * np.pi]))
        if _separation < np.deg2rad(0.2):
            continue
        _count += 1
        frames.append(
            (f"two-pair-{_count:02d}", "2+2+1+1+1 broad", None, assemble_frame(_groups))
        )

    _baseline = np.sqrt(2 / 7) * np.array(
        [[1, 0]] * 3
        + [[1 / np.sqrt(8), np.sqrt(7 / 8)]] * 2
        + [[1 / np.sqrt(8), -np.sqrt(7 / 8)]] * 2
    )
    frames.append(("322-baseline", "3+2+2", None, _baseline))

    for _index, _degrees in enumerate(np.linspace(5, 55, 10), start=1):
        _angle = np.deg2rad(_degrees)
        _fixed = [unit_vector(_angle), unit_vector(-_angle)]
        _first, _second = close_doubled_directions(3, 2, _fixed)
        _groups = [(_first, 3), (_second, 2), (_fixed[0], 1), (_fixed[1], 1)]
        frames.append((f"3211-wide-{_index:02d}", "3+2+1+1 broad", float(_degrees), assemble_frame(_groups)))

    for _index, _degrees in enumerate(np.linspace(8, 172, 10), start=1):
        _singleton = unit_vector(np.deg2rad(_degrees))
        _first, _second = close_doubled_directions(2, 2, [2 * _axis, _singleton])
        _groups = [(_first, 2), (_second, 2), (_axis, 2), (_singleton, 1)]
        frames.append((f"2221-{_index:02d}", "2+2+2+1", float(_degrees), assemble_frame(_groups)))

    assert len(frames) == 60
    return (frames,)



@app.cell
def _(np):
    def select_rows(frame, features, response_angle):
        unit = np.array([np.cos(response_angle), np.sin(response_angle)])
        perpendicular = np.array([-unit[1], unit[0]])
        residual = frame @ unit
        zero = np.flatnonzero(np.abs(residual) <= 1e-10)
        if zero.size:
            removed = int(zero[0])
            weights = np.ones(7)
            weights[removed] = 0
            return weights, "zero residual", 1.0

        signs = np.sign(residual)
        oriented_angles = np.arctan2((frame @ perpendicular) * signs, np.abs(residual))
        low = int(np.argmin(oriented_angles))
        high = int(np.argmax(oriented_angles))
        low_group = np.flatnonzero(np.abs(oriented_angles - oriented_angles[low]) <= 1e-8)
        high_group = np.flatnonzero(np.abs(oriented_angles - oriented_angles[high]) <= 1e-8)

        if len(low_group) == 1:
            removed, group, side = low, low_group, 1
        elif len(high_group) == 1:
            removed, group, side = high, high_group, -1
        elif abs(oriented_angles[low]) >= abs(oriented_angles[high]):
            removed, group, side = low, low_group, 1
        else:
            removed, group, side = high, high_group, -1

        partners = group[group != removed]
        outside = np.ones(7, dtype=bool)
        outside[group] = False
        indicator = np.zeros(7)
        indicator[partners] = signs[partners]
        scale = abs(residual[removed]) / (1 - 2 * len(partners) / 7)
        change = scale * (features @ (features.T @ indicator))
        fitted = (residual - change) * signs
        assert np.max(np.abs(fitted[partners]), initial=0) < 1e-8
        assert np.all(fitted[outside] > 0)
        weights = np.ones(7)
        weights[removed] = 0
        weights[outside] = np.sin(side * (oriented_angles[outside] - oriented_angles[removed])) / fitted[outside]
        assert np.all(weights[np.arange(7) != removed] > 0)
        assert np.linalg.norm(features.T @ (weights * (residual - change))) < 1e-7

        case = {0: "singleton extreme", 1: "repeated pair", 2: "repeated triple"}[len(partners)]
        ratio = 1 + float(change @ change)
        return weights, case, ratio

    return (select_rows,)


@app.cell
def _(frames, lower_bound, np, select_rows):
    frame_results = []
    for _frame_id, _pattern, _parameter, _frame in frames:
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        _features = np.linalg.qr(_frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(np.sum(_features**2, axis=1), 5 / 7, atol=1e-9)
        _zero_angles = (np.rad2deg(np.arctan2(_frame[:, 1], _frame[:, 0])) + 90) % 180
        _angles = np.unique(np.r_[np.arange(0, 180, 0.5), _zero_angles])
        _counts = dict.fromkeys(("zero residual", "singleton extreme", "repeated pair", "repeated triple"), 0)
        _best_ratio = 0.0
        _max_direct_error = 0.0
        for _angle in _angles:
            _radians = np.deg2rad(_angle)
            _weights, _case, _ratio = select_rows(_frame, _features, _radians)
            _counts[_case] += 1
            _residual = _frame @ np.array([np.cos(_radians), np.sin(_radians)])
            _roots = np.sqrt(_weights / _weights.sum())
            _fit = np.linalg.lstsq(_features * _roots[:, None], _residual * _roots, rcond=None)[0]
            _direct = float(np.linalg.norm(_residual - _features @ _fit) ** 2)
            _max_direct_error = max(_max_direct_error, abs(_direct - _ratio))
            assert _ratio <= float(lower_bound) + 1e-8
            if _ratio > _best_ratio:
                _best_ratio, _best_angle = _ratio, float(_angle)
        assert _max_direct_error < 1e-7
        frame_results.append(
            {
                "frame_id": _frame_id,
                "pattern": _pattern,
                "angles": len(_angles),
                "zero_residual_cases": _counts["zero residual"],
                "singleton_extreme_cases": _counts["singleton extreme"],
                "repeated_pair_cases": _counts["repeated pair"],
                "repeated_triple_cases": _counts["repeated triple"],
                "max_constructive_ratio": _best_ratio,
                "angle_at_max_degrees": _best_angle,
                "max_direct_fit_error": _max_direct_error,
            }
        )
    frame_results.sort(key=lambda row: row["max_constructive_ratio"], reverse=True)
    np.testing.assert_allclose(
        frame_results[0]["max_constructive_ratio"], float(lower_bound), atol=1e-8, rtol=0
    )
    return (frame_results,)


@app.cell
def _(csv, frame_results, io, lower_bound, mo):
    _counts = [sum(row[key] for row in frame_results) for key in (
        "angles", "zero_residual_cases", "singleton_extreme_cases",
        "repeated_pair_cases", "repeated_triple_cases",
    )]
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(frame_results[0]))
    _writer.writeheader()
    _writer.writerows(frame_results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification results

                - **Exact worst-case ratio for this class** · **{lower_bound}**.
                - **Direct fits checked** · {_counts[0]:,} on {len(frame_results)} frames.
                - **Selector branches** · {_counts[1]:,} zero residual,
                  {_counts[2]:,} singleton extreme, {_counts[3]:,} repeated pair,
                  and {_counts[4]:,} repeated triple.
                - **Largest constructed ratio in the checks** ·
                  {frame_results[0]["max_constructive_ratio"]:.9f}.

                The exact constants and direct fit checks passed.
                The universal result covers every full-rank seven-row,
                five-feature scalar dataset with all leverages equal to $5/7$.
                """
            ),
            mo.ui.table(frame_results[:10], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_09_sharp_bound_verification.csv",
                mimetype="text/csv",
                label="Download verification results",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
