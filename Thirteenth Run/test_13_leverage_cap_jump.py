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
        # Test 13 · Prove the leverage-cap jump

        Test 12 found a jump within one family at leverage cap $mu=1.05$.
        This notebook proves a jump for the **worst-case constant** itself.
        Keep five features, seven available rows and a six-row budget.
        Let $C_5(mu)$ be the worst best-selection loss ratio when all
        leverages are at most $mu(5/7)$.

        - For every $1lemu<1.05$, **$C_5(mu)le2$**.
        - At $mu=1.05$, the two-block example attains **$11/5$**.

        Thus the worst-case constant jumps by at least **$1/5$** at the
        endpoint. The exact curve below the endpoint remains open.
        Run all cells on CPU. The notebook includes the proof and
        checks the selection rule on 60 generated frames.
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
        ## 1. A selector for unequal row lengths

        Take an orthonormal basis $B$ for the two-dimensional residual space
        and normalize the nonzero full-data residual to unit norm. The
        squared length of row $i$ of $B$ is $ell_i=1-h_i$, where $h_i$
        is feature leverage. Flip row signs so all residuals are positive.
        In these oriented coordinates, row $i$ is
        $sqrt{ell_i}(cos	heta_i,sin	heta_i)$ with
        $-pi/2<	heta_i<pi/2$. The diagonal row sign flips preserve
        the squared losses for every training weight.

        If any residual is zero, omit that row and retain the equal
        weights. In a realizable dataset, select a feature basis.
        Otherwise consider the groups at the two extreme angles. For
        one such group with mass $M=sum_{
m group}ell_i$, omit its
        largest-length row. Write $P=M-max_{
m group}ell_i$ and
        $kappa=P/(1-P)$. The candidate excess loss ratio is
        $E=kappacos^2	heta$ for that group's angle $	heta$.

        To construct the candidate fit, let $g_i=sqrt{ell_i}$ on the
        retained partners of the omitted row, and zero elsewhere.
        Let $H=I-BB^	op$ be the feature-space projector. The prediction
        change is $p=(cos	heta)Hg/(1-P)$. This zeros the retained
        partners' residuals and satisfies $lVert p
Vert^2=E$.

        Use the smaller score of the two ends. To see why its weights
        exist, let $M_1,M_2$ be the two end masses and let $c$ be the
        cosine of their angular separation. Positive semidefiniteness of
        the frame operator after removing both groups gives
        $M_1M_2 c^2le(1-M_1)(1-M_2)$. Since $P_i<M_ile1$, it follows
        that $kappa_1kappa_2 c^2<1$.

        If the selected candidate had nonpositive fitted residual at
        the opposite endpoint, then
        $cos	heta_2le-kappa_1 ccos	heta_1$ and consequently
        $E_2<E_1$, contradicting the choice of the smaller score. The
        normalized fitted residual is linear in row direction outside
        the partner group. Its expression is positive at both endpoints
        and hence in between. The perpendicular to the omitted
        direction now supplies positive weights by dividing its inner
        products by these positive fitted residuals. The partners
        receive any positive weights. The weighted normal equations
        hold, and deleting one row preserves rank because $h_i<1$.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Why the threshold is exactly 1.05

        For $mu<1.05$ every $ell_i$ is strictly greater than $1/4$.
        A direction group has mass at most 1 by $B^	op B=I$, so at
        most three rows can share any direction. Omitting the largest
        row leaves $Ple(2/3)Mle2/3$ and $kappale2$.

        The mass-weighted doubled angles sum to zero. Their undoubled
        angular interval has width at least $pi/2$, so the farther
        endpoint has $cos^2	hetale1/2$. Its score is at most 1.
        The constructed selector takes the smaller score, giving
        ratio at most $1+1=2$ for every dataset below the threshold.

        At $mu=1.05$, four rows can share a direction. Use four frame
        rows of squared length $1/4$ along one axis and three of squared
        length $1/3$ along the perpendicular axis. The two resulting
        feature leverages are $3/4$ and $2/3$. Choose a unit residual
        with energies $2/5$ and $3/5$ on these two axes.

        Omitting a member of the four-row group forces three zero
        residuals and costs excess at least $3(2/5)=6/5$. Omitting
        a member of the three-row group costs at least $2(3/5)=6/5$.
        These follow from the projected-partner indicator bound and
        are attained by the selector. Smaller full-rank supports are
        limits of six-row supports. A large generic label translation
        excludes every rank-deficient support under minimum-norm
        tie-breaking without changing either the leverage or the
        full-data residual.

        The exact ratio on this example is $11/5$. This matches the
        unrestricted five-feature, six-selected-row bound of Liu
        and Wang (2026, Theorem 2). Thus $C_5(1.05)=11/5$ whereas
        its left limit is at most 2.

        [Liu and Wang, Weighted Data Selection: Sharp Upper-Half and Five-Dimensional Laws](https://arxiv.org/html/2610.00101)
        """
    )
    return


@app.cell
def _(Fraction):
    endpoint_cap = Fraction(21, 20)
    average_leverage = Fraction(5, 7)
    minimum_frame_mass = 1 - endpoint_cap * average_leverage
    assert minimum_frame_mass == Fraction(1, 4)
    below_endpoint_bound = 1 + (Fraction(2, 3) / Fraction(1, 3)) * Fraction(1, 2)
    endpoint_ratio = 1 + min(3 * Fraction(2, 5), 2 * Fraction(3, 5))
    jump_floor = endpoint_ratio - below_endpoint_bound
    assert below_endpoint_bound == 2
    assert endpoint_ratio == Fraction(11, 5)
    assert jump_floor == Fraction(1, 5)
    return below_endpoint_bound, endpoint_cap, endpoint_ratio, jump_floor


@app.cell
def _(np):
    def unit(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def close(first, second, fixed):
        resultant = np.sum(fixed, axis=0)
        length = np.linalg.norm(resultant)
        axis = resultant / length
        perpendicular = np.array([-axis[1], axis[0]])
        base = (second**2 - first**2 - length**2) / (2 * length)
        left = base * axis + np.sqrt(max(0.0, first**2 - base**2)) * perpendicular
        return left / first, (-resultant - left) / second

    def make_equal_frame(groups):
        return np.sqrt(2 / 7) * np.stack(
            [
                unit(np.arctan2(vector[1], vector[0]) / 2)
                for vector, count in groups
                for _ in range(count)
            ]
        )

    axis = unit(0)
    frames = []
    _blends = np.r_[0, np.linspace(0.05, 0.95, 14), 1 - 10.0 ** (-np.linspace(2, 9, 14))]
    for _index, _blend in enumerate(_blends):
        _a = (1 - _blend) * (6 / 7) + _blend * (3 / 4)
        _b = (1 - _blend) * (6 / 7) + _blend
        _c = (1 - _blend) * (2 / 7) + _blend * (1 / 4)
        _first, _second = close(_a, _b, [_c * axis])
        _frame = np.stack(
            [np.sqrt(_a / 3) * unit(np.arctan2(_first[1], _first[0]) / 2)] * 3
            + [np.sqrt(_b / 3) * unit(np.arctan2(_second[1], _second[0]) / 2)] * 3
            + [np.sqrt(_c) * axis]
        )
        frames.append((f"path-{_index:02d}", "approaching endpoint", False, _frame))

    _frame = np.array([[1 / 2, 0]] * 4 + [[0, 1 / np.sqrt(3)]] * 3)
    frames.append(("endpoint", "four plus three", True, _frame))

    _first, _second = close(3, 3, [axis])
    _bases = [("331", make_equal_frame([(_first, 3), (_second, 3), (axis, 1)]))]
    _first, _second = close(2, 2, [3 * axis])
    _bases.append(("322", make_equal_frame([(axis, 3), (_first, 2), (_second, 2)])))
    _fixed = [unit(0.5), unit(-0.5)]
    _first, _second = close(3, 2, _fixed)
    _bases.append(("3211", make_equal_frame([(_first, 3), (_second, 2), *[(v, 1) for v in _fixed]])))
    _fixed = [axis, unit(1.3)]
    _first, _second = close(2, 2, [2 * axis, _fixed[1]])
    _bases.append(("2221", make_equal_frame([(_first, 2), (_second, 2), (axis, 2), (_fixed[1], 1)])))
    _fixed = [axis, unit(1.5), unit(-2)]
    _first, _second = close(2, 2, _fixed)
    _bases.append(("22111", make_equal_frame([(_first, 2), (_second, 2), *[(v, 1) for v in _fixed]])))

    _rng = np.random.default_rng(202613)
    for _pattern, _base in _bases:
        for _index in range(6):
            _noise = _rng.normal(size=7)
            _strength = 0.08
            while True:
                _candidate = _base * np.exp(_strength * _noise[:, None])
                _values, _vectors = np.linalg.eigh(_candidate.T @ _candidate)
                _candidate = _candidate @ ((_vectors / np.sqrt(_values)) @ _vectors.T)
                if np.min(np.sum(_candidate**2, axis=1)) > 0.25 + 1e-8:
                    break
                _strength /= 2
            frames.append((f"{_pattern}-{_index + 1}", "independent perturbation", False, _candidate))

    assert len(frames) == 60
    return (frames,)


@app.cell
def _(np):
    def construct_selection(frame, features, direction):
        perpendicular = np.array([-direction[1], direction[0]])
        residual = frame @ direction
        lengths = np.sum(frame**2, axis=1)
        zeros = np.flatnonzero(np.abs(residual) < 1e-11)
        if zeros.size:
            weights = np.ones(7)
            weights[zeros[0]] = 0
            return weights, 1.0

        signs = np.sign(residual)
        angles = np.arctan2((frame @ perpendicular) * signs, np.abs(residual))
        choices = []
        for extreme, side in ((int(np.argmin(angles)), 1), (int(np.argmax(angles)), -1)):
            group = np.flatnonzero(np.abs(angles - angles[extreme]) < 1e-9)
            omitted = int(group[np.argmax(lengths[group])])
            partners = group[group != omitted]
            mass = float(lengths[partners].sum())
            cosine = abs(residual[omitted]) / np.sqrt(lengths[omitted])
            score = mass * cosine**2 / (1 - mass)
            choices.append((score, side, omitted, group, partners, mass, cosine))

        score, side, omitted, group, partners, mass, cosine = min(choices, key=lambda item: item[0])
        indicator = np.zeros(7)
        indicator[partners] = signs[partners] * np.sqrt(lengths[partners])
        change = (cosine / (1 - mass)) * (features @ (features.T @ indicator))
        outside = np.ones(7, dtype=bool)
        outside[group] = False
        fitted = (residual - change) * signs
        assert np.max(np.abs(fitted[partners]), initial=0) < 1e-8
        assert np.all(fitted[outside] > 0)
        weights = np.ones(7)
        weights[omitted] = 0
        weights[outside] = (
            np.sqrt(lengths[outside])
            * np.sin(side * (angles[outside] - angles[omitted]))
            / fitted[outside]
        )
        weights /= weights.sum()
        assert np.all(weights[np.arange(7) != omitted] > 0)
        assert np.linalg.norm(features.T @ (weights * (residual - change))) < 1e-8
        np.testing.assert_allclose(float(change @ change), score, rtol=0, atol=1e-8)
        return weights, 1 + score

    return (construct_selection,)


@app.cell
def _(below_endpoint_bound, construct_selection, endpoint_ratio, frames, np):
    results = []
    _endpoint_angle = np.rad2deg(np.arctan(np.sqrt(3 / 2)))
    _left_limit_angle = 180 - np.rad2deg(np.arctan(np.sqrt(1 / 2)))
    for _identifier, _family, _is_endpoint, _frame in frames:
        _features = np.linalg.qr(_frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        _max_leverage = float(np.max(np.sum(_features**2, axis=1)))
        if _is_endpoint:
            np.testing.assert_allclose(_max_leverage, 0.75, atol=1e-10, rtol=0)
        else:
            assert _max_leverage < 0.75
        _zeros = (np.rad2deg(np.arctan2(_frame[:, 1], _frame[:, 0])) + 90) % 180
        _angles = np.unique(np.r_[np.arange(0, 180, 0.5), _zeros, _endpoint_angle, _left_limit_angle])
        _max_ratio = 0
        _largest_gap = 0
        for _degrees in _angles:
            _angle = np.deg2rad(_degrees)
            _u = np.array([np.cos(_angle), np.sin(_angle)])
            _weights, _ratio = construct_selection(_frame, _features, _u)
            _residual = _frame @ _u
            _root_weights = np.sqrt(_weights / _weights.sum())
            _fit = np.linalg.lstsq(_features * _root_weights[:, None], _residual * _root_weights, rcond=None)[0]
            _direct = float(np.linalg.norm(_residual - _features @ _fit) ** 2)
            _max_ratio = max(_max_ratio, _ratio)
            _largest_gap = max(_largest_gap, abs(_direct - _ratio))
        assert _largest_gap < 1e-7
        _bound = endpoint_ratio if _is_endpoint else below_endpoint_bound
        assert _max_ratio <= float(_bound) + 1e-8
        if _is_endpoint:
            np.testing.assert_allclose(_max_ratio, float(endpoint_ratio), atol=1e-8, rtol=0)
        results.append(
            {
                "frame_id": _identifier,
                "family": _family,
                "normalized_leverage_cap": _max_leverage / (5 / 7),
                "max_leverage": _max_leverage,
                "angles_checked": len(_angles),
                "largest_constructed_ratio": _max_ratio,
                "theoretical_bound": str(_bound),
                "max_direct_fit_gap": _largest_gap,
            }
        )
    return (results,)


@app.cell
def _(csv, endpoint_cap, endpoint_ratio, io, jump_floor, mo, results):
    _total = sum(row["angles_checked"] for row in results)
    _maximum = max(row["largest_constructed_ratio"] for row in results if row["frame_id"] != "endpoint")
    _error = max(row["max_direct_fit_gap"] for row in results)
    _path = [row for row in results if row["family"] == "approaching endpoint"]
    _endpoint = next(row for row in results if row["frame_id"] == "endpoint")
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification passed

                - **Constructed weighted fits checked** · {_total:,} across {len(results)} frames.
                - **Largest sampled ratio strictly below the endpoint** · {_maximum:.9f}.
                - **Endpoint** · At cap {endpoint_cap}, the ratio is exactly **{endpoint_ratio}**.
                - **Proved jump in the worst-case constant** · At least **{jump_floor}**.
                - **Largest direct-fit discrepancy** · {_error:.2e}.

                The proof gives an upper bound of 2 strictly below the
                endpoint. The sampled ratios may be smaller. Determining
                the exact left limit and the curve below 1.05 remains open.
                """
            ),
            mo.ui.table(_path[-4:] + [_endpoint], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_13_leverage_cap_jump_results.csv",
                mimetype="text/csv",
                label="Download all 60 frame checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
