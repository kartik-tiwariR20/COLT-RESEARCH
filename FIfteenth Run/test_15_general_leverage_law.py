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
        # Test 15 · The leverage-cap law in every dimension

        Test 14 solved the five-feature case. Here we keep $d+2$
        available rows, a budget of $d+1$, and one numerical output,
        and extend the result to every integer $dge2$.

        For **even $d$**, the sharp ratio is $1+d/4$ for every
        normalized cap $muge1$.

        For **odd $d=2k-1$**, put $L=1-mu d/(d+2)$ and
        $p=(1-kL)((k+1)L-1)$. The threshold is
        $mu_*=1+1/((k+1)(2k-1))$. For $1lemu<mu_*$ the
        sharp ratio is

        $$1+rac{(k-1)(1-L)}
        {2+(k-2)L-2(k-1)p+2sqrt{p(1+(k-1)L+(k-1)^2p)}}.$$

        At and above $mu_*$ the sharp ratio is
        $1+k(k-1)/(2k-1)$. The left limit is $1+(k-1)/3$,
        so the exact jump is $(k^2-1)/(3(2k-1))$.

        The proof covers the full class. We check the constructive
        rule on 60 dimension-and-cap cases using a CPU.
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
        ## 1. Upper bounds from the two extreme groups

        Let an orthonormal residual frame have row masses
        $ell_i=1-h_i$ and orient every nonzero row so its residual
        projection is positive. A zero residual on a nonzero frame row
        allows exact recovery by omission. A row with frame mass zero
        is kept; the full residual and the constructed prediction
        change both vanish there. A realizable dataset can be
        recovered with a feature basis.

        The remaining frame directions lie in an open half-plane.
        Their mass-weighted doubled angles sum to zero, so the
        angular interval has width at least $pi/2$. For the two
        extremes let $m,n$ be their counts, $M,N$ their masses,
        $x,y>0$ their cosines with the response, and $cle0$ the
        cosine of the separation. Omit the largest row in a candidate
        group and denote its retained partner mass by $P$. The
        projected-indicator construction gives score
        $E=kappa x^2$, with $kappa=P/(1-P)$.

        The smaller endpoint score is realizable with positive
        weights. In fact the frame determinant gives
        $MNc^2le(1-M)(1-N)$, hence
        $kappa_mkappa_nc^2<1$ for repeated extremes. A negative
        or zero fitted residual at the opposite endpoint would
        imply that its score is strictly smaller. Positivity
        there and at the chosen endpoint gives the correct signs
        for every intermediate direction, allowing the weighted
        normal equations to hold. A singleton gives score zero
        directly.

        Since $x^2+y^2-2cxy=1-c^2$, the smaller score is at most

        $$rac{1-c^2}{1/kappa_m+1/kappa_n
                         -2c/sqrt{kappa_mkappa_n}}
        lerac{1}{1/kappa_m+1/kappa_n}.$$

        Without a leverage restriction, $kappa_mle m-1$ and
        $kappa_nle n-1$. The last expression is maximized by
        using all available rows in two groups as balanced as
        possible. For $d+2=2k$ this gives excess $(k-1)/2=d/4$.
        For $d+2=2k+1$ it gives $k(k-1)/(2k-1)$.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Optimize the odd-dimensional case below its threshold

        Write $d+2=2k+1$. Below $mu_*$ we have
        $1/(k+1)<Lle2/(2k+1)$, so each group contains at most
        $k$ rows. If the extremes do not both contain $k$,
        at least two rows are outside them and $M+Nle2-2L$.
        Each group has $1/kappage k/((k-1)M)-1$ with its own
        mass $M$. The harmonic score bound is therefore at most
        $(k-1)/4$, which is at most the equal-leverage excess
        $(k-1)(2k-1)/(6k)$.

        With two groups of size $k$, their deficits are
        $a=1-M$, $b=1-N$, and the singleton mass is $S=a+b$.
        Put $p=ab$. The remaining rank-one frame contribution
        gives $c^2=p/(MN)$. Substituting the group weights in the
        first score bound yields excess at most

        $$rac{(k-1)(1-S)}
        {2+(k-2)S-2(k-1)p+2sqrt{p(1+(k-1)S+(k-1)^2p)}}.$$

        The denominator increases in $S$ and $p$: the
        $p$-dependent difference of the radical and $(k-1)p$
        can be rationalized as
        $(1+(k-1)S)/(sqrt{(1+(k-1)S)/p+(k-1)^2}+(k-1))$.
        It is zero at $p=0$ by continuity. Since both deficits
        are at most $A=1-kL$ and $Sge Lge A$, their product at
        fixed $S$ is at least $A(S-A)$. The upper bound is
        therefore maximized at $S=L$ and $p=A(L-A)$.
        This yields the opening formula. At equal leverage it
        gives the known odd-dimensional excess; the formula
        only increases as $L$ decreases in this interval.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Match the constructions at every cap

        To attain the odd curve below its threshold, take two
        groups of size $k$, with masses $kL$ and $2-(k+1)L$,
        and a singleton of mass $L$. All rows in a group have
        equal mass. The mass-weighted doubled angles close a
        nondegenerate triangle. Place the singleton between the
        two group directions, and choose the response with
        positive projections that equalize the two scores.
        Omitting a group row forces its retained partners to fit
        exactly, giving the corresponding score as a lower bound.
        Omitting the singleton forces one whole group to have
        nonpositive fitted residuals, costing at least that
        group's partner score.

        For even $d$, use balanced orthogonal groups with equal
        per-row leverage. For odd $d$ at and above its threshold,
        use orthogonal groups of sizes $k+1$ and $k$ with equal
        mass within each group. The minimum frame-row mass is
        $1/(k+1)$ and the response can equalize the two omission
        scores. These examples match the unrestricted upper bounds.

        Smaller full-rank supports are limits of full-budget
        supports. As in Test 11, a large generic label translation
        excludes rank-deficient improvements. The translation
        preserves the residual and all leverage scores.
        """
    )
    return


@app.cell
def _(Fraction, np):
    def threshold(dimension):
        k = (dimension + 1) // 2
        return 1 + Fraction(1, (k + 1) * (2 * k - 1))

    def parity_curve(dimension, cap):
        if dimension % 2 == 0:
            return float(1 + Fraction(dimension, 4))
        k = (dimension + 1) // 2
        if cap >= threshold(dimension):
            return float(1 + Fraction(k * (k - 1), 2 * k - 1))
        minimum = float(1 - cap * Fraction(dimension, dimension + 2))
        product = (1 - k * minimum) * ((k + 1) * minimum - 1)
        denominator = (
            2 + (k - 2) * minimum - 2 * (k - 1) * product
            + 2 * np.sqrt(product * (1 + (k - 1) * minimum + (k - 1) ** 2 * product))
        )
        return 1 + (k - 1) * (1 - minimum) / denominator

    for _k in range(2, 101):
        _d = 2 * _k - 1
        _minimum = Fraction(1, _k + 1)
        assert 1 - threshold(_d) * Fraction(_d, _d + 2) == _minimum
        _left = 1 + (_k - 1) * (1 - _minimum) / (2 + (_k - 2) * _minimum)
        _right = 1 + Fraction(_k * (_k - 1), 2 * _k - 1)
        assert _left == 1 + Fraction(_k - 1, 3)
        assert _right - _left == Fraction(_k**2 - 1, 3 * (2 * _k - 1))
        np.testing.assert_allclose(
            parity_curve(_d, Fraction(1)),
            1 + float(Fraction(_d * (_d - 1), 6 * (_d + 1))),
            atol=1e-10,
            rtol=0,
        )

    return parity_curve, threshold


@app.cell
def _(Fraction, np, threshold):
    def sharp_frame(dimension, cap):
        row_count = dimension + 2
        k = row_count // 2
        if dimension % 2 == 0:
            counts = (k, k)
        elif cap >= threshold(dimension):
            counts = (k + 1, k)
        else:
            counts = (k, k)
            minimum = float(1 - cap * Fraction(dimension, row_count))
            first_mass = k * minimum
            second_mass = 2 - (k + 1) * minimum
            projection = (second_mass**2 - first_mass**2 - minimum**2) / (2 * minimum)
            vertical = np.sqrt(max(0, first_mass**2 - projection**2))
            angles = np.array(
                [np.arctan2(vertical, projection), np.arctan2(-vertical, -minimum - projection)]
            ) / 2
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            frame = np.stack(
                [np.sqrt(first_mass / k) * directions[0]] * k
                + [np.sqrt(second_mass / k) * directions[1]] * k
                + [np.array([np.sqrt(minimum), 0.0])]
            )
            return frame, counts
        frame = np.array([[1 / np.sqrt(counts[0]), 0]] * counts[0] + [[0, 1 / np.sqrt(counts[1])]] * counts[1])
        return frame, counts

    cases = []
    for _d in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15):
        if _d % 2 == 0:
            _caps = [Fraction(1), Fraction(101, 100), Fraction(21, 20), Fraction(11, 10), Fraction(3, 2)]
        else:
            _start = Fraction(1)
            _width = threshold(_d) - _start
            _caps = [_start + progress * _width for progress in (
                Fraction(0), Fraction(1, 4), Fraction(3, 4), Fraction(99, 100), Fraction(1)
            )]
        cases.extend((_d, cap, *sharp_frame(_d, cap)) for cap in _caps)
    assert len(cases) == 60
    return (cases,)


@app.cell
def _(np):
    def construct_selection(frame, features, direction):
        row_count = len(frame)
        perpendicular = np.array([-direction[1], direction[0]])
        residual = frame @ direction
        lengths = np.sum(frame**2, axis=1)
        zeros = np.flatnonzero(np.abs(residual) < 1e-11)
        if zeros.size:
            weights = np.ones(row_count)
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
        indicator = np.zeros(row_count)
        indicator[partners] = signs[partners] * np.sqrt(lengths[partners])
        change = (cosine / (1 - mass)) * (features @ (features.T @ indicator))
        outside = np.ones(row_count, dtype=bool)
        outside[group] = False
        fitted = (residual - change) * signs
        assert np.max(np.abs(fitted[partners]), initial=0) < 1e-8
        assert np.all(fitted[outside] > 0)
        weights = np.ones(row_count)
        weights[omitted] = 0
        weights[outside] = (
            np.sqrt(lengths[outside])
            * np.sin(side * (angles[outside] - angles[omitted]))
            / fitted[outside]
        )
        weights /= weights.sum()
        assert np.all(weights[np.arange(row_count) != omitted] > 0)
        assert np.linalg.norm(features.T @ (weights * (residual - change))) < 1e-8
        np.testing.assert_allclose(float(change @ change), score, rtol=0, atol=1e-8)
        return weights, 1 + score

    return (construct_selection,)



@app.cell
def _(cases, construct_selection, np, parity_curve, threshold, Fraction):
    results = []
    for _dimension, _cap, _frame, _counts in cases:
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        _features = np.linalg.qr(_frame, mode="complete")[0][:, 2:]
        _masses = np.sum(_frame**2, axis=1)
        _max_leverage = float(np.max(np.sum(_features**2, axis=1)))
        assert _max_leverage <= float(_cap * Fraction(_dimension, _dimension + 2)) + 1e-9
        _row_a, _row_b = 0, _counts[0]
        _group_a = _masses[:_row_b]
        _group_b = _masses[_row_b : _row_b + _counts[1]]
        _partner_masses = np.array(
            [_group_a.sum() - _group_a.max(), _group_b.sum() - _group_b.max()]
        )
        _factors = _partner_masses / (1 - _partner_masses)
        _directions = _frame[[_row_a, _row_b]] / np.sqrt(_masses[[_row_a, _row_b], None])
        _balanced = np.linalg.solve(np.sqrt(_factors)[:, None] * _directions, np.ones(2))
        _balanced /= np.linalg.norm(_balanced)
        _projections = _directions @ _balanced
        _group_lower = 1 + _factors * _projections**2
        _target = parity_curve(_dimension, _cap)
        np.testing.assert_allclose(_group_lower, _target, atol=1e-8, rtol=0)
        if len(_frame) > sum(_counts):
            _full_masses = np.array([_group_a.sum(), _group_b.sum()])
            _singleton_floor = 1 + min(_full_masses / (1 - _full_masses) * _projections**2)
            assert _singleton_floor >= _target

        _grid = np.linspace(0, np.pi, 180, endpoint=False)
        _directions_to_check = np.vstack(
            [_balanced, np.column_stack((np.cos(_grid), np.sin(_grid)))]
        )
        _largest_gap = 0
        for _index, _direction in enumerate(_directions_to_check):
            _weights, _score = construct_selection(_frame, _features, _direction)
            _residual = _frame @ _direction
            _root = np.sqrt(_weights / _weights.sum())
            _fit = np.linalg.lstsq(_features * _root[:, None], _residual * _root, rcond=None)[0]
            _actual = float(np.linalg.norm(_residual - _features @ _fit) ** 2)
            assert _score <= _target + 1e-8
            _largest_gap = max(_largest_gap, abs(_actual - _score))
            if _index == 0:
                _witness = _actual
                np.testing.assert_allclose(_witness, _target, atol=1e-8, rtol=0)
        assert _largest_gap < 1e-7
        results.append(
            {
                "dimension": _dimension,
                "mu": str(_cap),
                "threshold_if_odd": str(threshold(_dimension)) if _dimension % 2 else "",
                "sharp_formula_ratio": _target,
                "matching_lower_bound": float(min(_group_lower)),
                "attained_ratio": _witness,
                "response_checks": len(_directions_to_check),
                "max_direct_fit_gap": _largest_gap,
            }
        )
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _table = [row for row in results if row["dimension"] in (5, 7)]
    _gap = max(row["max_direct_fit_gap"] for row in results)
    _checks = sum(row["response_checks"] for row in results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification passed

                - **Dimension-and-cap cases** · {len(results)}.
                - **Direct weighted fits checked** · {_checks:,}.
                - **Largest direct-fit discrepancy** · {_gap:.2e}.

                The even case is flat in the leverage cap. In the odd
                case the first cap allowing one more row in the same
                direction is exactly where the worst-case ratio jumps.
                """
            ),
            mo.ui.table(_table, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_15_general_leverage_law_results.csv",
                mimetype="text/csv",
                label="Download all 60 dimension-and-cap checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
