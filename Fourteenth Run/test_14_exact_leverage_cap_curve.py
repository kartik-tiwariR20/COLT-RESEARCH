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
        # Test 14 · The exact five-feature leverage-cap curve

        Test 13 proved the worst-case ratio jumps at normalized cap
        $mu=1.05$. This notebook derives the exact ratio below the
        threshold and the exact jump size. We keep five features,
        seven available rows, and a six-row budget.

        Put $L=1-5mu/7$ and $p=(1-3L)(4L-1)$. For
        $1lemu<21/20$, the sharp ratio is

        $$1+rac{1-L}{1+L/2-2p+sqrt{p(1+2L+4p)}}.$$

        At the endpoint the sharp ratio is $11/5$. The proof covers
        the whole interval. A CPU-only run checks optimal weighted
        fits and matching lower bounds at 60 cap values.
        """
    )
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction
    from itertools import combinations

    import numpy as np

    return Fraction, combinations, csv, io, np


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. Bound the best extreme-omission score

        Set $L=1-5mu/7$, the minimum squared residual-frame row length.
        For $1lemu<21/20$ we have $1/4<Lle2/7$. By Test 13, zero
        residuals and singleton extremes give exact recovery. Otherwise
        each extreme is a pair or a triple.

        Let the two extreme directions have multiplicities $m,n$ and
        total residual masses $M,N$. Write $c$ for the cosine of their
        separation. The angle interval has width at least $pi/2$, so
        $cle0$. For a given unit residual direction let $x,y>0$ be
        its projections on the two extremes. Then
        $x^2+y^2-2cxy=1-c^2$.

        The selector of Test 13 can attain the smaller endpoint score
        $min(kappa_m x^2,kappa_n y^2)$. It omits the largest row in
        each candidate group, so
        $kappa_mle (m-1)M/(m-(m-1)M)$ and similarly for $n$.
        Since $cle0$, the squared projection identity bounds the
        smaller score by

        $$rac{1-c^2}{1/kappa_m+1/kappa_n
                         -2c/sqrt{kappa_mkappa_n}}.$$

        Two pairs give an excess of at most $1/2$, because each
        coefficient $kappa$ is at most 1. A pair of mass $M$ and
        triple of mass $N$ have $M+Nle2-2L<3/2$, since two other
        rows each carry at least $L$. Their reciprocal score sum is
        at least $2/M+(3/2)/N-2>2$ by Cauchy–Schwarz. This case
        also gives excess at most $1/2$. Only two triples can be
        sharp.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Optimize the two-triple case

        The remaining singleton has mass $S=2-M-N$. Let
        $a=1-M$, $b=1-N$, and $p=ab$. The frame identity after
        subtracting the two triples leaves a rank-one contribution.
        Taking its determinant gives $c^2=ab/(MN)$.

        Substitute the group-score bounds and this identity in the
        previous expression. The resulting excess upper bound is

        $$rac{1-S}{1+S/2-2p+sqrt{p(1+2S+4p)}}.$$

        For fixed $S$, the denominator increases with $p$: its
        $p$-dependent term equals
        $(1+2S)/(sqrt{(1+2S)/p+4}+2)$ for $p>0$, with value zero
        at $p=0$. For fixed $p$, the denominator also increases with
        $S$. The numerator decreases with $S$.

        Here $Sge L$, $a+b=S$, and each deficit is at most
        $A=1-3L$ since each triple contains three rows of mass at
        least $L$. Since $Sge Lge A$, the smallest possible product
        at fixed $S$ is $A(S-A)$. Therefore the upper bound is
        maximized at $S=L$, $a=A$, $b=L-A$. This gives the formula
        in the opening cell with $p=(1-3L)(4L-1)$. It is at least
        $5/9$ in excess: both $L$ and $p$ are largest at $L=2/7$,
        where the expression gives $5/9$.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Attain the formula and compute the jump

        The family from Test 12 has triple masses $M=3L$ and
        $N=2-4L$, with singleton mass $S=L$. Give all rows within
        a triple equal length. The three residual directions form
        a nondegenerate mass-weighted doubled-angle triangle for
        $1/4<Lle2/7$. Choose the underlying angles so the
        singleton lies between the two triple directions, whose
        separation is between $pi/2$ and $pi$.

        Choose the unit response direction with positive projections
        on both triples and $sqrt{kappa_m}x=sqrt{kappa_n}y$.
        It also has positive projection on the singleton, since that
        direction lies in the cone of the triples. The two omission
        scores agree. The projected-partner lower bound from Test 13
        forces either triple omission to pay its score. Omitting
        the singleton instead forces one entire triple to have
        nonpositive fitted residuals, which costs at least that
        triple's score. Smaller full-rank supports are covered by
        padding, and a sufficiently large label translation
        excludes rank-deficient fits. Thus this example attains the
        upper bound at every cap below the endpoint.

        At $L=2/7$ the formula gives $14/9$. As $Ldownarrow1/4$,
        $p	o0$ and the ratio tends to $1+(3/4)/(9/8)=5/3$.
        At $mu=21/20$ the known two-block example attains $11/5$,
        matching the unrestricted upper bound of Liu and Wang (2026,
        Theorem 2). The jump is therefore **$11/5-5/3=8/15$**.

        [Liu and Wang, Theorem 2](https://arxiv.org/html/2610.00101)
        """
    )
    return


@app.cell
def _(np):
    def unit(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    frames = []
    for _index, _blend in enumerate(np.linspace(0, 1, 60)):
        _mass_a = (1 - _blend) * (6 / 7) + _blend * (3 / 4)
        _mass_b = (1 - _blend) * (6 / 7) + _blend
        _mass_c = (1 - _blend) * (2 / 7) + _blend * (1 / 4)
        # Three mass-weighted doubled-angle directions must sum to zero.
        # Place the singleton at angle zero and solve the closing triangle.
        _projection = (_mass_b**2 - _mass_a**2 - _mass_c**2) / (2 * _mass_c)
        _side = np.sqrt(max(0.0, _mass_a**2 - _projection**2))
        if _index == 59:
            _side = 0.0
        _doubled_a = np.arctan2(_side, _projection)
        _doubled_b = np.arctan2(-_side, -_mass_c - _projection)
        _frame = np.stack(
            [np.sqrt(_mass_a / 3) * unit(_doubled_a / 2)] * 3
            + [np.sqrt(_mass_b / 3) * unit(_doubled_b / 2)] * 3
            + [np.sqrt(_mass_c) * unit(0)]
        )
        _mu = 1 + _blend / 20
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(
            np.max(1 - np.sum(_frame**2, axis=1)), _mu * (5 / 7), atol=1e-9
        )
        frames.append((_index, float(_mu), _frame))
    return (frames,)

@app.cell
def _(combinations, np):
    rank_tolerance = 1e-9

    def prepare_frame(frame):
        np.testing.assert_allclose(frame.T @ frame, np.eye(2), atol=rank_tolerance)
        features = np.linalg.qr(frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(np.sum(features**2, axis=1), 1 - np.sum(frame**2, axis=1), atol=rank_tolerance)
        support_models = []

        for omitted in range(7):
            kept = np.delete(np.arange(7), omitted)
            left, singular, _ = np.linalg.svd(features[kept], full_matrices=True)
            assert np.count_nonzero(singular > rank_tolerance) == 5
            kernel = left[:, -1]
            drops = np.flatnonzero(np.abs(kernel) > rank_tolerance)
            bases = [np.delete(kept, drop) for drop in drops]
            maps = np.stack(
                [features @ np.linalg.solve(features[basis], frame[basis]) for basis in bases]
            )

            # All interpolation maps agree along the omitted residual row direction.
            anchor = frame[omitted] / np.linalg.norm(frame[omitted])
            transverse = np.array([-anchor[1], anchor[0]])
            common = maps[0] @ anchor
            np.testing.assert_allclose(
                maps @ anchor, np.broadcast_to(common, (len(maps), 7)), atol=1e-8
            )
            spread = maps @ transverse
            faces = []
            for size in range(1, len(maps) + 1):
                for face in combinations(range(len(maps)), size):
                    indices = list(face)
                    first = spread[indices[0]]
                    differences = (spread[indices[1:]] - first).T
                    inverse = np.linalg.pinv(differences) if size > 1 else None
                    faces.append((indices, first, differences, inverse))
            support_models.append((omitted, kept, kernel, drops, anchor, transverse, common, spread, faces))

        return features, support_models

    return prepare_frame, rank_tolerance


@app.cell
def _(np):
    def evaluate_grid(support_models, angles_degrees):
        radians = np.deg2rad(angles_degrees)
        directions = np.column_stack((np.cos(radians), np.sin(radians)))
        support_upper = []
        support_lower = []
        support_coefficients = []

        for _, _, _, _, anchor, transverse, common, spread, faces in support_models:
            along = directions @ anchor
            across = directions @ transverse
            safe_across = np.where(np.abs(across) > 1e-12, across, np.inf)
            shared = along[:, None] * common
            values = np.full(len(directions), np.inf)
            coefficients = np.zeros((len(directions), len(spread)))

            for indices, first, differences, inverse in faces:
                origin = shared + across[:, None] * first
                if inverse is None:
                    face_weights = np.ones((len(directions), 1))
                else:
                    tail = (-origin @ inverse.T) / safe_across[:, None]
                    face_weights = np.column_stack((1 - tail.sum(axis=1), tail))
                feasible = np.all(face_weights >= -1e-9, axis=1)
                weights = np.maximum(face_weights, 0)
                weights /= weights.sum(axis=1, keepdims=True)
                prediction = shared + across[:, None] * (weights @ spread[indices])
                candidate_values = np.sum(prediction**2, axis=1)
                improved = feasible & (candidate_values < values)
                values[improved] = candidate_values[improved]
                coefficients[improved] = 0
                coefficients[np.ix_(improved, indices)] = weights[improved]

            prediction = shared + across[:, None] * (coefficients @ spread)
            gradient = 2 * across[:, None] * (prediction @ spread.T)
            gaps = np.maximum(0, np.sum(gradient * coefficients, axis=1) - gradient.min(axis=1))
            support_upper.append(1 + values)
            support_lower.append(1 + np.maximum(0, values - gaps))
            support_coefficients.append(coefficients)

        upper = np.stack(support_upper)
        lower = np.stack(support_lower)
        return upper, lower, support_coefficients

    return (evaluate_grid,)


@app.cell
def _(combinations, np, rank_tolerance):
    def make_label_shift(features):
        # A minimum-norm fit lies in the retained feature row span.
        null_spaces = []
        for size in range(1, 7):
            for indices in combinations(range(7), size):
                _, singular, right = np.linalg.svd(features[list(indices)], full_matrices=True)
                rank = np.count_nonzero(singular > rank_tolerance)
                if rank < 5:
                    null_spaces.append(right[rank:])

        directions = np.random.default_rng(202604).normal(size=(64, 5))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances = np.min(
            [np.linalg.norm(directions @ null.T, axis=1) for null in null_spaces],
            axis=0,
        )
        index = int(np.argmax(distances))
        assert distances[index] > rank_tolerance
        shift = 2 * directions[index] / distances[index]
        floor = 1 + min(float(np.linalg.norm(null @ shift) ** 2) for null in null_spaces)
        return shift, floor

    return (make_label_shift,)


@app.cell
def _(Fraction, np):
    def sharp_cap_ratio(mu):
        if mu >= 1.05:
            return 11 / 5
        minimum_mass = 1 - 5 * mu / 7
        product = (1 - 3 * minimum_mass) * (4 * minimum_mass - 1)
        denominator = (
            1 + minimum_mass / 2 - 2 * product
            + np.sqrt(product * (1 + 2 * minimum_mass + 4 * product))
        )
        return 1 + (1 - minimum_mass) / denominator

    _equal_mass = Fraction(2, 7)
    _product = (1 - 3 * _equal_mass) * (4 * _equal_mass - 1)
    _radicand = _product * (1 + 2 * _equal_mass + 4 * _product)
    assert _radicand == Fraction(9, 49) ** 2
    _denominator = 1 + _equal_mass / 2 - 2 * _product + Fraction(9, 49)
    assert 1 + (1 - _equal_mass) / _denominator == Fraction(14, 9)
    left_limit = 1 + (1 - Fraction(1, 4)) / (1 + Fraction(1, 8))
    jump_size = Fraction(11, 5) - left_limit
    assert left_limit == Fraction(5, 3)
    assert jump_size == Fraction(8, 15)
    return jump_size, left_limit, sharp_cap_ratio


@app.cell
def _(evaluate_grid, frames, make_label_shift, np, prepare_frame, sharp_cap_ratio):
    results = []
    for _index, _mu, _frame in frames:
        _features, _models = prepare_frame(_frame)
        _shift, _rank_floor = make_label_shift(_features)
        _row_masses = np.sum(_frame**2, axis=1)

        if _index == 59:
            # The singleton has merged into the first group.
            _first_mass = _row_masses[[0, 1, 2, 6]].sum()
            _second_mass = _row_masses[3:6].sum()
            _partner_masses = np.array([3 * _first_mass / 4, 2 * _second_mass / 3])
        else:
            _first_mass = _row_masses[:3].sum()
            _second_mass = _row_masses[3:6].sum()
            _partner_masses = 2 * np.array([_first_mass, _second_mass]) / 3

        _unit_rows = _frame[[0, 3]] / np.linalg.norm(_frame[[0, 3]], axis=1, keepdims=True)
        _score_factors = _partner_masses / (1 - _partner_masses)
        _direction = np.linalg.solve(np.sqrt(_score_factors)[:, None] * _unit_rows, np.ones(2))
        _direction /= np.linalg.norm(_direction)
        _balanced_angle = np.rad2deg(np.arctan2(_direction[1], _direction[0]))
        _upper, _lower, _coefficients = evaluate_grid(_models, np.array([_balanced_angle]))
        _winner = int(np.argmin(_upper[:, 0]))
        _lower_bound = min(float(_lower[:, 0].min()), _rank_floor)
        _target = sharp_cap_ratio(_mu)

        _, _kept, _kernel, _drops, *_ = _models[_winner]
        _interior = np.maximum(_coefficients[_winner][0], 1e-10)
        _interior /= _interior.sum()
        _weights = np.ones(6)
        _weights[_drops] = _kernel[_drops] ** 2 / _interior
        _roots = np.sqrt(_weights / _weights.sum())
        _residual = _frame @ _direction
        _labels = _features @ _shift + _residual
        _fit = np.linalg.lstsq(
            _features[_kept] * _roots[:, None], _labels[_kept] * _roots, rcond=None
        )[0]
        _error = _labels - _features @ _fit
        _direct = float(_error @ _error) / float(_residual @ _residual)
        np.testing.assert_allclose(
            [_lower_bound, _upper[_winner, 0], _direct], _target, atol=1e-7, rtol=0
        )
        results.append(
            {
                "cap_index": _index,
                "mu": _mu,
                "formula_ratio": _target,
                "all_support_numerical_lower_bound": _lower_bound,
                "direct_weighted_fit_ratio": _direct,
                "balanced_angle_degrees": _balanced_angle % 180,
                "winning_omitted_row": _winner + 1,
            }
        )
    return (results,)


@app.cell
def _(csv, io, jump_size, left_limit, mo, results):
    _error = max(abs(row["direct_weighted_fit_ratio"] - row["formula_ratio"]) for row in results)
    _lower_error = max(abs(row["all_support_numerical_lower_bound"] - row["formula_ratio"]) for row in results)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification passed

                - **Cap values checked** · {len(results)}.
                - **Equal-leverage ratio** · **14/9**.
                - **Left limit at 1.05** · **{left_limit}**.
                - **Ratio at 1.05** · **11/5**.
                - **Exact jump** · **{jump_size}**.
                - **Largest direct-fit / support-bound differences from the formula**
                  · {_error:.2e} / {_lower_error:.2e}.

                The checks verify the matching examples and weights.
                The upper-bound argument applies to every admissible
                dataset, including caps between the samples.
                """
            ),
            mo.ui.table([results[index] for index in (0, 10, 20, 30, 40, 50, 58, 59)], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_14_exact_leverage_curve_results.csv",
                mimetype="text/csv",
                label="Download the 60 cap checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
