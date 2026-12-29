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
        # Test 16 · Which datasets can attain the sharp bound?

        Test 15 gives the sharp constant for each dimension and leverage
        cap. This run traces equality through its proof and checks what
        breaks equality when we deliberately change an extremal example.

        We use **10 dimension-and-cap profiles** with **six variants each**.
        The sharp controls attain the theorem's bound. Perturbing the
        response, redistributing mass, or separating repeated directions
        makes the constructed ratio strictly smaller in these checks.
        A separate test keeps the sharp frame and residual but centers
        the full-data coefficient, allowing a rank-deficient exact fit.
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
        ## 1. Necessary conditions for equality

        We work in the planar residual frame. Group directions up to
        sign, then orient them toward the full-data residual so all
        projections are positive. Zero residuals on deletable rows and
        singleton extremes give an exact fit, so they cannot be sharp
        when the worst-case ratio exceeds 1.

        **Even dimensions and odd dimensions at or above the threshold.**
        In Test 15 the smaller endpoint score is bounded by the harmonic
        combination of the two endpoint coefficients. Equality in
        the counting bound requires all $d+2$ rows in the two
        groups, with sizes as balanced as possible. Equality in the
        coefficient bound requires each group to have mass 1 and
        equal row masses within the group. The frame identity then
        makes their directions orthogonal. Finally, the residual
        direction must equalize the two candidate excess scores.

        **Odd dimensions below the threshold.** Here the sharp cases
        need two extreme groups of size $k=(d+1)/2$, because the
        other multiplicity patterns have a strictly smaller bound.
        The singleton must carry the minimum mass $L$. Of the two
        group deficits, one must equal $1-kL$ and the other
        $(k+1)L-1$ to minimize their product. The group masses are
        therefore $kL$ and $2-(k+1)L$. Within each group the row
        masses must be equal: otherwise omitting its largest row
        strictly reduces the corresponding upper-bound coefficient.
        The frame identity fixes the three directions up to rotation,
        reflection, and row signs. The response again must balance
        the two scores.

        These are necessary conditions on the feature frame and
        residual. They can be realized at the sharp ratio after the
        generic label translation used in the lower-bound proof.
        The conditions alone do not rule out a rank-deficient fit.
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

    return (sharp_frame,)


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
def _(mo):
    mo.md(
        r"""
        ## 2. Perturb one ingredient at a time

        We keep the cap fixed within each profile.

        - **Sharp control.** Use the prescribed masses, directions,
          and balanced residual.
        - **Response tilt.** Rotate the residual by two degrees
          without changing the feature frame.
        - **Row-mass redistribution.** Move mass between two parallel
          rows without changing the group mass or frame operator.
        - **Direction split.** Move a row away from its repeated
          direction while preserving the leverage cap.
        - **Additional geometric perturbation.** Below the odd
          threshold, increase the singleton mass and compensate in
          one repeated group. On the plateau, split the
          other extreme group instead.
        - **Centered labels.** Keep the sharp geometry and residual
          but set the full-data coefficient to zero. Retaining a
          full extreme group, with the singleton if present, then
          permits a rank-deficient exact fit.

        The comparisons use constructed weighted fits. A fit that
        beats the sharp constant is enough to certify that its
        perturbed instance does not attain that constant.
        """
    )
    return


@app.cell
def _(Fraction, np, parity_curve, sharp_frame, threshold):
    def rotate(vector, angle):
        cosine, sine = np.cos(angle), np.sin(angle)
        return np.array([cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]])

    def close_groups(first, second, fixed):
        total = np.sum(fixed, axis=0)
        length = np.linalg.norm(total)
        if not abs(first - second) < length < first + second:
            return None
        axis = total / length
        deviation = (second**2 - first**2 - length**2) / (2 * length)
        normal = np.array([-axis[1], axis[0]])
        left = deviation * axis + np.sqrt(first**2 - deviation**2) * normal
        return left / first, (-total - left) / second

    def doubled(vector):
        x, y = vector / np.linalg.norm(vector)
        return np.array([x**2 - y**2, 2 * x * y])

    def pack(groups):
        return np.stack(
            [
                np.sqrt(mass / count)
                * np.array([np.cos(angle), np.sin(angle)])
                for direction, mass, count in groups
                for angle in [np.arctan2(direction[1], direction[0]) / 2]
                for _ in range(count)
            ]
        )

    def balance(frame, counts):
        first, second = counts
        masses = np.sum(frame**2, axis=1)
        partners = np.array(
            [
                masses[:first].sum() - masses[:first].max(),
                masses[first:first + second].sum() - masses[first:first + second].max(),
            ]
        )
        rows = frame[[0, first]] / np.sqrt(masses[[0, first], None])
        direction = np.linalg.solve(np.sqrt(partners / (1 - partners))[:, None] * rows, np.ones(2))
        return direction / np.linalg.norm(direction)

    profiles = [(d, Fraction(21, 20), "even plateau") for d in (4, 6, 8, 10)]
    profiles += [
        (d, 1 + (threshold(d) - 1) / 2, "odd below threshold")
        for d in (5, 7, 9)
    ]
    profiles += [
        (d, threshold(d) + Fraction(1, 50), "odd plateau")
        for d in (5, 7, 9)
    ]
    cases = []
    for _dimension, _cap, _regime in profiles:
        _control, _counts = sharp_frame(_dimension, _cap)
        _first, _second = _counts
        _minimum = float(1 - _cap * Fraction(_dimension, _dimension + 2))
        _target = parity_curve(_dimension, _cap)
        _u = balance(_control, _counts)
        _below = _regime == "odd below threshold"
        _cases = [("sharp control", _control, _u)]
        _cases.append(("response tilt", _control, rotate(_u, np.deg2rad(2))))

        _changed = _control.copy()
        _masses = np.sum(_control**2, axis=1)
        _delta = (_masses[_first] - _minimum) / 3
        assert _delta > 0
        for _offset, _variation in ((0, _delta), (1, -_delta)):
            _index = _first + _offset
            _changed[_index] *= np.sqrt(1 + _variation / _masses[_index])
        _cases.append(("within-group mass change", _changed, balance(_changed, _counts)))

        if _below:
            _mass_a = float(_masses[:_first].sum())
            _mass_b = float(_masses[_first:_first + _second].sum())
            _mass_c = float(_masses[-1])
            _detached_mass = float(_masses[_first])
            _axis = doubled(_control[-1])
            _direction_b = doubled(_control[_first])
            _angle = np.deg2rad(0.8)
            while True:
                _detached = rotate(_direction_b, _angle)
                _ends = close_groups(_mass_a, _mass_b - _detached_mass, [
                    _mass_c * _axis, _detached_mass * _detached
                ])
                if _ends is not None:
                    break
                _angle /= 2
            _split = pack([
                (_ends[0], _mass_a, _first),
                (_ends[1], _mass_b - _detached_mass, _second - 1),
                (_detached, _detached_mass, 1),
                (_axis, _mass_c, 1),
            ])
            _delta = (_mass_b - _second * _minimum) / 3
            _larger_c = _mass_c + _delta
            _smaller_b = _mass_b - _delta
            _ends = close_groups(_mass_a, _smaller_b, [_larger_c * _axis])
            assert _ends is not None
            _second_variant = pack([
                (_ends[0], _mass_a, _first), (_ends[1], _smaller_b, _second), (_axis, _larger_c, 1)
            ])
            _second_name = "higher singleton mass"
        else:
            _variants = []
            for _index in (0, _first):
                _angle = np.deg2rad(2)
                while True:
                    _raw = _control.copy()
                    _raw[_index] = rotate(_raw[_index], _angle)
                    _eig, _basis = np.linalg.eigh(_raw.T @ _raw)
                    _candidate = _raw @ ((_basis / np.sqrt(_eig)) @ _basis.T)
                    if np.min(np.sum(_candidate**2, axis=1)) >= _minimum:
                        break
                    _angle /= 2
                _variants.append(_candidate)
            _split, _second_variant = _variants
            _second_name = "split opposite group"
        _cases.append(("split repeated direction", _split, _u))
        _cases.append((_second_name, _second_variant, _u if not _below else balance(_second_variant, _counts)))
        _cases.append(("centered labels", _control, _u))
        cases.extend(
            (_dimension, _cap, _regime, _name, _frame, _direction, _counts, _target)
            for _name, _frame, _direction in _cases
        )
    assert len(cases) == 60
    return (cases,)


@app.cell
def _(cases, construct_selection, Fraction, np):
    results = []
    for _dimension, _cap, _regime, _name, _frame, _u, _counts, _target in cases:
        _features = np.linalg.qr(_frame, mode="complete")[0][:, 2:]
        np.testing.assert_allclose(_frame.T @ _frame, np.eye(2), atol=1e-9)
        _max_leverage = float(np.max(np.sum(_features**2, axis=1)))
        assert _max_leverage <= float(_cap * Fraction(_dimension, len(_frame))) + 1e-9
        _residual = _frame @ _u
        if _name == "centered labels":
            _first = _counts[0]
            _anchor = _frame[0] / np.linalg.norm(_frame[0])
            _normal = np.array([-_anchor[1], _anchor[0]])
            _weights = np.zeros(len(_frame))
            _weights[_first:] = np.abs(_frame[_first:] @ _normal) / _residual[_first:]
            _weights /= _weights.sum()
            _ratio = 1.0
            assert np.linalg.matrix_rank(_features[_weights > 0]) < _dimension
        else:
            _weights, _ratio = construct_selection(_frame, _features, _u)
        _root = np.sqrt(_weights / _weights.sum())
        _fit = np.linalg.lstsq(_features * _root[:, None], _residual * _root, rcond=None)[0]
        _direct = float(np.linalg.norm(_residual - _features @ _fit) ** 2)
        np.testing.assert_allclose(_direct, _ratio, atol=1e-8, rtol=0)
        if _name == "sharp control":
            np.testing.assert_allclose(_ratio, _target, atol=1e-8, rtol=0)
        else:
            assert _ratio < _target - 1e-8
        if _name == "centered labels":
            np.testing.assert_allclose(_direct, 1, atol=1e-8, rtol=0)
        results.append(
            {
                "dimension": _dimension,
                "mu": str(_cap),
                "regime": _regime,
                "variant": _name,
                "sharp_ratio": _target,
                "constructed_ratio": _ratio,
                "gap_below_sharp_ratio": _target - _ratio,
                "weighted_fit_ratio": _direct,
                "support_size": int(np.count_nonzero(_weights)),
            }
        )
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _controls = [row for row in results if row["variant"] == "sharp control"]
    _centered = [row for row in results if row["variant"] == "centered labels"]
    _perturbed = [row for row in results if row["variant"] not in ("sharp control", "centered labels")]
    _gap = min(row["gap_below_sharp_ratio"] for row in _perturbed)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Verification passed

                - **Sharp controls matching the bound** · {len(_controls)}.
                - **Perturbed cases strictly below the bound** · {len(_perturbed)}.
                - **Smallest gap among the perturbed cases** · {_gap:.3e}.
                - **Centered-label cases that admit a rank-deficient exact fit** · {len(_centered)}.

                The equality argument identifies the necessary frame and
                response geometry. The centered-label checks show why
                controlling rank-deficient fits also matters in the
                attaining lower-bound construction.
                """
            ),
            mo.ui.table([row for row in results if row["dimension"] == 5], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_16_extremizer_rigidity_results.csv",
                mimetype="text/csv",
                label="Download all 60 rigidity checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
