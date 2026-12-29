# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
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
        # Test 11 · Independently audit the sharp examples

        Test 10 established the even–odd formula for $d+2$ equal-leverage
        rows and a budget of $d+1$. This run audits the matching hard
        examples in **60 dimensions, from 2 through 61**.

        We build the examples in rational coordinates, verify positive
        training weights that attain the claimed ratios, and check the
        lower bound for every type of support. The arithmetic uses Python
        fractions throughout. This checks the sharp examples independently
        of Test 10's floating-point selector. The universal upper-bound
        proof remains in Test 10.

        Run all cells on molab CPU. No data file or NumPy is needed.
        """
    )
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction

    return Fraction, csv, io


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. Describe the hard examples without trigonometry

        Let $N=d+2$ and $k=lfloor N/2
floor$. Start with two groups of
        $k$ rows. When $N$ is odd add one singleton. The full-data residual
        $r$ is positive and has unit norm.

        For even $N$, put $r_i^2=1/N$ on every row. For odd $N$, put
        $r_i^2=(2k-1)/(2kN)$ on each group row and $2/N$ on the singleton.
        Let $s_i$ be $+1$ in the first group, $-1$ in the second group,
        and $0$ on the singleton. The residual space in the original
        coordinates is spanned by $r$ and $(r_i s_i)_i$.

        In coordinates divided row by row by $r_i$, the residual space
        is spanned by $mathbf{1}$ and $s$. The inner product is
        $langle u,v
angle=sum_i r_i^2u_iv_i$. Projection onto its
        orthogonal complement uses only rational arithmetic.
        """
    )
    return


@app.cell
def _(Fraction):
    def build_example(dimension):
        row_count = dimension + 2
        group_size = row_count // 2
        odd = row_count % 2
        group_mass = (
            Fraction(2 * group_size - 1, 2 * group_size * row_count)
            if odd
            else Fraction(1, row_count)
        )
        masses = (group_mass,) * (2 * group_size)
        signs = (1,) * group_size + (-1,) * group_size
        if odd:
            masses += (Fraction(2, row_count),)
            signs += (0,)
        ones = (1,) * row_count

        def inner(left, right):
            return sum(mass * a * b for mass, a, b in zip(masses, left, right))

        sign_energy = inner(signs, signs)
        assert inner(ones, ones) == 1
        assert inner(ones, signs) == 0

        def project(vector):
            average = inner(ones, vector)
            slope = inner(signs, vector) / sign_energy
            return tuple(value - average - slope * sign for value, sign in zip(vector, signs))

        def indicator(indices):
            chosen = set(indices)
            return tuple(int(index in chosen) for index in range(row_count))

        diagonals = tuple(project(indicator((index,)))[index] for index in range(row_count))
        assert diagonals == (Fraction(dimension, row_count),) * row_count
        return group_size, group_mass, signs, inner, project, indicator

    return (build_example,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Match the lower bound on every full-rank support

        If a selection omits one member of a group, the weighted residual
        is zero at the omitted row. Since it must lie in the residual
        space and group rows are identical there, the other $k-1$
        members of that group must have fitted residual zero too.

        Let $g$ be the indicator of those retained partners. The
        Cauchy–Schwarz bound using its feature-space projection gives
        squared prediction change at least
        $langle g,g
angle^2/langle Pg,Pg
angle$. Symmetry gives the
        same result for either group and for every choice of omitted member.

        If we omit the odd-case singleton, the residual-space equation
        makes the weighted residuals on the groups have opposite signs,
        or vanish. At least one whole group must have fitted residuals
        at most zero. The same bound using the full group indicator gives
        excess at least $d/2$. A smaller full-rank support is covered by
        adding rows with weights that tend to zero.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. Audit rank-deficient supports without exponential enumeration

        For a selected set $S$, a prediction vector in the feature space
        is orthogonal to the selected row span exactly when it vanishes
        on $S$. In the rational coordinates, such vectors are supported
        on the omitted rows and orthogonal to $mathbf{1}$ and $s$.

        The maximal rank-deficient supports have two types of complement:

        - **Two rows from the same group.** Their contrast is a nonzero
          feature vector orthogonal to the selected span.
        - **One row from each of the three directions**, possible for odd
          $N$. The complement contains one row from each group and the
          singleton. A vector with entries $1,1,-2r_i^2/r_{
m single}^2$
          on those rows is a feature vector.

        These exhaust the maximal rank-deficient supports. Two omitted
        rows from distinct directions yield full rank. Any larger
        complement either contains a repeated pair or contains all three
        directions. We check the distance bound for every pair and
        triple above. A smaller selected span can only increase the
        distance.

        We translate the labels by a multiple of the feature projection
        of $(1,2,ldots,2k)$, with singleton coordinate zero when present.
        This preserves the full-data residual. Minimum-norm fits on
        deficient supports stay in their selected span, so that translation
        makes their loss exceed the target.
        """
    )
    return


@app.cell
def _(Fraction):
    def deficient_distance(group_size, group_mass, odd, singleton_mass):
        # Each same-group pair contributes a one-dimensional contrast.
        distances = [
            group_mass * (right - left) ** 2 / 2
            for start in (1, group_size + 1)
            for left in range(start, start + group_size)
            for right in range(left + 1, start + group_size)
        ]
        pair_count = len(distances)

        if odd:
            norm = 2 * group_mass + 4 * group_mass**2 / singleton_mass
            distances.extend(
                (group_mass * (first + second)) ** 2 / norm
                for first in range(1, group_size + 1)
                for second in range(group_size + 1, 2 * group_size + 1)
            )

        assert pair_count == group_size * (group_size - 1)
        assert len(distances) == pair_count + int(bool(odd)) * group_size**2
        minimum = min(distances)
        assert minimum == group_mass * Fraction(1, 2)
        return minimum, len(distances)

    return (deficient_distance,)


@app.cell
def _(Fraction, build_example, deficient_distance):
    def audit_dimension(dimension):
        row_count = dimension + 2
        odd = row_count % 2
        group_size, group_mass, signs, inner, project, indicator = build_example(dimension)
        target = (
            1 + Fraction(dimension * (dimension - 1), 6 * (dimension + 1))
            if odd
            else 1 + Fraction(dimension, 4)
        )

        # Omit the first row of the first group and force the remaining
        # partner residuals to zero using their projected indicator.
        partners = tuple(range(1, group_size))
        group_indicator = indicator(partners)
        projected = project(group_indicator)
        projected_partner_value = projected[partners[0]]
        assert projected_partner_value == 1 - Fraction(2 * (group_size - 1), row_count)
        excess_floor = inner(group_indicator, group_indicator) ** 2 / inner(projected, projected)
        assert 1 + excess_floor == target

        singleton_floor = None
        if odd:
            full_group = indicator(range(group_size))
            projected_group = project(full_group)
            singleton_floor = 1 + inner(full_group, full_group) ** 2 / inner(projected_group, projected_group)
            assert singleton_floor == 1 + Fraction(dimension, 2)
            assert singleton_floor > target

        minimum_distance, maximal_supports = deficient_distance(
            group_size, group_mass, odd, Fraction(2, row_count)
        )
        scale = 1
        while 1 + scale**2 * minimum_distance <= target:
            scale *= 2
        rank_deficient_floor = 1 + scale**2 * minimum_distance
        assert rank_deficient_floor > target

        # The weight vector times the fitted residual is proportional to
        # 1-s, which is in the residual space. This proves stationarity.
        change = tuple(value / projected_partner_value for value in projected)
        fitted = tuple(1 - value for value in change)
        assert project(change) == change
        assert all(fitted[index] == 0 for index in partners)
        assert all(fitted[index] > 0 for index in range(group_size, row_count))
        weights = (
            (Fraction(0),)
            + (Fraction(1),) * (group_size - 1)
            + tuple((1 - signs[index]) / fitted[index] for index in range(group_size, row_count))
        )
        total = sum(weights)
        weights = tuple(weight / total for weight in weights)
        assert sum(weights) == 1
        assert all(weight > 0 for weight in weights[1:])
        weighted_residual = tuple(weight * value for weight, value in zip(weights, fitted))
        assert project(weighted_residual) == (0,) * row_count
        attained = inner(fitted, fitted)
        assert attained == 1 + inner(change, change) == target

        return {
            "dimension": dimension,
            "available_rows": row_count,
            "leverage": str(Fraction(dimension, row_count)),
            "exact_ratio_lower_bound": str(target),
            "attained_ratio": str(attained),
            "omit_singleton_lower_bound": str(singleton_floor) if odd else "",
            "maximal_rank_deficient_supports_checked": maximal_supports,
            "rank_deficient_ratio_floor": str(rank_deficient_floor),
            "label_translation_scale": scale,
            "witness_omitted_row": 1,
            "witness_training_weights": ";".join(map(str, weights)),
        }

    results = [audit_dimension(dimension) for dimension in range(2, 62)]
    assert len(results) == 60
    assert results[3]["attained_ratio"] == "14/9"
    assert results[5]["attained_ratio"] == "15/8"
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _support_count = sum(row["maximal_rank_deficient_supports_checked"] for row in results)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact audit passed

                - **Dimensions checked** · {len(results)}, from 2 to 61.
                - **Maximal rank-deficient supports checked** · {_support_count:,}.
                - **Matching certificates** · In every dimension, the
                  exactly computed lower bound equals the ratio attained
                  by explicit positive training weights.
                - **Five-feature check** · The ratio is exactly **14/9**.

                This independently verifies the sharp examples. It does
                not replace the upper-bound proof for arbitrary datasets.
                """
            ),
            mo.ui.table(
                [
                    {
                        "Features": row["dimension"],
                        "Available rows": row["available_rows"],
                        "Exact ratio": row["attained_ratio"],
                        "Rank-deficient floor": row["rank_deficient_ratio_floor"],
                    }
                    for row in results[:10] + results[-2:]
                ],
                selection=None,
            ),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_11_exact_sharp_examples.csv",
                mimetype="text/csv",
                label="Download the 60 exact audit results",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
