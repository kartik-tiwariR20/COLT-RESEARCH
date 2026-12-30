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
    mo.md(r"""
    # Test 21 · Minimum signal energy in odd dimensions

    Test 20 proved the even-dimensional energy law. This run checks
    the odd equal-leverage controls: two repeated groups of $k$ rows
    and a singleton, with $d=2k-1$ features and a budget of $2k$ rows.

    **Candidate formula**
    $$
    \text{minimum signal energy}=\frac{(4k^2-1)(k^2-1)}{90}.
    $$

    The notebook gives an exact certificate in **60 odd dimensions
    from 3 to 121**. It groups all legal selections by the number of
    omissions in each group and checks the groups using fractions.
    The calculation certifies those dimensions. Proving the
    remaining count inequality for arbitrary $k$ is a separate step.

    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _():
    import csv
    import io
    from fractions import Fraction

    return Fraction, csv, io


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Why every signal needs this much energy

    Work in the rational coordinates of Test 17. The centered
    residual is $1$ on every row, with energy 1. The mass of each
    repeated-group row is $m=(2k-1)/(2k(2k+1))$ and the singleton's
    mass is $\sigma=2/(2k+1)$. The feature space is orthogonal to
    the constant vector and to the vector that is $+1$ on the
    first group, $-1$ on the second, and zero on the singleton.

    The sharp excess is $E=(k-1)(2k-1)/(6k)$. If we omit a pair
    from a repeated group, the centered fit's excess is
    $c=(k-2)m/(1-2(k-2)/(2k+1))$. Its squared distance from a
    signal $v$ is $m(v_i-v_j)^2/2$. Thus each such pair needs
    squared separation $\Delta^2=2(E-c)/m=2(2k+1)^2/15$.

    The two within-group variance sums are minimized by centered,
    equally spaced sequences. Take such a sequence with spacing
    $\Delta$ in each group and set the singleton signal to zero.
    This belongs to the feature space and has exactly the proposed
    energy. It suffices to verify that no support improves on $E$.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Check every support by omission counts

    Let $a,b$ count omissions from the two repeated groups and let
    $u\in\{0,1\}$ indicate whether the singleton is omitted. The
    centered excess depends only on $(a,b,u)$.

    If the omitted rows include at least two directions, the
    retained rows are independent. Their centered fit interpolates
    the retained labels, all equal to 1. On the omitted rows, the
    minimum-norm completion must satisfy the two feature-space
    orthogonality constraints. Set $M=m(a+b)+\sigma u$,
    $J=m(a-b)$, $K=m(a+b)$, and $q=1-M$. The completion has
    squared norm $(Kq^2+2qJ^2+MJ^2)/(MK-J^2)$, obtained by solving
    the two-by-two Gram system with right-hand side $(-q,J)$.
    The retained coordinates contribute $q$.

    If omissions are confined to one repeated group, the remaining
    partners there must interpolate. Their projected indicator
    gives the exact centered excess, as in Test 17. Omitting the
    singleton alone forces one entire group to have nonpositive
    fitted residuals, giving excess at least $d/2$.

    Adding the signal adds squared distance to the selected span.
    For each group separately, the contrasts supported on its
    omitted rows are orthogonal to the selected span. Their energy
    is at least that of consecutive omissions in the equally
    spaced sequence. This proves the following distance bound
    uniformly over all supports with the same counts:
    $$
    \frac{m\Delta^2}{12}\bigl[a(a^2-1)+b(b^2-1)\bigr].
    $$

    Adding this to the centered bound is enough whenever their
    sum reaches $E$. The full-rank fit omitting a member of a
    repeated group still attains $E$ after the signal translation.
    """)
    return


@app.cell
def _(Fraction):
    def certify_dimension(k):
        row_count = 2 * k + 1
        dimension = row_count - 2
        mass = Fraction(dimension, 2 * k * row_count)
        singleton = Fraction(2, row_count)
        excess = Fraction((k - 1) * dimension, 6 * k)

        def repeated_group_cost(partners):
            return partners * mass / (1 - Fraction(2 * partners, row_count))

        gap_squared = 2 * (excess - repeated_group_cost(k - 2)) / mass
        assert gap_squared == Fraction(2 * row_count**2, 15)
        unit_sequence = [Fraction(2 * i - k + 1, 2) for i in range(k)]
        energy = 2 * mass * gap_squared * sum(value**2 for value in unit_sequence)
        assert energy == Fraction((4 * k**2 - 1) * (k**2 - 1), 90)

        # Consecutive omitted rows minimize within-group contrast energy.
        contrast_bound = []
        for count in range(k + 1):
            if count == 0:
                contrast_bound.append(Fraction(0))
                continue
            sample = unit_sequence[:count]
            mean = sum(sample) / count
            variance = sum((value - mean)**2 for value in sample)
            assert variance == Fraction(count * (count**2 - 1), 12)
            contrast_bound.append(mass * gap_squared * variance)

        minimum = None
        patterns = 0
        tight_patterns = 0
        for a in range(k + 1):
            for b in range(k + 1):
                for omitted_singleton in (0, 1):
                    if not 1 <= a + b + omitted_singleton < row_count:
                        continue
                    total_mass = mass * (a + b) + singleton * omitted_singleton
                    signed_mass = mass * (a - b)
                    sign_energy = mass * (a + b)
                    determinant = total_mass * sign_energy - signed_mass**2
                    if determinant:
                        kept_mass = 1 - total_mass
                        centered = kept_mass + (
                            sign_energy * kept_mass**2
                            + 2 * kept_mass * signed_mass**2
                            + total_mass * signed_mass**2
                        ) / determinant
                    elif omitted_singleton:
                        assert a == b == 0
                        centered = Fraction(dimension, 2)
                    else:
                        assert min(a, b) == 0
                        centered = repeated_group_cost(k - max(a, b))

                    bound = centered + contrast_bound[a] + contrast_bound[b]
                    assert bound >= excess, (k, a, b, omitted_singleton, bound, excess)
                    minimum = bound if minimum is None else min(minimum, bound)
                    patterns += 1
                    tight_patterns += int(bound == excess)

        assert patterns == 2 * (k + 1)**2 - 2
        assert repeated_group_cost(k - 1) == minimum == excess
        assert repeated_group_cost(k - 2) + contrast_bound[2] == excess
        return {
            "dimension": dimension,
            "rows_per_repeated_group": k,
            "exact_sharp_ratio": str(1 + excess),
            "required_squared_spacing": str(gap_squared),
            "certified_minimum_signal_energy": str(energy),
            "omission_patterns_checked": patterns,
            "tight_patterns": tight_patterns,
            "smallest_support_ratio_lower_bound": str(1 + minimum),
        }

    results = [certify_dimension(k) for k in range(2, 62)]
    assert len(results) == 60
    assert [row["certified_minimum_signal_energy"] for row in results[:3]] == ["1/2", "28/9", "21/2"]
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _total = sum(row["omission_patterns_checked"] for row in results)
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)

    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact checks passed

                All **{_total:,} omission-count patterns** met the target
                across **{len(results)} odd dimensions**. The geometric
                lower bound and the centered equally spaced signal agree
                exactly in each checked dimension. The first three
                energies recover Test 19's results.

                The CSV records the exact energy and number of
                support patterns for each dimension.
                """
            ),
            mo.ui.table(results[:8] + results[-2:], selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_21_odd_dimension_energy_results.csv",
                mimetype="text/csv",
                label="Download the 60 exact odd-dimensional checks",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
