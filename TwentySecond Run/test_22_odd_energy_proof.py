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
    # Test 22 · Prove the odd-dimensional signal-energy law

    Test 21 certified the formula in 60 odd dimensions. This run
    checks a finite proof certificate that covers **every** odd
    dimension $d=2k-1\ge 3$ on the equal-leverage frame consisting
    of two groups of $k$ rows and one singleton, with a budget of
    $2k$ rows and the balanced residual of Test 21.

    The exact minimum signal energy is
    $$
    \frac{(4k^2-1)(k^2-1)}{90}.
    $$

    Test 21 gives the lower bound from the necessary within-group
    pair separations and proposes a signal with exactly that energy.
    The remaining task is to show that this signal protects against
    every allowed training support for arbitrary $k$.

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
    ## 1. Reduce to supports omitting at most four repeated rows

    Let $(a,b,u)$ denote the number of omissions from each repeated
    group and the singleton, with $u\in\{0,1\}$ and $a\ge b$ by symmetry.
    Put $N=2k+1$, $D=2k-1$, and $f=a(a^2-1)+b(b^2-1)$.

    For the equally spaced signal, the lower bound from within-group
    contrasts alone is $DNf/(180k)$, as derived in Test 21. The
    target excess is $D(k-1)/(6k)$. For $a+b\ge5$, we have $f\ge30$:
    at total 5, the minimum is at $(3,2)$ by discrete convexity,
    and increasing either count cannot decrease $f$. Therefore
    the contrast contribution alone is at least the target since
    $N\ge k-1$.

    The only feasible case with $a+b=0$ omits the singleton. Its
    centered excess is at least $D/2$, above the target. This leaves
    16 patterns with $1\le a+b\le4$ and $a\ge b$.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. A finite polynomial certificate for the remaining patterns

    Define $T=2kN$, $M=D(a+b)+4ku$, $J=D(a-b)$, $K=D(a+b)$,
    $Q=T-M$, and $\mathcal D=MK-J^2$. The centered excess formula
    of Test 21, when the omitted rows span two directions, is
    $$
    \frac{Q\mathcal D+KQ^2+2QJ^2+MJ^2}{T\mathcal D}.
    $$
    Adding the contrast contribution and subtracting the target
    gives the numerator
    $$
    P(k)=90(Q\mathcal D+KQ^2+2QJ^2+MJ^2)
          +N\mathcal D D\bigl(Nf-30(k-1)\bigr)
    $$
    over the positive denominator $90T\mathcal D$. When $b=u=0$,
    the centered fit uses the projected indicator of the retained
    partners. The numerator is then
    $$
    P(k)=D\bigl[90(k-a)+(2a+1)(Nf-30(k-1))\bigr]
    $$
    over $180k(2a+1)$.

    Each numerator is a polynomial of degree at most five, as seen
    from its displayed factors. Let $k_0=\max(2,a,\lceil(a+b+u)/2\rceil)$
    be the first dimension parameter where the pattern is legal.
    Newton's forward-difference formula writes the polynomial as
    $$
    P(k_0+t)=\sum_{j=0}^{5}\Delta^j P(k_0){t\choose j}
    \qquad(t\ge0\text{ integer}).
    $$
    A table of six exact integers per pattern suffices: if every
    forward difference is nonnegative, so is the numerator at
    every admissible integer $k$. The table below checks this.

    Together with the other omission cases, this shows that the
    proposed signal reaches the sharp ratio. The necessary pair
    separation bound from Test 21 then proves its energy is minimal.
    """)
    return


@app.cell
def _(Fraction):
    def scaled_polynomial(k, a, b, u):
        rows = 2 * k + 1
        dimension = rows - 2
        spread = a * (a**2 - 1) + b * (b**2 - 1)
        contrast_minus_target = rows * spread - 30 * (k - 1)
        if b == 0 and u == 0:
            numerator = dimension * (90 * (k - a) + (2 * a + 1) * contrast_minus_target)
            return numerator, 180 * k * (2 * a + 1)

        scale = 2 * k * rows
        mass = dimension * (a + b) + 4 * k * u
        signed_mass = dimension * (a - b)
        sign_energy = dimension * (a + b)
        kept_mass = scale - mass
        determinant = mass * sign_energy - signed_mass**2
        numerator = 90 * (
            kept_mass * determinant
            + sign_energy * kept_mass**2
            + 2 * kept_mass * signed_mass**2
            + mass * signed_mass**2
        ) + rows * determinant * dimension * contrast_minus_target
        return numerator, 90 * scale * determinant

    def direct_slack(k, a, b, u):
        rows = 2 * k + 1
        dimension = rows - 2
        repeated_mass = Fraction(dimension, 2 * k * rows)
        singleton_mass = Fraction(2, rows)
        spread = a * (a**2 - 1) + b * (b**2 - 1)
        if b == 0 and u == 0:
            partners = k - a
            centered = partners * repeated_mass / (1 - Fraction(2 * partners, rows))
        else:
            mass = repeated_mass * (a + b) + singleton_mass * u
            signed_mass = repeated_mass * (a - b)
            sign_energy = repeated_mass * (a + b)
            kept_mass = 1 - mass
            determinant = mass * sign_energy - signed_mass**2
            centered = kept_mass + (
                sign_energy * kept_mass**2 + 2 * kept_mass * signed_mass**2
                + mass * signed_mass**2
            ) / determinant
        return centered + repeated_mass * Fraction(2 * rows**2 * spread, 180) - Fraction(
            dimension * (k - 1), 6 * k
        )

    results = []
    for _a in range(1, 5):
        for _b in range(min(_a, 4 - _a) + 1):
            for _u in (0, 1):
                _first = max(2, _a, (_a + _b + _u + 1) // 2)
                _values = []
                for _k in range(_first, _first + 7):
                    _numerator, _denominator = scaled_polynomial(_k, _a, _b, _u)
                    assert _denominator > 0
                    assert Fraction(_numerator, _denominator) == direct_slack(_k, _a, _b, _u)
                    _values.append(_numerator)
                _differences = []
                while _values:
                    _differences.append(_values[0])
                    _values = [right - left for left, right in zip(_values, _values[1:])]
                assert _differences[6] == 0
                assert min(_differences[:6]) >= 0
                results.append(
                    {
                        "omitted_first_group": _a,
                        "omitted_second_group": _b,
                        "omitted_singleton": _u,
                        "first_legal_k": _first,
                        **{f"forward_difference_{i}": value for i, value in enumerate(_differences[:6])},
                        "identically_tight": not any(_differences[:6]),
                    }
                )
    assert len(results) == 16
    assert sum(row["identically_tight"] for row in results) == 2
    return (results,)


@app.cell
def _(csv, io, mo, results):
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    mo.vstack(
        [
            mo.md(
                """
                ## Proof certificate passed

                All **96 forward-difference coefficients** were
                nonnegative. The two identically tight patterns omit
                one or two rows from the same repeated group.
                All remaining cases follow from the contrast bound or
                the singleton argument.

                This proves the minimum-energy formula for all odd
                dimensions on the specified equal-leverage controls.
                """
            ),
            mo.ui.table(results, selection=None),
            mo.download(
                data=_buffer.getvalue().encode("utf-8"),
                filename="test_22_odd_energy_proof_results.csv",
                mimetype="text/csv",
                label="Download all 16 exact polynomial certificates",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
