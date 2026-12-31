# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import csv
    import io
    from fractions import Fraction

    return Fraction, csv, io, mo


@app.cell
def _(mo):
    mo.md(r"""
    # Test 39 · Exact continuous optimum in seven dimensions

    Test 38 certified the four support formulas. This notebook
    optimizes their minimum over every q in [0,1] and identifies
    the exact transition energies on the same symmetric family.

    Define
    $$q_0=\frac{-5+6\sqrt{10}}{15},\qquad
      e_0=\frac{27(1+q_0^2)}{5(1+3q_0)^2}.$$

    The largest best-selection ratio is:
    - **1+e/2** for 0 <= e <= e0 (approximately 0.700439).
    - **27/20+e(1-q)²/(8(1+q²))** for e0 <= e <= 3/2,
      where q is the unique solution in [1/3,q0] of
      e=27(1+q²)/(5(1+3q)²).
    - **min(27/20+e/20,15/8)** for e >= 3/2.

    The last expression reaches the sharp ratio 15/8 at energy 21/2.
    This solves the continuous symmetric family on the fixed
    seven-feature frame. Arbitrary signal directions remain open.

    Run all cells on CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Proof from the four support costs

    For q in [0,1/3], both the pair and triple slopes increase, so
    q=1/3 weakly improves their minimum. On [1/3,1], the pair
    cost decreases and the triple cost increases. Their crossing
    satisfies e=27(1+q²)/(5(1+3q)²), which decreases strictly
    from 3/2 to 27/40 as q increases.

    At a crossing, subtracting the pair ratio from the energy
    bound 1+e/2 gives
    $$(67-30q-45q^2)/(40(1+3q)^2).$$
    It vanishes at q0. Hence crossings with q <= q0 attain the
    maximum of the pair-triple minimum, and the energy bound
    does not cut them off. The full-rank bound 15/8 is larger
    throughout this intermediate range.

    At energy e0 the q0 direction attains 1+e0/2. For any smaller
    energy, every support's affine excess c+es has c>=0, so it
    is at least e/e0 times its excess at e0. The same q0 direction
    therefore attains the universal energy bound 1+e/2 at all
    energies below e0.

    Above energy 3/2, the pair slope has its largest value at q=1/3.
    At that shape, the energy and triple costs are no smaller than
    min(27/20+e/20,15/8), proving the last branch.

    The checks below evaluate the four exact costs at rational
    candidate parameters and compare their attained values with
    upper bounds justified by this argument. Irrational parameters
    are enclosed with rational bisection. Every reported bracket
    uses fractions, including the stopping and validation checks.
    """)
    return


@app.cell
def _(Fraction):
    def threshold_polynomial(q):
        return 45*q*q+30*q-67

    q0_left,q0_right=Fraction(1,3),Fraction(1)
    for _ in range(80):
        midpoint=(q0_left+q0_right)/2
        if threshold_polynomial(midpoint)<0:
            q0_left=midpoint
        else:
            q0_right=midpoint
    assert threshold_polynomial(q0_left)<0<threshold_polynomial(q0_right)

    def balance_energy(q):
        return 27*(1+q*q)/(5*(1+3*q)**2)

    e0_lower=balance_energy(q0_right)
    e0_upper=balance_energy(q0_left)
    assert Fraction(7,10)<e0_lower<e0_upper<Fraction(701,1000)

    def costs(q,e):
        return (
            1+e/2,
            Fraction(9,8)+e*(1+3*q*q)/(6*(1+q*q)),
            Fraction(27,20)+e*min(4*q*q,(1-q)**2)/(8*(1+q*q)),
            Fraction(15,8),
        )

    results=[]
    energies=sorted({Fraction(_sample_index,20) for _sample_index in range(59)}|{Fraction(21,2)})
    for energy in energies:
        if energy<=e0_lower:
            q=(q0_left+q0_right)/2
            lower=min(costs(q,energy))
            upper=1+energy/2
            branch="energy bound"
        elif energy>=Fraction(3,2):
            q=Fraction(1,3)
            lower=min(costs(q,energy))
            upper=min(Fraction(27,20)+energy/20,Fraction(15,8))
            assert lower==upper
            branch="equal spacing"
        else:
            assert energy>e0_upper
            left,right=Fraction(1,3),q0_right
            for _ in range(80):
                midpoint=(left+right)/2
                if balance_energy(midpoint)>energy:
                    left=midpoint
                else:
                    right=midpoint
            assert balance_energy(right)<=energy<=balance_energy(left)
            q=(left+right)/2
            lower=min(costs(q,energy))
            # On this interval the pair decreases and triple increases.
            upper=min(costs(left,energy)[2],costs(right,energy)[1],
                      1+energy/2,Fraction(15,8))
            branch="balanced pair and triple"
        assert lower<=upper
        assert upper-lower<=Fraction(1,10**18)
        results.append({
            "energy":str(energy),
            "formula_branch":branch,
            "candidate_q":str(q),
            "candidate_q_decimal":float(q),
            "exact_ratio_lower_bound":str(lower),
            "exact_ratio_upper_bound":str(upper),
            "lower_bound_decimal":float(lower),
            "upper_bound_decimal":float(upper),
            "bracket_width":str(upper-lower),
        })

    # Recover the Test 36 certified point without relying on its CSV.
    at_one=next(row for row in results if row["energy"]=="1")
    assert Fraction(at_one["exact_ratio_lower_bound"])>Fraction(60083,43880)
    assert Fraction(at_one["exact_ratio_upper_bound"])<Fraction(136933,100000)
    assert results[-1]["exact_ratio_lower_bound"]=="15/8"
    assert len(results)==60
    return results,e0_lower,e0_upper,q0_left,q0_right


@app.cell
def _(csv, e0_lower, e0_upper, io, mo, q0_left, q0_right, results):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _one=next(row for row in results if row["energy"]=="1")
    mo.vstack([
        mo.md(f"""
        ## Continuous optimum verified

        Checked **60 energies**. Every exact ratio bracket is
        narrower than 10^-18. The first transition is at approximately
        **{float((e0_lower+e0_upper)/2):.12f}**, with parameter
        **{float((q0_left+q0_right)/2):.12f}**. The other transitions
        are **3/2** and **21/2**.

        At energy 1 the optimal symmetric ratio is approximately
        **{_one["lower_bound_decimal"]:.12f}**.
        The proof and checks cover this signal family; a reduction
        from arbitrary seven-feature signals remains a further task.
        """),
        mo.ui.table([results[_display_index] for _display_index in (0,10,14,20,30,40,59)],selection=None),
        mo.download(data=_buffer.getvalue().encode("utf-8"),
                    filename="test_39_seven_feature_symmetric_optimum.csv",
                    mimetype="text/csv",label="Download all 60 exact ratio brackets"),
    ])
    return


if __name__ == "__main__":
    app.run()
