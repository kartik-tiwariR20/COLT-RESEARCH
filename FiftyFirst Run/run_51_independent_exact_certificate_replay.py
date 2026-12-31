# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import io
    import math
    import random
    from fractions import Fraction

    import marimo as mo

    return Fraction, csv, io, math, mo, random


@app.cell
def _(mo):
    mo.md(r"""
    # Run 51 · Independently replay the odd-dimensional proof certificate

    Run 50 checked numerical invariances. This run returns to the
    exact odd-dimensional minimum-energy theorem.

    A frozen copy of the 16 polynomial certificates from Run 22
    is embedded below. We reconstruct centered support costs by
    solving a two-by-two constrained completion problem with fractions.
    This avoids reusing Run 22's expanded numerator calculation.

    We compare all 96 coefficients with the frozen reference and
    replay the certificates at 60 selected k values, including
    values up to one million. The polynomial certificate proves
    the inequality for all legal integer k; the large-k evaluations
    independently check reconstruction and signs.

    Run all cells on CPU. No CSV input, NumPy, or network is needed.
    """)
    return


@app.cell
def _():
    # Frozen reference from Run 22. Each tuple contains
    # omissions a,b,u; first legal k; and six forward differences.
    frozen_certificates = ((1, 0, 0, 2, (0, 0, 0, 0, 0, 0)), (1, 0, 1, 2, (54000, 387000, 1077120, 1434240, 921600, 230400)), (1, 1, 0, 2, (135000, 864600, 2286240, 2957760, 1866240, 460800)), (1, 1, 1, 2, (27000, 267000, 867840, 1272960, 875520, 230400)), (2, 0, 0, 2, (0, 0, 0, 0, 0, 0)), (2, 0, 1, 2, (129600, 928800, 2585088, 3442176, 2211840, 552960)), (2, 1, 0, 2, (194400, 1305000, 3564144, 4721760, 3034368, 760320)), (2, 1, 1, 2, (64800, 640800, 2082816, 3055104, 2101248, 552960)), (2, 2, 0, 2, (237600, 1761600, 5111616, 7056000, 4672512, 1198080)), (2, 2, 1, 3, (1293600, 5183808, 9979392, 10146816, 5271552, 1105920)), (3, 0, 0, 3, (3780, 3024, 864, 0, 0, 0)), (3, 0, 1, 3, (2381400, 7906248, 13561344, 12721536, 6220800, 1244160)), (3, 1, 0, 3, (3175200, 10745784, 18771264, 17895168, 8875008, 1797120)), (3, 1, 1, 3, (3175200, 11398968, 20601216, 20082816, 10119168, 2073600)), (4, 0, 0, 4, (28350, 16200, 3600, 0, 0, 0)), (4, 0, 1, 4, (22861440, 47705760, 58406400, 42094080, 16588800, 2764800)))
    return (frozen_certificates,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Independent reconstruction

    Each repeated-group row has mass m=(2k-1)/(2k(2k+1)).
    The singleton has mass 2/(2k+1). With omission counts a,b,u,
    let M be the total omitted mass, J=m(a-b), K=m(a+b), and
    let q=1-M be the retained mass.

    When the omitted rows contain at least two residual directions,
    the retained rows interpolate the centered labels. Completing
    the omitted coordinates with minimum norm requires solving
    [[M,J],[J,K]] times (alpha,beta) = (-q,J).
    The resulting centered excess is q-q*alpha+J*beta.

    For one omitted repeated direction we use the projected-partner
    constraint. For the singleton-only case its centered lower bound
    exceeds the target directly. Adding the equally spaced signal's
    contrast lower bound gives the same support inequality as Run 22.

    After multiplying by the positive denominators documented below,
    each remaining numerator has degree at most five. Its six forward
    differences must match the frozen integers. Nonnegative coefficients
    in Newton's binomial basis prove nonnegativity at every legal k.
    Cases omitting at least five repeated rows are already covered by
    the contrast bound; they do not require polynomial enumeration.
    """)
    return


@app.cell
def _(Fraction, frozen_certificates, math, random):
    def support_slack(k,a,b,u):
        n=2*k+1
        d=2*k-1
        mass=Fraction(d,2*k*n)
        singleton=Fraction(2,n)
        target=Fraction((k-1)*d,6*k)
        omitted_mass=mass*(a+b)+singleton*u
        signed_mass=mass*(a-b)
        sign_energy=mass*(a+b)
        determinant=omitted_mass*sign_energy-signed_mass**2
        if determinant:
            retained_mass=1-omitted_mass
            alpha=(-sign_energy*retained_mass-signed_mass**2)/determinant
            beta=(signed_mass*retained_mass+omitted_mass*signed_mass)/determinant
            assert omitted_mass*alpha+signed_mass*beta==-retained_mass
            assert signed_mass*alpha+sign_energy*beta==signed_mass
            centered=retained_mass-retained_mass*alpha+signed_mass*beta
        elif u:
            assert a==b==0
            centered=Fraction(d,2)
        else:
            assert min(a,b)==0
            partners=k-max(a,b)
            centered=partners*mass/(1-Fraction(2*partners,n))
        squared_spacing=Fraction(2*n*n,15)
        spread=a*(a*a-1)+b*(b*b-1)
        contrast=mass*squared_spacing*Fraction(spread,12)
        return centered+contrast-target

    def scaled_numerator(k,a,b,u):
        n=2*k+1
        d=2*k-1
        if b==0 and u==0:
            denominator=180*k*(2*a+1)
        else:
            scaled_mass=d*(a+b)+4*k*u
            scaled_signed=d*(a-b)
            scaled_sign_energy=d*(a+b)
            determinant=scaled_mass*scaled_sign_energy-scaled_signed**2
            denominator=90*(2*k*n)*determinant
        assert denominator>0
        numerator=support_slack(k,a,b,u)*denominator
        assert numerator.denominator==1
        return int(numerator)

    certificate_results=[]
    for a,b,u,k0,reference in frozen_certificates:
        values=[scaled_numerator(k,a,b,u) for k in range(k0,k0+7)]
        coefficients=[]
        while values:
            coefficients.append(values[0])
            values=[right-left for left,right in zip(values,values[1:])]
        assert coefficients[6]==0
        assert tuple(coefficients[:6])==reference
        assert min(reference)>=0
        for order,(actual,expected) in enumerate(zip(coefficients,reference)):
            certificate_results.append({
                "a":a,"b":b,"u":u,"first_legal_k":k0,
                "difference_order":order,
                "reconstructed_coefficient":actual,
                "frozen_coefficient":expected,
                "passed":actual==expected and actual>=0,
            })

    rng=random.Random(5107)
    parameters=list(range(2,22))
    while len(parameters)<60:
        candidate=rng.randint(100,1_000_000)
        if candidate not in parameters:
            parameters.append(candidate)
    results=[]
    for k in parameters:
        count=0
        for a,b,u,k0,reference in frozen_certificates:
            if k<k0:
                continue
            expected=sum(value*math.comb(k-k0,order) for order,value in enumerate(reference))
            actual=scaled_numerator(k,a,b,u)
            assert expected==actual and actual>=0
            assert support_slack(k,a,b,u)>=0
            count+=1
        results.append({
            "seed":5107,
            "k":k,
            "dimension":2*k-1,
            "legal_small_omission_patterns_checked":count,
            "minimum_signal_energy_formula":str(Fraction((4*k*k-1)*(k*k-1),90)),
            "coefficient_reference_matches":True,
            "all_checked_numerators_nonnegative":True,
            "passed":True,
        })
    assert len(results)==60 and len(certificate_results)==96
    return results,certificate_results


@app.cell
def _(certificate_results, csv, io, mo, results):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    _checks=sum(row["legal_small_omission_patterns_checked"] for row in results)
    _largest=max(row["k"] for row in results)
    mo.vstack([
        mo.md(f"""
        ## Exact independent replay passed

        All **96 reconstructed coefficients** matched the frozen
        reference and were nonnegative. The 60 selected k values
        produced **{_checks} exact polynomial replays**, reaching
        k={_largest:,}.

        The replay checks the odd-energy certificate from the support
        formulas. The notebook does not assert a broader theorem
        about other frames or residuals.
        """),
        mo.ui.table(results[:6]+results[-4:],selection=None),
        mo.download(data=csv_bytes(results),
                    filename="run_51_exact_certificate_replay.csv",
                    mimetype="text/csv",label="Download 60 large-k replay checks"),
        mo.download(data=csv_bytes(certificate_results),
                    filename="run_51_coefficient_crosscheck.csv",
                    mimetype="text/csv",label="Download all 96 coefficient checks"),
    ])
    return


if __name__=="__main__":
    app.run()
