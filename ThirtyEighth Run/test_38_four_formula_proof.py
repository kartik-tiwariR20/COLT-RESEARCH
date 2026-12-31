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
    from itertools import combinations

    return Fraction, combinations, csv, io, mo


@app.cell
def _(mo):
    mo.md(r"""
    # Test 38 · Prove the four support formulas on the full interval

    Test 37 checked the formulas at sampled parameters and energies.
    This notebook certifies them for **every q in [0,1] and every
    signal energy e >= 0** on the seven-feature symmetric family.

    The exact best ratio is the minimum of:
    $$
    1+e/2,\quad
    9/8+e(1+3q^2)/(6(1+q^2)),\quad
    27/20+e\min(4q^2,(1-q)^2)/(8(1+q^2)),\quad
    15/8.
    $$

    We use the fixed nine-row equal-leverage frame, balanced residual,
    orthonormal feature basis, and signal (-1,-q,q,1) in both
    repeated groups, with zero signal on the singleton.

    Run on molab CPU. Every certificate uses exact fractions.
    No input files or NumPy are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How a finite table proves the formula everywhere

    The exact audit enumerates every allowed deficient support.
    Its centered excess is c, and its squared signal distance is
    a quadratic divided by 1+q². Thus its excess is
    c+e(Aq²+Bq+C)/(1+q²). The best full-rank excess is 7/8
    and stays constant under the signal translation.

    The four proposed costs are attained by allowed selections.
    The pair cost changes its polynomial expression at q=1/3,
    so we split the proof into [0,1/3] and [1/3,1].

    For each competing cost on each interval, we find one proposed
    cost with a no-larger intercept and a no-larger energy slope
    throughout the interval. The slope difference is a quadratic
    over the positive denominator 1+q². Its exact minimum is found
    at an endpoint or, if it lies in the interval and the quadratic
    opens upward, at the vertex.

    Every listed intercept difference and quadratic minimum must
    be nonnegative. This makes the proposed cost no larger for
    every nonnegative energy. Since the proposed costs are also
    available selections, the two minima agree everywhere.
    """)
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
def _(Fraction, build_example, combinations):
    def audit_dimension(dimension):
        row_count = dimension + 2
        group_size, row_mass, signs, inner, project, indicator = build_example(dimension)
        target = (
            Fraction(dimension * (dimension - 1), 6 * (dimension + 1))
            if dimension % 2
            else Fraction(dimension, 4)
        )
        axes = [project(indicator((index,))) for index in range(row_count)]
        ones = (1,) * row_count

        def reject(vector, orthogonal_basis):
            remainder = vector
            for direction in orthogonal_basis:
                coefficient = inner(remainder, direction) / inner(direction, direction)
                remainder = tuple(a - coefficient * b for a, b in zip(remainder, direction))
            return remainder

        support_data = []
        for size in range(1, row_count):
            for selected in combinations(range(row_count), size):
                omitted = tuple(index for index in range(row_count) if index not in selected)
                basis = []
                for index in selected:
                    direction = reject(axes[index], basis)
                    if any(direction):
                        basis.append(direction)
                omitted_signs = {signs[index] for index in omitted}
                if len(omitted_signs) > 1:
                    assert len(basis) == len(selected)
                    fitted_change = (Fraction(0),) * row_count
                    for index, direction in zip(selected, basis):
                        coefficient = (1 - fitted_change[index]) / direction[index]
                        fitted_change = tuple(
                            a + coefficient * b for a, b in zip(fitted_change, direction)
                        )
                    weights = tuple(Fraction(int(index in selected)) for index in range(row_count))
                else:
                    assert len(basis) == len(selected) - 1
                    omitted_sign = signs[omitted[0]]
                    partners = tuple(index for index in selected if signs[index] == omitted_sign)
                    if partners:
                        projected = project(indicator(partners))
                        fitted_change = tuple(value / projected[partners[0]] for value in projected)
                    else:
                        fitted_change = (Fraction(0),) * row_count
                    weights_list = [Fraction(0)] * row_count
                    if omitted_sign == 0:
                        # Selecting both complete groups yields the singleton-omission case.
                        # One group has nonpositive fitted residuals. Its projected
                        # indicator gives a lower bound sufficient for this support.
                        assert not partners and len(basis) == dimension
                        group = tuple(index for index in selected if signs[index] == 1)
                        projected = project(indicator(group))
                        fitted_change = tuple(value / projected[group[0]] for value in projected)
                        assert not any(reject(fitted_change, basis))
                        singleton_lower_bound = inner(fitted_change, fitted_change)
                        assert singleton_lower_bound == Fraction(dimension, 2) > target
                        support_data.append((selected, basis, singleton_lower_bound))
                        continue
                    for index in selected:
                        if index in partners:
                            weights_list[index] = Fraction(1)
                        else:
                            assert 1 - fitted_change[index] > 0
                            weights_list[index] = (
                                Fraction(1 - omitted_sign * signs[index]) / (1 - fitted_change[index])
                            )
                    weights = tuple(weights_list)

                assert not any(reject(fitted_change, basis))
                assert all(weights[index] > 0 for index in selected)
                weighted_residual = tuple(
                    weight * (value - change)
                    for weight, value, change in zip(weights, ones, fitted_change)
                )
                assert not any(project(weighted_residual))
                support_data.append((selected, basis, inner(fitted_change, fitted_change)))

        assert len(support_data) == 2**row_count - 2
        assert min(cost for _, basis, cost in support_data if len(basis) == dimension) == target
        deficient = [(selected, basis, cost) for selected, basis, cost in support_data if len(basis) < dimension]


        pair_cost = (group_size - 2) * row_mass / (1 - Fraction(2 * (group_size - 2), row_count))
        assert pair_cost < target
        checked_pairs = 0
        for selected, basis, cost in deficient:
            omitted = sorted(set(range(row_count)) - set(selected))
            if len(omitted) == 2 and signs[omitted[0]] == signs[omitted[1]]:
                contrast = tuple(Fraction(int(i == omitted[0]) - int(i == omitted[1])) for i in range(row_count))
                assert len(basis) == dimension - 1 and cost == pair_cost
                assert reject(contrast, basis) == contrast
                assert inner(contrast, contrast) == 2 * row_mass
                checked_pairs += 1
        assert checked_pairs == group_size * (group_size - 1)
        return deficient, reject, project, inner, len(support_data), group_size, row_mass, pair_cost, target

    return (audit_dimension,)











@app.cell
def _(Fraction, audit_dimension):
    supports,reject,project,inner,support_count,*_=audit_dimension(7)
    u=project((-1,0,0,1)*2+(0,))
    v=project((0,-1,1,0)*2+(0,))
    norm=inner(u,u)
    assert inner(v,v)==norm and inner(u,v)==0
    models={(Fraction(7,8),Fraction(0),Fraction(0),Fraction(0))}
    for _,basis,c in supports:
        x=reject(u,basis)
        y=reject(v,basis)
        models.add((c,inner(y,y)/norm,2*inner(x,y)/norm,inner(x,x)/norm))
    models=tuple(sorted(models))

    def quadratic_minimum(A,B,C,left,right):
        candidates=[(A*left*left+B*left+C,left),(A*right*right+B*right+C,right)]
        if A>0:
            vertex=-B/(2*A)
            if left<vertex<right:
                candidates.append((C-B*B/(4*A),vertex))
        return min(candidates)

    results=[]
    intervals=(
        (Fraction(0),Fraction(1,3),(Fraction(1,2),Fraction(0),Fraction(0))),
        (Fraction(1,3),Fraction(1),(Fraction(1,8),Fraction(-1,4),Fraction(1,8))),
    )
    for left,right,pair in intervals:
        proposed=(
            ("complete group",Fraction(0),Fraction(1,2),Fraction(0),Fraction(1,2)),
            ("three omissions",Fraction(1,8),Fraction(1,2),Fraction(0),Fraction(1,6)),
            ("two omissions",Fraction(7,20),*pair),
            ("full rank",Fraction(7,8),Fraction(0),Fraction(0),Fraction(0)),
        )
        # Each proposed expression is an actual support cost.
        assert all(tuple(candidate[1:]) in models for candidate in proposed)
        for model_id,(c,A,B,C) in enumerate(models,1):
            witnesses=[]
            for name,d,a,b,z in proposed:
                minimum,where=quadratic_minimum(A-a,B-b,C-z,left,right)
                if c>=d and minimum>=0:
                    witnesses.append((name,c-d,A-a,B-b,C-z,minimum,where))
            assert witnesses,(left,right,c,A,B,C)
            name,intercept_gap,qa,qb,qc,minimum,where=witnesses[0]
            results.append({
                "interval_from":str(left),"interval_to":str(right),"model_id":model_id,
                "support_intercept":str(c),
                "support_slope_A":str(A),"support_slope_B":str(B),"support_slope_C":str(C),
                "dominating_candidate":name,
                "intercept_gap":str(intercept_gap),
                "slope_difference_A":str(qa),"slope_difference_B":str(qb),
                "slope_difference_C":str(qc),
                "minimum_slope_numerator":str(minimum),
                "q_at_minimum":str(where),
            })
    assert len(results)==2*len(models)
    assert len(models)==112
    return results,support_count


@app.cell
def _(Fraction, csv, io, mo, results, support_count):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _minimum=min(Fraction(row["minimum_slope_numerator"]) for row in results)
    _intercept=min(Fraction(row["intercept_gap"]) for row in results)
    mo.vstack([
        mo.md(f"""
        ## Exact certificate passed

        The audit covered **{support_count} allowed supports**.
        All **{len(results)} interval certificates** passed for the
        **112 distinct cost functions**. The smallest intercept
        gap is {_intercept}; the smallest slope-numerator minimum
        is {_minimum}. Both are nonnegative.

        This certifies the four-formula minimum for all real q
        in [0,1] and all nonnegative signal energies. Optimizing
        this formula continuously in q is the next analytic step.
        """),
        mo.ui.table(results[:12],selection=None),
        mo.download(
            data=_buffer.getvalue().encode("utf-8"),
            filename="test_38_four_formula_certificates.csv",
            mimetype="text/csv",
            label="Download all 224 exact interval certificates",
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
