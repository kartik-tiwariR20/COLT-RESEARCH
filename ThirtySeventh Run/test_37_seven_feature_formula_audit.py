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
    # Test 37 · Audit four formulas for the seven-feature family

    Test 36 certified continuous maxima at 60 energies. This run
    checks a proposed simplification of the cost at any given
    parameter q: the minimum of just four support formulas.

    We compare the proposal against exact optimization across all
    510 allowed supports at 60 rational q values and six energies.
    Any disagreement is exported, so a missing support type is visible.
    Agreement at these points is evidence for the formula, while a
    proof for all real parameters remains a separate task.

    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Exact support optimization

    Test 17's support formula is used independently for each signal:
    the best deficient-support excess equals its centered cost plus
    energy times the fraction of signal missed by its feature span.
    Full-rank selections give the constant excess 3/2.

    For each pattern, the minimum of these affine costs is its exact
    loss curve. We enumerate all pairwise intersections, choose the
    minimizing line in each interval, and merge intervals with the
    same line. This covers all nonempty supports of size at most seven.

    We then intersect the two curves and compare them over every
    resulting interval, including intervals between the exported
    samples. This compares the two specified signal directions.
    The optimum over all directions remains a further question.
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
def _(mo):
    mo.md(r"""
    ## Four candidate costs

    Use the same signal (-1,-q,q,1) in both repeated groups and
    zero at the singleton. The following selections suggest:

    - Keep one complete group and the singleton: ratio 1+e/2.
    - Omit three consecutive values from one group: ratio
      9/8+e(1+3q²)/(6(1+q²)).
    - Omit the closest pair from one group: ratio
      27/20+e min(4q²,(1-q)²)/(8(1+q²)).
    - Use a full-rank selection: ratio 15/8.

    The first three are rank-deficient supports. Their centered
    costs are 0, 1/8, and 7/20. The signal cost is squared distance
    to the selected row span. These formulas combine those costs
    with the variance of the omitted values.

    The singleton couples the two feature groups, so supports
    omitting rows from multiple directions must also be checked.
    The exhaustive calculation below includes those supports.
    """)
    return


@app.cell
def _(Fraction, audit_dimension):
    supports,reject,project,inner,support_count,*_=audit_dimension(7)
    parameters=sorted({Fraction(i,58) for i in range(59)}|{Fraction(1,3)})
    energies=tuple(map(Fraction,("1/4","1/2","7/10","1","3/2","4")))
    results=[];comparisons=[]
    for q in parameters:
        signal=project((-1,-q,q,1)*2+(0,))
        norm=inner(signal,signal)
        lines=[(Fraction(7,8),Fraction(0),"best full-rank selection")]
        for selected,basis,centered in supports:
            remainder=reject(signal,basis)
            lines.append((centered,inner(remainder,remainder)/norm,
                          ";".join(str(i+1) for i in selected)))
        record={"q":str(q)}
        for energy in energies:
            costs={
                "complete group and singleton":1+energy/2,
                "three omissions":Fraction(9,8)+energy*(1+3*q*q)/(6*(1+q*q)),
                "two omissions":Fraction(27,20)+energy*min(4*q*q,(1-q)**2)/(8*(1+q*q)),
                "full rank":Fraction(15,8),
            }
            proposed=min(costs.values())
            c,m,selected=min(lines,key=lambda row:(row[0]+energy*row[1],row[1]))
            exact=1+c+energy*m
            record[f"ratio_at_energy_{energy}"]=str(exact)
            comparisons.append({
                "q":str(q),"energy":str(energy),
                "exact_support_ratio":str(exact),"four_formula_ratio":str(proposed),
                "difference":str(exact-proposed),"matches":exact==proposed,
                "formula_branch":min(costs,key=costs.get),"active_support":selected,
            })
        results.append(record)
    assert len(results)==60 and len(comparisons)==360
    # The known Test 35 counterexample is an independent regression check.
    q=Fraction(16,29)
    signal=project((-1,-q,q,1)*2+(0,))
    norm=inner(signal,signal)
    all_costs=[Fraction(15,8)]
    for _,basis,c in supports:
        rem=reject(signal,basis)
        all_costs.append(1+c+inner(rem,rem)/norm)
    assert min(all_costs)==Fraction(60083,43880)
    return results,comparisons,support_count


@app.cell
def _(comparisons, csv, io, mo, results, support_count):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    mismatches=[row for row in comparisons if not row["matches"]]
    mo.vstack([
        mo.md(f"""
        ## Formula audit completed

        Checked **360 parameter-and-energy cases**, using all
        **{support_count} supports** per signal direction.
        Found **{len(mismatches)} disagreements** with the four formulas.

        A disagreement identifies a missing or incorrect cost.
        If the list is empty, the next step is to prove domination
        of the other support costs for all parameters.
        """),
        mo.ui.table(mismatches if mismatches else comparisons[:12],selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_37_support_formula_parameters.csv",
                    mimetype="text/csv",label="Download 60 parameter checks"),
        mo.download(data=csv_bytes(comparisons),
                    filename="test_37_four_formula_audit.csv",
                    mimetype="text/csv",label="Download all 360 formula comparisons"),
    ])
    return


if __name__ == "__main__":
    app.run()
