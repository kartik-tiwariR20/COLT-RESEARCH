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
    # Test 32 · Can asymmetric signals beat the symmetric optimum?

    Test 31 solved the family (-1,-q,q,1) repeated in both groups.
    We now let the groups differ. Compare 60 signal directions at
    six energies where the symmetric optimum is known exactly.

    The batch contains six symmetric controls and 54 perturbations
    with unequal gaps, different group scales, independent changes,
    and shifts of individual values. Signal energy is normalized in the
    feature space. Every ratio covers all allowed supports and
    training weights using exact fractions.

    A positive improvement is a counterexample to global optimality
    of the symmetric family at that energy. Finding no improvement
    supplies evidence while the general proof remains open.
    Run all cells on CPU. No input files are needed.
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
def _(Fraction, audit_dimension):
    supports,reject,project,inner,support_count,*_=audit_dimension(6)
    anchors=tuple(map(Fraction,("1/3","2/5","1/2","3/5","3/4","1")))
    budgets=[]
    directions=[]
    for q in anchors:
        energy=8*(1+q*q)/(1+3*q)**2
        optimal=Fraction(3,2)+energy*(1-q)**2/(8*(1+q*q))
        assert optimal==Fraction(7,6)+energy*(1+3*q*q)/(6*(1+q*q))
        budgets.append((energy,optimal,q))
        base=(-Fraction(1),-q,q,Fraction(1))
        prefix=f"q={q}"
        directions.append((prefix+" symmetric",base*2))
        for epsilon in (Fraction(1,20),Fraction(1,5),Fraction(1,2)):
            # Alter a single inner gap on one group.
            first=list(base)
            first[1]+=epsilon
            directions.append((prefix+f" inner shift {epsilon}",tuple(first)+base))
            # Change relative energy allocated to the two groups.
            directions.append((prefix+f" group scale {epsilon}",
                               base+tuple((1+epsilon)*x for x in base)))
            # Alter each group's interior values in different ways.
            first=list(base);second=list(base)
            first[1]+=epsilon
            second[2]-=epsilon/2
            first[0]-=epsilon/3
            directions.append((prefix+f" independent gaps {epsilon}",tuple(first+second)))

    assert len(directions)==60
    results=[]; comparisons=[]
    for name,raw in directions:
        signal=project(raw)
        norm=inner(signal,signal)
        assert norm>0
        lines=[(Fraction(3,2),Fraction(0),"best full-rank selection")]
        for selected,basis,centered in supports:
            remainder=reject(signal,basis)
            lines.append((centered,inner(remainder,remainder)/norm,
                          ";".join(str(i+1) for i in selected)))
        record={"direction":name,"raw_signal":";".join(map(str,raw))}
        for index,(energy,bound,q) in enumerate(budgets):
            c,m,selected=min(lines,key=lambda row:(row[0]+energy*row[1],row[1]))
            ratio=1+c+energy*m
            assert 1<=ratio<=Fraction(5,2)
            if name==f"q={q} symmetric":
                assert ratio==bound
            record[f"ratio_at_budget_{index+1}"]=str(ratio)
            comparisons.append({
                "direction":name,"energy":str(energy),"symmetric_optimal_q":str(q),
                "exact_best_ratio":str(ratio),"symmetric_optimum":str(bound),
                "improvement_over_symmetric_optimum":str(ratio-bound),
                "active_support":selected,
            })
        results.append(record)
    summaries=[]
    for energy,_,_ in budgets:
        group=[row for row in comparisons if row["energy"]==str(energy)]
        summaries.append(max(group,key=lambda row:Fraction(row["improvement_over_symmetric_optimum"])))
    assert len(results)==60 and len(comparisons)==360
    return results,comparisons,summaries,support_count


@app.cell
def _(Fraction, comparisons, csv, io, mo, results, summaries, support_count):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    positive=sum(Fraction(row["improvement_over_symmetric_optimum"])>0 for row in comparisons)
    mo.vstack([
        mo.md(f"""
        ## Exact comparisons completed

        Compared **60 signals at six energies**, optimizing all
        **{support_count} allowed supports** per direction.
        **{positive} of 360 comparisons** beat the symmetric optimum.
        The table shows the strongest candidate at each budget.

        These are exact comparisons in a finite signal batch.
        A positive improvement settles a counterexample. Zero
        improvements leave the question for arbitrary signals open.
        """),
        mo.ui.table(summaries,selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_32_asymmetric_directions.csv",
                    mimetype="text/csv",label="Download all 60 directions"),
        mo.download(data=csv_bytes(comparisons),
                    filename="test_32_asymmetric_energy_comparisons.csv",
                    mimetype="text/csv",label="Download all 360 comparisons"),
    ])
    return


if __name__ == "__main__":
    app.run()
