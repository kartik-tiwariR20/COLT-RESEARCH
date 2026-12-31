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
    # Test 41 · Global optimum on the seven-feature frame

    This notebook completes the signal-direction optimization on
    the fixed nine-row equal-leverage frame with two four-row
    repeated groups and a singleton. Keep its balanced residual,
    orthonormal feature basis, and eight-row budget.

    The global optimum at every signal energy equals the symmetric
    curve from Test 39. Thus zero singleton signal, identical
    reflection-symmetric group shapes, and equal group energies
    attain the optimum. The statement is about this fixed frame
    and residual; optimizing other frames is a separate question.

    The proof below uses only supports omitting rows from one
    repeated group. Exact checks verify their costs, orthogonal
    energy decomposition, and the attaining controls.
    Run on molab CPU. No input files are needed.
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
    ## 1. Remove the singleton's contribution from the upper bound

    In rational prediction coordinates, group-row mass is m=7/72,
    and singleton mass is 2/9. Any feature-space signal decomposes
    orthogonally into its contrasts within group A, its contrasts
    within group B, and a group-mean component. The two group means
    must agree; the singleton compensates their common mean.
    Let their respective energies be hA,hB,hM. Then
    hA+hB+hM=e.

    Consider a support omitting j rows only from group A, while
    keeping every other row. Its missing feature space consists
    exactly of zero-sum contrasts on those omitted rows. Hence its
    squared distance from the signal is m times the variance sum
    on those rows, independent of the group means and singleton.

    Its centered excess is
    $c_j=(4-j)m/(1-2(4-j)/9)$, giving c1=7/8, c2=7/20,
    c3=1/8, c4=0. These are exactly the four constants used in
    Test 38. The same facts hold for group B.

    ## 2. Reduce the contrasts to reflection symmetry

    The Test 33 replacement applies to four centered values in
    either group. Replacing exterior gaps a,c by their average
    reduces the norm, while increasing the smallest pair and triple
    variance sums. Scaling back to the original group energy
    preserves or increases all four minimized omission costs.

    Let F(e) be the optimal symmetric curve proved in Tests 38–39.
    For a reflection-symmetric group of energy h, its best cost
    among the four omission counts is bounded by F(2h)-1.
    The factor 2 matches the symmetric model's equal energy in
    both groups. This bound also applies before the reflection
    replacement, and a zero-energy group has zero excess.

    At least one contrast energy is at most e/2. The selector
    can omit rows from that group, so its ratio is at most
    F(2 min(hA,hB)) <= F(e). The last inequality follows from
    monotonicity: support costs have nonnegative energy slopes.

    ## 3. Attain the bound

    Use the optimal Test 39 shape in both groups, energy e/2 in
    each, and zero singleton signal. Test 38 certifies the exact
    best ratio for that symmetric signal, including all supports
    that omit multiple directions. It equals F(e).

    This gives matching upper and lower bounds at every energy
    for arbitrary signal directions on the specified frame.
    """)
    return


@app.cell
def _(Fraction, audit_dimension):
    supports,reject,project,inner,support_count,*_=audit_dimension(7)
    parameters=tuple(map(Fraction,("1/3","2/5","1/2","3/5","3/4","9/10")))
    budgets=[]
    directions=[]
    for q in parameters:
        assert 45*q*q+30*q-67<0
        energy=27*(1+q*q)/(5*(1+3*q)**2)
        reference=Fraction(27,20)+energy*(1-q)**2/(8*(1+q*q))
        assert reference==Fraction(9,8)+energy*(1+3*q*q)/(6*(1+q*q))
        assert reference<=1+energy/2
        budgets.append((energy,reference,q))
        base=(-Fraction(1),-q,q,Fraction(1))
        label=f"q={q}"
        directions.append((label+" control",base*2+(0,)))
        # Nonzero common group mean requires a compensating singleton:
        # 8*(7/72)*h + (2/9)*singleton = 0.
        for h in map(Fraction,("1/10","-1/10","1/2","-1/2","1")):
            shifted=tuple(value+h for value in base)
            directions.append((label+f" singleton shift {h}",shifted*2+(-Fraction(7,2)*h,)))
        for delta in map(Fraction,("1/10","1/2")):
            first=list(base)
            second=list(base)
            first[1]+=delta
            second[2]-=delta/2
            directions.append((label+f" independent gaps {delta}",tuple(first+second)+(0,)))
        directions.append((label+" unequal scales",base+tuple(2*value for value in base)+(0,)))
        directions.append((label+" asymmetric extremes",
                           (-2,-q,q,1)+(-1,-q,q,2)+(0,)))

    assert len(directions)==60
    results=[];comparisons=[]
    for name,raw in directions:
        signal=project(raw)
        norm=inner(signal,signal)
        assert norm>0
        lines=[(Fraction(7,8),Fraction(0),"best full-rank selection")]
        for selected,basis,centered in supports:
            remainder=reject(signal,basis)
            lines.append((centered,inner(remainder,remainder)/norm,
                          ";".join(str(i+1) for i in selected)))
        mass=Fraction(7,72)
        means=[sum(signal[start:start+4])/4 for start in (0,4)]
        contrast_energies=[
            mass*sum((signal[start+i]-mean)**2 for i in range(4))
            for start,mean in zip((0,4),means)
        ]
        mean_energy=norm-sum(contrast_energies)
        assert means[0]==means[1] and mean_energy>=0
        restricted=[(Fraction(7,8),Fraction(0))]
        for selected,basis,centered in supports:
            omitted=set(range(9))-set(selected)
            if omitted and (omitted<=set(range(4)) or omitted<=set(range(4,8))):
                offset=0 if omitted<=set(range(4)) else 4
                average=sum(signal[i] for i in omitted)/len(omitted)
                expected_distance=mass*sum((signal[i]-average)**2 for i in omitted)
                remainder=reject(signal,basis)
                assert inner(remainder,remainder)==expected_distance
                count=len(omitted)
                expected_center=(4-count)*mass/(1-Fraction(2*(4-count),9))
                assert centered==expected_center
                restricted.append((centered,expected_distance/norm))
        record={"direction":name,"raw_signal":";".join(map(str,raw))}
        for index,(energy,reference,q) in enumerate(budgets,1):
            c,m,selected=min(lines,key=lambda row:(row[0]+energy*row[1],row[1]))
            ratio=1+c+energy*m
            restricted_ratio=1+min(c+energy*m for c,m in restricted)
            assert 1<=ratio<=restricted_ratio<=reference

            if name==f"q={q} control":
                assert ratio==reference
            record[f"ratio_at_budget_{index}"]=str(ratio)
            comparisons.append({
                "direction":name,"energy":str(energy),"reference_q":str(q),
                "exact_best_ratio":str(ratio),"symmetric_optimum":str(reference),
                "improvement_over_symmetric_optimum":str(ratio-reference),
                                "active_support":selected,
                "restricted_support_ratio":str(restricted_ratio),
                "group_A_contrast_energy":str(energy*contrast_energies[0]/norm),
                "group_B_contrast_energy":str(energy*contrast_energies[1]/norm),
                "group_mean_energy":str(energy*mean_energy/norm),
            })
        results.append(record)

    summaries=[]
    for energy,reference,q in budgets:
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
        ## Global-bound checks passed

        Compared **60 signals at six energies**, using all
        **{support_count} allowed supports** per direction.
        **{positive} of 360 comparisons** beat the symmetric optimum.

        Every restricted-support ratio is bounded by the symmetric
        optimum, and the actual best ratio is no larger. The controls
        attain the bound at all six energies. The argument above proves
        the same result for arbitrary signals and energies on this frame.
        """),
        mo.ui.table(summaries,selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_41_global_frontier_signals.csv",
                    mimetype="text/csv",label="Download all 60 directions"),
        mo.download(data=csv_bytes(comparisons),
                    filename="test_41_global_frontier_checks.csv",
                    mimetype="text/csv",label="Download all 360 comparisons"),
    ])
    return


if __name__ == "__main__":
    app.run()
