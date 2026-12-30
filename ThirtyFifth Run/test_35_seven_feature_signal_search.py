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
    # Test 35 · Symmetric signal search in seven dimensions

    Test 34 solved the energy curve over every signal direction on
    the six-feature control. Here we investigate the seven-feature
    equal-leverage control with nine rows: two groups of four and
    a singleton. The training budget is eight.

    Put (-1,-q,q,1) on both repeated groups and zero on the singleton.
    Compare 60 rational q values at six energy budgets. Equal spacing
    is q=1/3 and repeated values are q=1.

    Each fit optimizes all supports and their weights using exact
    fractions. This is a search over the specified family; the optimum
    over continuous q and arbitrary signals remains to be established.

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
def _(Fraction, audit_dimension):
    supports, reject, project, inner, support_count, *_ = audit_dimension(7)
    energies=tuple(map(Fraction,("1/4","1/2","1","3/2","2","4")))
    # Include both controls exactly, and retain 60 distinct rational points.
    parameters=sorted({Fraction(i,58) for i in range(59)} | {Fraction(1,3)})
    assert len(parameters)==60

    def line_model(q):
        signal=project((-1,-q,q,1)*2+(0,))
        norm=inner(signal,signal)
        lines=[(Fraction(7,8),Fraction(0),"best full-rank selection")]
        for selected,basis,centered in supports:
            remainder=reject(signal,basis)
            lines.append((centered,inner(remainder,remainder)/norm,
                          ";".join(str(i+1) for i in selected)))
        return lines

    controls={q:line_model(q) for q in (Fraction(1,3),Fraction(1))}

    def fit(lines,energy):
        c,m,selected=min(lines,key=lambda line:(line[0]+energy*line[1],line[1]))
        return 1+c+energy*m, selected

    results=[]
    comparisons=[]
    for q in parameters:
        lines=line_model(q)
        record={"q":str(q)}
        for energy in energies:
            ratio,selected=fit(lines,energy)
            equal,_=fit(controls[Fraction(1,3)],energy)
            repeated,_=fit(controls[Fraction(1)],energy)
            reference=max(equal,repeated)
            assert 1<=ratio<=Fraction(15,8)
            if q==Fraction(1,3):
                assert ratio==equal
                expected=min(1+energy/2,Fraction(9,8)+energy/5,
                             Fraction(27,20)+energy/20,Fraction(15,8))
                assert ratio==expected
            if q==1:
                assert ratio==repeated
            record[f"ratio_at_energy_{energy}"]=str(ratio)
            comparisons.append({
                "q":str(q),"energy":str(energy),"exact_best_ratio":str(ratio),
                "equal_spacing_ratio":str(equal),"repeated_values_ratio":str(repeated),
                "improvement_over_both_controls":str(ratio-reference),
                "active_support":selected,
            })
        results.append(record)
    summaries=[]
    for energy in energies:
        winner=max(
            (row for row in comparisons if row["energy"]==str(energy)),
            key=lambda row:Fraction(row["exact_best_ratio"]),
        )
        summaries.append(winner)
    assert len(results)==60 and len(comparisons)==360
    return results, comparisons, summaries, support_count


@app.cell
def _(Fraction, comparisons, csv, io, mo, results, summaries, support_count):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    improvements=sum(Fraction(row["improvement_over_both_controls"])>0 for row in summaries)
    mo.vstack([
        mo.md(f"""
        ## Exact search completed

        Compared **60 symmetric patterns at six energies**, using all
        **{support_count} allowed supports** for every direction.
        An intermediate sampled pattern beats both controls at
        **{improvements} of the six budgets**.

        The winners below are the best grid points, not a certificate
        of the optimum over the continuous parameter interval.
        A positive gap gives an exact counterexample to simply taking
        the better of the two Test 29 curves.
        """),
        mo.ui.table(summaries,selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_35_seven_feature_patterns.csv",
                    mimetype="text/csv",label="Download all 60 patterns"),
        mo.download(data=csv_bytes(comparisons),
                    filename="test_35_seven_feature_energy_comparisons.csv",
                    mimetype="text/csv",label="Download all 360 energy comparisons"),
    ])
    return


if __name__ == "__main__":
    app.run()
