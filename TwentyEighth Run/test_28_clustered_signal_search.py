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
    import random
    import math
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io, mo, random, math


@app.cell
def _(mo):
    mo.md(r"""
    # Test 28 · Search signals with repeated values

    Test 27 found no improvement over equal spacing in its sample.
    This run challenges that pattern using signals with repeated
    values and unequal adjacent gaps. These patterns can be missed
    by perturbations that preserve a strict ordering.

    On the six- and seven-feature controls, test 30 gap patterns
    per dimension at six energy budgets. The same centered
    four-value pattern is placed in both repeated groups, with
    zero signal on the singleton when present. All costs use exact
    fractions and every allowed support is optimized.

    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Why the computation covers all weights

    Use an orthonormal feature basis in prediction coordinates.
    A signal shifts the minimum-norm fit on a selected support by
    its projection onto that support's feature row span. The fit's
    change within the span is orthogonal to the missing signal.
    The best excess on a deficient support is therefore
    c + e times dist(v,U)^2 / norm(v)^2, where e is signal energy,
    v is the fixed direction, and c is the exact centered excess.

    The support audit below reconstructs centered fits and checks
    their weighted stationarity with exact fractions. The best
    full-rank ratio is always 14/9 after adding the signal.
    Its excess 5/9 supplies the constant candidate.

    The best excess is the minimum of these affine expressions.
    Their intersections split the energy interval into finitely
    many intervals. Testing an interior point identifies the
    minimizing expression throughout each interval. All endpoints,
    intersections, and costs are rational.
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
def _(Fraction, audit_dimension, math):
    results = []
    comparisons = []
    fractions = tuple(map(Fraction, ("1/80", "1/40", "1/20", "1/10", "1/4", "1/2")))
    gap_patterns = [
        (a,b,c)
        for a in range(4)
        for b in range(4)
        for c in range(4)
        if math.gcd(math.gcd(a,b),c)==1
    ]
    gap_patterns.sort(key=lambda gaps:(sum(gaps), gaps))
    chosen = gap_patterns[:30]
    assert (1,1,1) in chosen and (0,1,0) in chosen and len(chosen)==30
    support_total = 0

    for dimension in (6,7):
        supports, reject, project, inner, count, k, _, _, target = audit_dimension(dimension)
        assert k==4
        support_total += count
        tail = (Fraction(0),) if dimension%2 else ()
        saturation = Fraction(20) if dimension==6 else Fraction(21,2)

        def model(values):
            raw=tuple(values)*2+tail
            signal=project(raw)
            norm=inner(signal,signal)
            assert norm>0
            lines=[(target,Fraction(0),"best full-rank selection")]
            for selected,basis,centered in supports:
                remainder=reject(signal,basis)
                lines.append((centered,inner(remainder,remainder)/norm,
                              ";".join(str(i+1) for i in selected)))
            return lines,raw

        baseline_lines,_=model(tuple(map(Fraction,(-3,-1,1,3))))
        for gaps in chosen:
            values=[0]
            for gap in gaps:
                values.append(values[-1]+gap)
            mean=Fraction(sum(values),4)
            values=tuple(Fraction(v)-mean for v in values)
            lines,raw=model(values)
            name="gaps "+";".join(map(str,gaps))
            record={"dimension":dimension,"direction":name,
                    "raw_signal":";".join(map(str,raw)),
                    "repeated_values":len(set(values))<4,
                    "saturation_energy":str(saturation)}
            for scale in fractions:
                energy=scale*saturation
                baseline=1+min(c+energy*m for c,m,_ in baseline_lines)
                c,m,selected=min(lines,key=lambda row:(row[0]+energy*row[1],row[1]))
                ratio=1+c+energy*m
                assert 1<=ratio<=1+target
                if gaps==(1,1,1):
                    assert ratio==baseline
                record[f"ratio_at_fraction_{scale}"]=str(ratio)
                comparisons.append(
                    {"dimension":dimension,"direction":name,
                     "fraction_of_saturation":str(scale),"signal_energy":str(energy),
                     "exact_best_ratio":str(ratio),"equal_spacing_ratio":str(baseline),
                     "improvement_over_equal_spacing":str(ratio-baseline),
                     "active_support":selected}
                )
            results.append(record)
    summaries=[]
    for dimension in (6,7):
        for scale in fractions:
            group=[row for row in comparisons if row["dimension"]==dimension
                   and row["fraction_of_saturation"]==str(scale)]
            summaries.append(max(group,key=lambda row:Fraction(row["improvement_over_equal_spacing"])))
    assert len(results)==60 and len(comparisons)==360
    return results, comparisons, summaries, support_total


@app.cell
def _(Fraction, comparisons, csv, io, mo, results, summaries, support_total):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    improved=sum(Fraction(row["improvement_over_equal_spacing"])>0 for row in comparisons)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Exact comparisons completed

                Compared **30 gap patterns per dimension at six energies** in
                dimensions 6 and 7, using all **{support_total} allowed supports** across
                the six frames. **{improved} of 360 comparisons** beat
                equally spaced signals. A positive improvement identifies
                a counterexample to optimality at that energy.
                Otherwise the finite search supplies further evidence.
                """
            ),
            mo.ui.table(summaries,selection=None),
            mo.download(
                data=csv_bytes(results),
                filename="test_28_clustered_signal_results.csv",
                mimetype="text/csv",
                label="Download the 60 signal comparisons",
            ),
            mo.download(
                data=csv_bytes(comparisons),
                filename="test_28_all_energy_results.csv",
                mimetype="text/csv",
                label="Download all 360 exact results",
            ),
        ]
    )
    return


if __name__=="__main__":
    app.run()
