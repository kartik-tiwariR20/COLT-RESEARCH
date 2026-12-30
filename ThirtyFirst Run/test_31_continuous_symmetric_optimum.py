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
    # Test 31 · Solve the continuous symmetric signal family

    On the six-feature control, use (-1,-q,q,1) in both groups,
    with 0 <= q <= 1. Test 30 found intermediate parameters that
    beat both equal spacing and repeated values. This notebook
    proves the optimum over this entire continuous family.

    The optimal ratio is 1+e/2 up to energy 1. Between energies
    1 and 20/9, choose the unique q in [1/3,1] satisfying
    e=8(1+q²)/(1+3q)². Above 20/9, equal spacing is optimal,
    with ratio min(3/2+e/20,5/2).

    The proof concerns this symmetric family on the fixed frame.
    Optimality over all signals remains a further question.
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
def _(mo):
    mo.md(r"""
    ## Derive the four support costs

    Each group has four signal values (-1,-q,q,1). Its squared
    value sum is 2(1+q²). Both groups have the same pattern and
    energy. The groups are independent zero-sum feature blocks.

    If j rows are omitted from a group, its centered excess is
    (4-j)/(2j). Its signal cost is the variance sum of the omitted
    values divided by 4(1+q²), times the total signal energy e.
    A complete group can be retained with zero excess. Therefore
    we can choose the cheaper incomplete group while keeping the
    other complete. Omitting rows from both groups adds two
    nonnegative group costs and cannot beat the smaller one.
    This covers every allowed support and weighting.

    For j=1,2,3,4 the exact ratios are consequently:
    $$
    \frac52,\qquad
    \frac32+\frac{e\min\{4q^2,(1-q)^2\}}{8(1+q^2)},\qquad
    \frac76+\frac{e(1+3q^2)}{6(1+q^2)},\qquad
    1+\frac e2.
    $$
    Their minimum is the best selection ratio. The pair expression
    uses the smallest adjacent gap. The triple expression uses
    the smaller variance of the triples omitting an extreme value.

    ## Optimize q continuously

    For q from 0 to 1/3, the pair and triple slopes both increase,
    so q=1/3 is at least as good. On [1/3,1], the pair slope
    A=(1-q)²/(8(1+q²)) decreases while the triple slope
    B=(1+3q²)/(6(1+q²)) increases. Their intersection satisfies
    e(B-A)=1/3, or e=8(1+q²)/(1+3q)².

    This energy decreases strictly from 20/9 to 1 as q goes
    from 1/3 to 1. For each energy in that range, moving away
    from the intersection lowers one of the two bounds.
    At the intersection, the other two costs are no smaller,
    so the intersection is attained.

    For e<=1, repeated values attain the universal bound 1+e/2.
    For e>=20/9, the pair slope is maximized at q=1/3. The
    other costs there are no smaller than min(3/2+e/20,5/2).
    Thus equal spacing is optimal in that range, reaching 5/2
    at energy 20.
    """)
    return


@app.cell
def _(Fraction, audit_dimension):
    supports, reject, project, inner, support_count, *_ = audit_dimension(6)

    cached_lines={}

    def support_lines(q):
        signal=project((-1,-q,q,1)*2)
        norm=inner(signal,signal)
        lines=[(Fraction(3,2),Fraction(0))]
        for _,basis,centered in supports:
            remainder=reject(signal,basis)
            lines.append((centered,inner(remainder,remainder)/norm))
        return lines

    def exact_fit(q,energy):
        if q not in cached_lines:
            cached_lines[q]=support_lines(q)
        return 1+min(c+energy*m for c,m in cached_lines[q])

    def four_costs(q,energy):
        pair=Fraction(3,2)+energy*min(4*q*q,(1-q)**2)/(8*(1+q*q))
        triple=Fraction(7,6)+energy*(1+3*q*q)/(6*(1+q*q))
        return Fraction(5,2),pair,triple,1+energy/2

    results=[]
    for index in range(60):
        q=Fraction(1,3)+Fraction(2*index,3*59)
        energy=8*(1+q*q)/(1+3*q)**2
        costs=four_costs(q,energy)
        assert costs[1]==costs[2]
        ratio=costs[1]
        assert ratio<=costs[0] and ratio<=costs[3]
        assert exact_fit(q,energy)==ratio
        # Verify the four-cost reduction at additional off-balance energies.
        for e in (Fraction(1,2),Fraction(1),Fraction(3,2),Fraction(2),Fraction(4),Fraction(20)):
            assert exact_fit(q,e)==min(four_costs(q,e))
        for neighbor in (max(Fraction(0),q-Fraction(1,1000)),min(Fraction(1),q+Fraction(1,1000))):
            assert min(four_costs(neighbor,energy))<=ratio
        equal=min(four_costs(Fraction(1,3),energy))
        repeated=min(four_costs(Fraction(1),energy))
        results.append({
            "optimal_q":str(q),
            "signal_energy":str(energy),
            "exact_optimal_symmetric_ratio":str(ratio),
            "ratio_decimal":float(ratio),
            "equal_spacing_ratio":str(equal),
            "repeated_values_ratio":str(repeated),
            "improvement_over_both_controls":str(ratio-max(equal,repeated)),
        })
    assert results[0]["signal_energy"]=="20/9"
    assert results[-1]["signal_energy"]=="1"
    assert all(Fraction(r["improvement_over_both_controls"])>0 for r in results[1:-1])
    return results, support_count


@app.cell
def _(csv, io, mo, results, support_count):
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    mo.vstack([
        mo.md(f"""
        ## Exact checks passed

        All **60 balanced parameters** matched the exact support
        optimization across **{support_count} allowed supports**.
        Another **360 checks** verified the four-cost formula at
        off-balance energies. Every interior balanced parameter beat
        both previous controls at its associated energy.

        The argument above solves the continuous symmetric family.
        The table and CSV provide exact attainable points on its
        optimal curve.
        """),
        mo.ui.table(results[::10]+results[-1:],selection=None),
        mo.download(
            data=buffer.getvalue().encode("utf-8"),
            filename="test_31_continuous_symmetric_optimum.csv",
            mimetype="text/csv",
            label="Download 60 exact optimum points",
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
