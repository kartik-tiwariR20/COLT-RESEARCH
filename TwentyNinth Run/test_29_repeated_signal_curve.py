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
    # Test 29 · Exact curve for the repeated-value counterexample

    Test 28 found that repeated signal values can beat equal spacing
    on the six-feature control. Here we calculate both curves exactly
    on the energy interval from 0 to 20, including all changes of the
    best training support.

    Keep the same eight-row equal-leverage frame, balanced residual,
    orthonormal feature basis, and seven-row training budget.
    Compare the centered group values **(-1,-1,1,1)** with
    **(-3,-1,1,3)**. Use the same pattern in both four-row groups.
    Signal energy accounts for each pattern's scale.

    We export 60 samples, exact curve segments, and the intervals
    where one pattern wins. Run all cells on molab CPU.
    No input files or NumPy are needed.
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
    supports, reject, project, inner, support_count, *_ = audit_dimension(6)
    maximum_energy = Fraction(20)

    def support_lines(pattern):
        signal = project(pattern * 2)
        norm = inner(signal, signal)
        costs = {(Fraction(3, 2), Fraction(0)): "best full-rank selection"}
        for selected, basis, centered in supports:
            missed = reject(signal, basis)
            costs.setdefault(
                (centered, inner(missed, missed)/norm),
                ";".join(str(index+1) for index in selected),
            )
        return costs

    models = {
        "repeated values": support_lines((-1, -1, 1, 1)),
        "equal spacing": support_lines((-3, -1, 1, 3)),
    }

    def best_line(model, point):
        return min(model, key=lambda line: (line[0]+point*line[1], line[1]))

    def intersections(lines, left, right):
        points = {left, right}
        lines = list(lines)
        for i, (c, m) in enumerate(lines):
            for d, n in lines[i+1:]:
                if m != n:
                    cross = (d-c)/(m-n)
                    if left < cross < right:
                        points.add(cross)
        return sorted(points)

    segments = []
    for name, model in models.items():
        points = intersections(model, Fraction(0), maximum_energy)
        local = []
        for left, right in zip(points, points[1:]):
            c, m = best_line(model, (left+right)/2)
            if local and (local[-1]["intercept"],local[-1]["slope"]) == (c,m):
                local[-1]["right"] = right
            else:
                local.append(dict(name=name,left=left,right=right,intercept=c,slope=m))
        for first, second in zip(local,local[1:]):
            joint = first["right"]
            assert joint == second["left"]
            assert first["intercept"]+joint*first["slope"] == second["intercept"]+joint*second["slope"]
            assert first["slope"] > second["slope"]
        segments.extend(local)

    comparison_points = {Fraction(0),maximum_energy}
    for segment in segments:
        comparison_points.update((segment["left"],segment["right"]))
    ordered = sorted(comparison_points)
    for left,right in zip(ordered,ordered[1:]):
        midpoint = (left+right)/2
        a,b = [best_line(model,midpoint) for model in models.values()]
        if a[1] != b[1]:
            cross = (b[0]-a[0])/(a[1]-b[1])
            if left < cross < right:
                comparison_points.add(cross)

    interval_rows = []
    ordered = sorted(comparison_points)
    for left,right in zip(ordered,ordered[1:]):
        point=(left+right)/2
        a,b=[best_line(model,point) for model in models.values()]
        difference=a[0]+point*a[1]-b[0]-point*b[1]
        winner="tie" if difference==0 else "repeated values" if difference>0 else "equal spacing"
        if interval_rows and interval_rows[-1]["winner_inside_interval"]==winner:
            interval_rows[-1]["energy_to"]=str(right)
        else:
            interval_rows.append({
                "energy_from":str(left),"energy_to":str(right),
                "winner_inside_interval":winner,
            })

    def ratio(name, energy):
        c,m=best_line(models[name],energy)
        return 1+c+energy*m

    points = sorted({Fraction(20*i,58) for i in range(59)} | {Fraction(1)})
    assert len(points)==60
    results=[]
    for energy in points:
        repeated=ratio("repeated values",energy)
        spaced=ratio("equal spacing",energy)
        results.append({
            "energy":str(energy),
            "repeated_values_ratio":str(repeated),
            "equal_spacing_ratio":str(spaced),
            "improvement_over_equal_spacing":str(repeated-spaced),
            "better_of_the_two_ratio":str(max(repeated,spaced)),
        })
    assert ratio("repeated values",Fraction(1))==Fraction(3,2)
    assert ratio("equal spacing",Fraction(1))==Fraction(41,30)
    assert ratio("equal spacing",Fraction(20))==Fraction(5,2)
    segment_rows = [{
        "pattern":row["name"],"energy_from":str(row["left"]),"energy_to":str(row["right"]),
        "ratio_intercept":str(1+row["intercept"]),"ratio_slope":str(row["slope"]),
        "representative_support":models[row["name"]][(row["intercept"],row["slope"])],
    } for row in segments]
    return results, segment_rows, interval_rows, support_count


@app.cell
def _(csv, io, mo, results, segment_rows, interval_rows, support_count):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    mo.vstack([
        mo.md(f"""
        ## Exact curves verified

        Both patterns were optimized over all **{support_count} supports**.
        At energy 1, repeated values give **3/2** and equal spacing gives
        **41/30**, reproducing Test 28's improvement of **2/15**.

        The first table identifies the winner inside each energy interval.
        Boundary values are given by the exact segment formulas.
        """),
        mo.ui.table(interval_rows,selection=None),
        mo.ui.table(segment_rows,selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_29_energy_samples.csv",mimetype="text/csv",
                    label="Download 60 exact samples"),
        mo.download(data=csv_bytes(segment_rows),
                    filename="test_29_exact_segments.csv",mimetype="text/csv",
                    label="Download exact curve segments"),
        mo.download(data=csv_bytes(interval_rows),
                    filename="test_29_winning_intervals.csv",mimetype="text/csv",
                    label="Download winning energy intervals"),
    ])
    return


if __name__ == "__main__":
    app.run()
