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
    import heapq
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, heapq, io, mo


@app.cell
def _(mo):
    mo.md(r"""
    # Test 36 · Certify the continuous seven-feature symmetric search

    Fix the nine-row equal-leverage control, balanced residual,
    orthonormal feature basis, and eight-row budget. Use signal
    (-1,-q,q,1) in both repeated groups and zero at the singleton.

    For 60 energy values from 1/4 to 69/40, this notebook bounds
    the largest best-selection ratio over **every q in [0,1]**.
    It uses exact fractions for support costs, interval upper bounds,
    attained lower bounds, and stopping decisions.

    We aim for a ratio bracket of width at most 1/10,000,000.
    If the interval budget is reached first, the wider valid bracket
    is reported. This certifies the symmetric family; arbitrary
    signals remain a further question.

    Run on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How the global bracket is certified

    For any deficient support, its exact cost has the form
    1+c+e(Aq²+Bq+C)/(1+q²). The coefficients are obtained from
    the squared distance of the signal to its selected feature span.
    We compute them exactly at q=0,1,-1 and verify them at q=1/2.
    The best full-rank excess is the constant 7/8.

    On an interval [l,r], write each quadratic numerator and the
    positive denominator in the degree-two Bernstein basis. The
    denominator coefficients are 1+l², 1+lr, and 1+r². The ratio
    lies between the smallest and largest coefficient ratios,
    because it is a weighted average with nonnegative weights.
    The largest coefficient ratio is therefore an upper bound for
    that support's cost throughout the interval.

    Taking the smallest such upper bound across supports bounds
    the best-selection ratio on the interval. Point evaluations
    give attained lower bounds. We repeatedly split the interval
    with the largest remaining upper bound. The largest interval
    bound and the best point value bracket the continuous optimum.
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

    def signal(_probe_q):
        return project((-1,-_probe_q,_probe_q,1)*2+(0,))

    constant=signal(Fraction(0))
    linear=tuple(b-a for a,b in zip(constant,signal(Fraction(1))))
    norm_factor=inner(constant,constant)
    assert inner(linear,linear)==norm_factor and inner(linear,constant)==0
    models={(Fraction(7,8),Fraction(0),Fraction(0),Fraction(0))}
    for _,basis,cost in supports:
        u=reject(constant,basis)
        v=reject(linear,basis)
        A=inner(v,v)/norm_factor
        B=2*inner(u,v)/norm_factor
        C=inner(u,u)/norm_factor
        assert A>=0 and C>=0
        for _probe_q in (Fraction(-1),Fraction(1),Fraction(1,2)):
            residual=reject(signal(_probe_q),basis)
            assert inner(residual,residual)/inner(signal(_probe_q),signal(_probe_q))==(A*_probe_q*_probe_q+B*_probe_q+C)/(1+_probe_q*_probe_q)
        models.add((cost,A,B,C))
    models=tuple(sorted(models))
    return models, support_count


@app.cell
def _(Fraction, heapq, models):
    def _compute_brackets(models):
        tolerance=Fraction(1,10_000_000)
        max_splits=2000

        def value(q,energy):
            return min(
                1+c+energy*(A*q*q+B*q+C)/(1+q*q)
                for c,A,B,C in models
            )

        def interval_upper(left,right,energy):
            # The bound applies to the support cost including its constant term.
            bounds=[]
            denominator=(1+left*left,1+left*right,1+right*right)
            for c,A,B,C in models:
                numerator=(
                    A*left*left+B*left+C,
                    A*left*right+B*(left+right)/2+C,
                    A*right*right+B*right+C,
                )
                bounds.append(1+c+energy*max(n/d for n,d in zip(numerator,denominator)))
            return min(bounds)

        results=[]
        for index in range(60):
            energy=Fraction(index+10,40)
            cache={}
            def sample(q):
                if q not in cache:
                    cache[q]=value(q,energy)
                return cache[q]

            pending=[]
            counter=0
            def push(left,right):
                nonlocal counter
                sample(left);sample(right);sample((left+right)/2)
                upper=interval_upper(left,right,energy)
                assert upper>=max(cache[left],cache[right],cache[(left+right)/2])
                heapq.heappush(pending,(-upper,counter,left,right))
                counter+=1

            push(Fraction(0),Fraction(1))
            sample(Fraction(1,3))
            best_q=max(cache,key=cache.get)
            lower=cache[best_q]
            splits=0
            while -pending[0][0]-lower>tolerance and splits<max_splits:
                _,_,left,right=heapq.heappop(pending)
                midpoint=(left+right)/2
                push(left,midpoint)
                push(midpoint,right)
                for q in (left,(left+midpoint)/2,midpoint,(midpoint+right)/2,right):
                    if sample(q)>lower:
                        lower=sample(q);best_q=q
                splits+=1
            upper=-pending[0][0]
            assert upper>=lower
            control=max(sample(Fraction(1,3)),sample(Fraction(1)))
            assert lower>=control
            results.append({
                "energy":str(energy),
                "attaining_q":str(best_q),
                "q_decimal":float(best_q),
                "exact_lower_bound":str(lower),
                "exact_upper_bound":str(upper),
                "lower_bound_decimal":float(lower),
                "upper_bound_decimal":float(upper),
                "bracket_width":str(upper-lower),
                "target_width_reached":upper-lower<=tolerance,
                "interval_splits":splits,
                "sampled_q_count":len(cache),
                "best_control_ratio":str(control),
            })

        assert len(results)==60
        test_one=next(row for row in results if row["energy"]=="1")
        q=Fraction(16,29)
        assert value(q,Fraction(1))==Fraction(60083,43880)
        assert Fraction(test_one["exact_upper_bound"])>=value(q,Fraction(1))
        return results,tolerance

    results, tolerance = _compute_brackets(models)
    return results, tolerance


@app.cell
def _(Fraction, csv, io, mo, models, results, support_count, tolerance):
    _buffer=io.StringIO()
    _writer=csv.DictWriter(_buffer,fieldnames=list(results[0]))
    _writer.writeheader()
    _writer.writerows(results)
    _complete=sum(row["target_width_reached"] for row in results)
    _one=next(row for row in results if row["energy"]=="1")
    mo.vstack([
        mo.md(f"""
        ## Certified brackets computed

        Converted all **{support_count} supports** into **{len(models)}
        distinct rational cost functions**. **{_complete} of 60** energies
        reached the target width {tolerance}.

        At energy 1, the continuous symmetric optimum lies between
        **{_one["lower_bound_decimal"]:.10f}** and
        **{_one["upper_bound_decimal"]:.10f}**.
        The attaining parameter for the lower bound is approximately
        **{_one["q_decimal"]:.9f}**.

        The ratio bracket is certified over the entire parameter interval.
        The reported parameter is an evaluated candidate; its decimal
        precision does not assert uniqueness or a parameter error bound.
        """),
        mo.ui.table([results[i] for i in (0,10,20,30,40,50,59)],selection=None),
        mo.download(
            data=_buffer.getvalue().encode("utf-8"),
            filename="test_36_continuous_seven_feature_brackets.csv",
            mimetype="text/csv",
            label="Download 60 certified continuous brackets",
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
