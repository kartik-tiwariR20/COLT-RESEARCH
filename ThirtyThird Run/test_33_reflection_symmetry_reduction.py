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
    from fractions import Fraction
    from itertools import combinations

    return Fraction, combinations, csv, io, mo, random


@app.cell
def _(mo):
    mo.md(r"""
    # Test 33 · A proof reduction for arbitrary six-feature signals

    Test 32 found no asymmetric direction beating the symmetric family.
    This notebook proves a smaller step toward global optimality:
    each four-row group's signal can be made reflection symmetric,
    preserving its energy, without lowering the best selection ratio.

    The two groups may still have different energies and different
    shapes. Those remaining choices need a separate argument.

    We check the reduction exactly on 60 signal pairs at six energies,
    using every omitted subset inside each independent feature block.
    Run all cells on molab CPU. No input files are needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Reflection reduces the shape of one group

    The feature space of the six-feature control consists of two
    independent four-row, zero-sum blocks. Permuting the values within
    a block preserves its best selection costs. Sort a centered block's
    four values and denote its adjacent gaps by a,b,c >= 0.

    Replace its gaps by t,b,t, where t=(a+c)/2, and center the resulting
    values. The new block is reflection symmetric. The original sum of
    squared values minus the new one is (a-c)²/4, so its energy decreases.

    For one omitted row, the omitted values have zero variance.
    For two omitted rows, the smallest variance sum is
    min(a,b,c)²/2. After the replacement it is min(t,b)²/2,
    which is no smaller. For three omitted rows, the smallest
    variance sum is (2/3)(h²+hb+b²), where h=min(a,c).
    Replacing h by t cannot decrease it.

    If the block has nonzero energy, scale the replacement up to
    restore its original energy. This only increases the two- and
    three-omission variance sums. For four omissions, the variance
    is the block energy, which is preserved. A zero block stays zero.

    ## 2. Why the replacement makes the instance at least as hard

    When j rows are omitted from a block, the exact excess is
    (4-j)/(2j) plus one eighth of the variance sum of the omitted
    signal values. Retaining a whole block gives zero excess with
    appropriate weights. The model's minimum norm convention agrees
    with the prediction norm because the feature basis is orthonormal.

    Every allowed selection omits at least one row. Its total excess
    is a sum of nonnegative block excesses, so the best selection
    keeps one block complete and uses the cheapest incomplete fit on
    the other. The exact ratio is one plus the minimum of the two
    blocks' four omission-count costs.

    The replacement increases or preserves each block's minimized
    cost for each omission count. Therefore it increases or preserves
    the best selection ratio at the same total signal energy.
    This proves that an extremal signal can be sought among pairs
    of centered reflection-symmetric blocks.
    """)
    return


@app.cell
def _(Fraction, combinations, random):
    def centered(values):
        mean=Fraction(sum(values),len(values))
        return tuple(Fraction(value)-mean for value in values)

    def variance(values):
        values=centered(values)
        return sum(value*value for value in values)

    def omitted_variances(values):
        return tuple(
            min(variance(tuple(values[i] for i in selected))
                for selected in combinations(range(4),count))
            for count in range(1,5)
        )

    def transform(values):
        values=tuple(sorted(centered(values)))
        a,b,c=(values[i+1]-values[i] for i in range(3))
        t=(a+c)/2
        replacement=centered((0,t,t+b,2*t+b))
        original_norm=variance(values)
        replacement_norm=variance(replacement)
        assert original_norm-replacement_norm==(a-c)**2/4
        original=omitted_variances(values)
        raw_new=omitted_variances(replacement)
        assert original[1]==min(a,b,c)**2/2
        assert original[2]==Fraction(2,3)*(min(a,c)**2+min(a,c)*b+b*b)
        assert raw_new[1]==min(t,b)**2/2
        assert raw_new[2]==Fraction(2,3)*(t*t+t*b+b*b)
        if original_norm:
            assert replacement_norm>0
            multiplier=original_norm/replacement_norm
        else:
            multiplier=Fraction(1)
        # Only the squared rescaling enters the costs, so all numbers stay rational.
        scaled_new=tuple(value*multiplier for value in raw_new)
        assert all(after>=before for before,after in zip(original,scaled_new))
        assert original[3]==scaled_new[3]==original_norm
        return original_norm,original,scaled_new

    rng=random.Random(3306)
    signals=[
        ((-3,-1,1,3),(-3,-1,1,3)),
        ((-1,-1,1,1),(-1,-1,1,1)),
        ((0,0,0,0),(-3,-1,1,3)),
        ((-5,-4,0,9),(-7,-1,3,5)),
    ]
    while len(signals)<60:
        signals.append(tuple(tuple(rng.randint(-12,12) for _ in range(4)) for _ in range(2)))

    energies=tuple(map(Fraction,("1/2","1","3/2","5/3","2","4")))
    comparisons=[]
    results=[]
    for index,groups in enumerate(signals,1):
        blocks=[transform(group) for group in groups]
        total_norm=sum(block[0] for block in blocks)
        assert total_norm>0
        record={"signal_id":index,"raw_groups":" | ".join(";".join(map(str,g)) for g in groups)}
        for energy in energies:
            # At normalized energy e the squared scale is 8e / total_norm.
            # Multiplication by row mass 1/8 leaves e / total_norm in each cost.
            old_costs=[]
            new_costs=[]
            for _,before,after in blocks:
                for count in range(1,5):
                    intercept=Fraction(4-count,2*count)
                    old_costs.append(intercept+energy*before[count-1]/total_norm)
                    new_costs.append(intercept+energy*after[count-1]/total_norm)
            before=1+min(old_costs)
            after=1+min(new_costs)
            assert after>=before
            record[f"ratio_gain_at_energy_{energy}"]=str(after-before)
            comparisons.append({
                "signal_id":index,"energy":str(energy),
                "original_ratio":str(before),"symmetric_replacement_ratio":str(after),
                "exact_gain":str(after-before),
            })
        results.append(record)
    assert len(results)==60 and len(comparisons)==360
    return results,comparisons


@app.cell
def _(Fraction, comparisons, csv, io, mo, results):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    strict=sum(Fraction(row["exact_gain"])>0 for row in comparisons)
    largest=max(comparisons,key=lambda row:Fraction(row["exact_gain"]))
    mo.vstack([
        mo.md(f"""
        ## Exact reduction checks passed

        All **360 comparisons** preserved or increased the best-selection
        ratio. **{strict} comparisons** gave a strict increase. The largest
        sampled gain was **{largest["exact_gain"]}** at energy
        **{largest["energy"]}**.

        The proof covers arbitrary real signals on this fixed frame.
        The checks verify its variance formulas and energy normalization.
        Equality of the shapes and energies across the two groups is
        still to be established or disproved.
        """),
        mo.ui.table(sorted(comparisons,key=lambda row:Fraction(row["exact_gain"]),reverse=True)[:10],
                    selection=None),
        mo.download(data=csv_bytes(results),
                    filename="test_33_reflection_reduction_signals.csv",
                    mimetype="text/csv",label="Download 60 signal checks"),
        mo.download(data=csv_bytes(comparisons),
                    filename="test_33_reflection_reduction_comparisons.csv",
                    mimetype="text/csv",label="Download all 360 comparisons"),
    ])
    return


if __name__ == "__main__":
    app.run()
