# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo>=0.15"]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import io
    import random
    from fractions import Fraction

    import marimo as mo

    return Fraction, csv, io, mo, random


@app.cell
def _(mo):
    mo.md(r"""
    # Run 52 · Independent positivity replay of the four-formula certificate

    Run 51 replayed the odd-energy polynomial proof. This notebook
    replays the seven-feature support-cost certificate from Run 38,
    using Bernstein coefficients instead of endpoint-and-vertex minima.

    A frozen copy of all 224 interval witnesses is embedded here.
    We reconstruct their differences from the original support cost
    and the named candidate. Exact Bernstein coefficients verify
    nonnegativity over every interval. We then cross-check the
    four-formula minimum against all 112 frozen cost functions
    at 60 exact parameter-and-energy pairs.

    This validates the frozen certificate and its algebraic consequences.
    Support enumeration and cost derivation remain the inputs established
    by Run 38; this replay does not independently re-enumerate them.
    Run on CPU. No input files are needed.
    """)
    return


@app.cell
def _():
    # interval endpoints, model id, support intercept and quadratic
    # slope numerator, and the candidate that dominates this support.
    frozen_witnesses = (('0', '1/3', 1, '0', '1/2', '0', '1/2', 'complete group'), ('0', '1/3', 2, '1/8', '1/6', '0', '1/2', 'three omissions'), ('0', '1/3', 3, '1/8', '1/2', '0', '1/6', 'three omissions'), ('0', '1/3', 4, '1/8', '19/28', '0', '1', 'complete group'), ('0', '1/3', 5, '1/8', '1', '0', '19/28', 'complete group'), ('0', '1/3', 6, '7/29', '1/3', '0', '1', 'complete group'), ('0', '1/3', 7, '7/29', '11/29', '0', '1', 'complete group'), ('0', '1/3', 8, '7/29', '59/87', '-2/87', '59/87', 'complete group'), ('0', '1/3', 9, '7/29', '59/87', '2/87', '59/87', 'complete group'), ('0', '1/3', 10, '7/29', '1', '0', '1/3', 'three omissions'), ('0', '1/3', 11, '7/29', '1', '0', '11/29', 'three omissions'), ('0', '1/3', 12, '2/7', '1', '0', '1', 'complete group'), ('0', '1/3', 13, '7/20', '0', '0', '1/2', 'three omissions'), ('0', '1/3', 14, '7/20', '1/8', '-1/4', '1/8', 'two omissions'), ('0', '1/3', 15, '7/20', '1/8', '1/4', '1/8', 'two omissions'), ('0', '1/3', 16, '7/20', '1/2', '0', '0', 'two omissions'), ('0', '1/3', 17, '7/20', '1/2', '0', '1', 'complete group'), ('0', '1/3', 18, '7/20', '13/20', '-1/5', '13/20', 'complete group'), ('0', '1/3', 19, '7/20', '13/20', '1/5', '13/20', 'complete group'), ('0', '1/3', 20, '7/20', '1', '0', '1/2', 'complete group'), ('0', '1/3', 21, '14/31', '11/62', '0', '1', 'complete group'), ('0', '1/3', 22, '14/31', '73/248', '-29/124', '161/248', 'complete group'), ('0', '1/3', 23, '14/31', '73/248', '29/124', '161/248', 'complete group'), ('0', '1/3', 24, '14/31', '89/248', '-21/124', '161/248', 'complete group'), ('0', '1/3', 25, '14/31', '89/248', '21/124', '161/248', 'complete group'), ('0', '1/3', 26, '14/31', '1/2', '0', '21/31', 'complete group'), ('0', '1/3', 27, '14/31', '161/248', '-29/124', '73/248', 'three omissions'), ('0', '1/3', 28, '14/31', '161/248', '-21/124', '89/248', 'three omissions'), ('0', '1/3', 29, '14/31', '161/248', '21/124', '89/248', 'three omissions'), ('0', '1/3', 30, '14/31', '161/248', '29/124', '73/248', 'three omissions'), ('0', '1/3', 31, '14/31', '21/31', '0', '1/2', 'complete group'), ('0', '1/3', 32, '14/31', '1', '0', '11/62', 'three omissions'), ('0', '1/3', 33, '1/2', '2/3', '0', '1', 'complete group'), ('0', '1/3', 34, '1/2', '1', '0', '2/3', 'complete group'), ('0', '1/3', 35, '7/11', '0', '0', '1', 'complete group'), ('0', '1/3', 36, '7/11', '13/88', '-9/44', '57/88', 'complete group'), ('0', '1/3', 37, '7/11', '13/88', '9/44', '57/88', 'complete group'), ('0', '1/3', 38, '7/11', '1/4', '-1/2', '1/4', 'two omissions'), ('0', '1/3', 39, '7/11', '1/4', '0', '15/44', 'three omissions'), ('0', '1/3', 40, '7/11', '1/4', '1/2', '1/4', 'three omissions'), ('0', '1/3', 41, '7/11', '15/44', '-7/22', '15/44', 'three omissions'), ('0', '1/3', 42, '7/11', '15/44', '0', '1/4', 'three omissions'), ('0', '1/3', 43, '7/11', '15/44', '7/22', '15/44', 'three omissions'), ('0', '1/3', 44, '7/11', '1/2', '0', '1/2', 'complete group'), ('0', '1/3', 45, '7/11', '57/88', '-9/44', '13/88', 'two omissions'), ('0', '1/3', 46, '7/11', '57/88', '9/44', '13/88', 'two omissions'), ('0', '1/3', 47, '7/11', '1', '0', '0', 'two omissions'), ('0', '1/3', 48, '5/7', '1/3', '0', '1', 'complete group'), ('0', '1/3', 49, '5/7', '2/3', '0', '2/3', 'complete group'), ('0', '1/3', 50, '5/7', '1', '0', '1/3', 'three omissions'), ('0', '1/3', 51, '7/8', '0', '0', '0', 'full rank'), ('0', '1/3', 52, '7/8', '1/2', '0', '7/12', 'complete group'), ('0', '1/3', 53, '7/8', '7/12', '0', '1/2', 'complete group'), ('0', '1/3', 54, '13/14', '1/2', '0', '1', 'complete group'), ('0', '1/3', 55, '13/14', '5/8', '-1/4', '5/8', 'complete group'), ('0', '1/3', 56, '13/14', '5/8', '1/4', '5/8', 'complete group'), ('0', '1/3', 57, '13/14', '1', '0', '1/2', 'complete group'), ('0', '1/3', 58, '35/37', '13/74', '-2/37', '43/74', 'complete group'), ('0', '1/3', 59, '35/37', '13/74', '2/37', '43/74', 'complete group'), ('0', '1/3', 60, '35/37', '15/74', '0', '1/2', 'three omissions'), ('0', '1/3', 61, '35/37', '23/74', '0', '1/2', 'three omissions'), ('0', '1/3', 62, '35/37', '1/2', '0', '15/74', 'three omissions'), ('0', '1/3', 63, '35/37', '1/2', '0', '23/74', 'three omissions'), ('0', '1/3', 64, '35/37', '43/74', '-2/37', '13/74', 'three omissions'), ('0', '1/3', 65, '35/37', '43/74', '2/37', '13/74', 'three omissions'), ('0', '1/3', 66, '14/13', '0', '0', '15/26', 'complete group'), ('0', '1/3', 67, '14/13', '1/13', '0', '1/2', 'three omissions'), ('0', '1/3', 68, '14/13', '15/104', '-15/52', '15/104', 'two omissions'), ('0', '1/3', 69, '14/13', '15/104', '-7/52', '31/104', 'three omissions'), ('0', '1/3', 70, '14/13', '15/104', '7/52', '31/104', 'three omissions'), ('0', '1/3', 71, '14/13', '15/104', '15/52', '15/104', 'two omissions'), ('0', '1/3', 72, '14/13', '31/104', '-7/52', '15/104', 'two omissions'), ('0', '1/3', 73, '14/13', '31/104', '7/52', '15/104', 'two omissions'), ('0', '1/3', 74, '14/13', '1/2', '0', '1/13', 'two omissions'), ('0', '1/3', 75, '14/13', '15/26', '0', '0', 'two omissions'), ('0', '1/3', 76, '8/7', '1/6', '0', '1', 'complete group'), ('0', '1/3', 77, '8/7', '7/24', '-1/4', '5/8', 'complete group'), ('0', '1/3', 78, '8/7', '7/24', '1/4', '5/8', 'complete group'), ('0', '1/3', 79, '8/7', '1/2', '0', '2/3', 'complete group'), ('0', '1/3', 80, '8/7', '5/8', '-1/4', '7/24', 'three omissions'), ('0', '1/3', 81, '8/7', '5/8', '1/4', '7/24', 'three omissions'), ('0', '1/3', 82, '8/7', '2/3', '0', '1/2', 'complete group'), ('0', '1/3', 83, '8/7', '1', '0', '1/6', 'three omissions'), ('0', '1/3', 84, '7/5', '0', '0', '0', 'full rank'), ('0', '1/3', 85, '7/5', '0', '0', '4/15', 'three omissions'), ('0', '1/3', 86, '7/5', '1/15', '-2/15', '1/15', 'full rank'), ('0', '1/3', 87, '7/5', '1/15', '2/15', '1/15', 'two omissions'), ('0', '1/3', 88, '7/5', '4/15', '0', '0', 'full rank'), ('0', '1/3', 89, '11/7', '0', '0', '1', 'complete group'), ('0', '1/3', 90, '11/7', '1/8', '-1/4', '5/8', 'complete group'), ('0', '1/3', 91, '11/7', '1/8', '1/4', '5/8', 'complete group'), ('0', '1/3', 92, '11/7', '1/4', '-1/2', '1/4', 'two omissions'), ('0', '1/3', 93, '11/7', '1/4', '0', '1/4', 'three omissions'), ('0', '1/3', 94, '11/7', '1/4', '1/2', '1/4', 'three omissions'), ('0', '1/3', 95, '11/7', '1/2', '0', '1/2', 'complete group'), ('0', '1/3', 96, '11/7', '5/8', '-1/4', '1/8', 'two omissions'), ('0', '1/3', 97, '11/7', '5/8', '1/4', '1/8', 'two omissions'), ('0', '1/3', 98, '11/7', '1', '0', '0', 'two omissions'), ('0', '1/3', 99, '31/14', '1/2', '0', '1/2', 'complete group'), ('0', '1/3', 100, '17/7', '1/6', '0', '1/2', 'three omissions'), ('0', '1/3', 101, '17/7', '1/2', '0', '1/6', 'three omissions'), ('0', '1/3', 102, '20/7', '0', '0', '1/2', 'three omissions'), ('0', '1/3', 103, '20/7', '1/8', '-1/4', '1/8', 'two omissions'), ('0', '1/3', 104, '20/7', '1/8', '1/4', '1/8', 'two omissions'), ('0', '1/3', 105, '20/7', '1/2', '0', '0', 'two omissions'), ('0', '1/3', 106, '7/2', '0', '0', '1/2', 'three omissions'), ('0', '1/3', 107, '7/2', '1/8', '-1/4', '1/8', 'two omissions'), ('0', '1/3', 108, '7/2', '1/8', '1/4', '1/8', 'two omissions'), ('0', '1/3', 109, '7/2', '1/6', '0', '1/2', 'three omissions'), ('0', '1/3', 110, '7/2', '1/2', '0', '0', 'two omissions'), ('0', '1/3', 111, '7/2', '1/2', '0', '1/6', 'three omissions'), ('0', '1/3', 112, '7/2', '1/2', '0', '1/2', 'complete group'), ('1/3', '1', 1, '0', '1/2', '0', '1/2', 'complete group'), ('1/3', '1', 2, '1/8', '1/6', '0', '1/2', 'three omissions'), ('1/3', '1', 3, '1/8', '1/2', '0', '1/6', 'three omissions'), ('1/3', '1', 4, '1/8', '19/28', '0', '1', 'complete group'), ('1/3', '1', 5, '1/8', '1', '0', '19/28', 'complete group'), ('1/3', '1', 6, '7/29', '1/3', '0', '1', 'complete group'), ('1/3', '1', 7, '7/29', '11/29', '0', '1', 'complete group'), ('1/3', '1', 8, '7/29', '59/87', '-2/87', '59/87', 'complete group'), ('1/3', '1', 9, '7/29', '59/87', '2/87', '59/87', 'complete group'), ('1/3', '1', 10, '7/29', '1', '0', '1/3', 'three omissions'), ('1/3', '1', 11, '7/29', '1', '0', '11/29', 'three omissions'), ('1/3', '1', 12, '2/7', '1', '0', '1', 'complete group'), ('1/3', '1', 13, '7/20', '0', '0', '1/2', 'two omissions'), ('1/3', '1', 14, '7/20', '1/8', '-1/4', '1/8', 'two omissions'), ('1/3', '1', 15, '7/20', '1/8', '1/4', '1/8', 'two omissions'), ('1/3', '1', 16, '7/20', '1/2', '0', '0', 'two omissions'), ('1/3', '1', 17, '7/20', '1/2', '0', '1', 'complete group'), ('1/3', '1', 18, '7/20', '13/20', '-1/5', '13/20', 'complete group'), ('1/3', '1', 19, '7/20', '13/20', '1/5', '13/20', 'complete group'), ('1/3', '1', 20, '7/20', '1', '0', '1/2', 'complete group'), ('1/3', '1', 21, '14/31', '11/62', '0', '1', 'complete group'), ('1/3', '1', 22, '14/31', '73/248', '-29/124', '161/248', 'three omissions'), ('1/3', '1', 23, '14/31', '73/248', '29/124', '161/248', 'complete group'), ('1/3', '1', 24, '14/31', '89/248', '-21/124', '161/248', 'three omissions'), ('1/3', '1', 25, '14/31', '89/248', '21/124', '161/248', 'complete group'), ('1/3', '1', 26, '14/31', '1/2', '0', '21/31', 'complete group'), ('1/3', '1', 27, '14/31', '161/248', '-29/124', '73/248', 'three omissions'), ('1/3', '1', 28, '14/31', '161/248', '-21/124', '89/248', 'three omissions'), ('1/3', '1', 29, '14/31', '161/248', '21/124', '89/248', 'three omissions'), ('1/3', '1', 30, '14/31', '161/248', '29/124', '73/248', 'three omissions'), ('1/3', '1', 31, '14/31', '21/31', '0', '1/2', 'complete group'), ('1/3', '1', 32, '14/31', '1', '0', '11/62', 'three omissions'), ('1/3', '1', 33, '1/2', '2/3', '0', '1', 'complete group'), ('1/3', '1', 34, '1/2', '1', '0', '2/3', 'complete group'), ('1/3', '1', 35, '7/11', '0', '0', '1', 'complete group'), ('1/3', '1', 36, '7/11', '13/88', '-9/44', '57/88', 'two omissions'), ('1/3', '1', 37, '7/11', '13/88', '9/44', '57/88', 'complete group'), ('1/3', '1', 38, '7/11', '1/4', '-1/2', '1/4', 'two omissions'), ('1/3', '1', 39, '7/11', '1/4', '0', '15/44', 'two omissions'), ('1/3', '1', 40, '7/11', '1/4', '1/2', '1/4', 'three omissions'), ('1/3', '1', 41, '7/11', '15/44', '-7/22', '15/44', 'two omissions'), ('1/3', '1', 42, '7/11', '15/44', '0', '1/4', 'two omissions'), ('1/3', '1', 43, '7/11', '15/44', '7/22', '15/44', 'three omissions'), ('1/3', '1', 44, '7/11', '1/2', '0', '1/2', 'complete group'), ('1/3', '1', 45, '7/11', '57/88', '-9/44', '13/88', 'two omissions'), ('1/3', '1', 46, '7/11', '57/88', '9/44', '13/88', 'three omissions'), ('1/3', '1', 47, '7/11', '1', '0', '0', 'two omissions'), ('1/3', '1', 48, '5/7', '1/3', '0', '1', 'complete group'), ('1/3', '1', 49, '5/7', '2/3', '0', '2/3', 'complete group'), ('1/3', '1', 50, '5/7', '1', '0', '1/3', 'three omissions'), ('1/3', '1', 51, '7/8', '0', '0', '0', 'full rank'), ('1/3', '1', 52, '7/8', '1/2', '0', '7/12', 'complete group'), ('1/3', '1', 53, '7/8', '7/12', '0', '1/2', 'complete group'), ('1/3', '1', 54, '13/14', '1/2', '0', '1', 'complete group'), ('1/3', '1', 55, '13/14', '5/8', '-1/4', '5/8', 'complete group'), ('1/3', '1', 56, '13/14', '5/8', '1/4', '5/8', 'complete group'), ('1/3', '1', 57, '13/14', '1', '0', '1/2', 'complete group'), ('1/3', '1', 58, '35/37', '13/74', '-2/37', '43/74', 'three omissions'), ('1/3', '1', 59, '35/37', '13/74', '2/37', '43/74', 'three omissions'), ('1/3', '1', 60, '35/37', '15/74', '0', '1/2', 'three omissions'), ('1/3', '1', 61, '35/37', '23/74', '0', '1/2', 'three omissions'), ('1/3', '1', 62, '35/37', '1/2', '0', '15/74', 'three omissions'), ('1/3', '1', 63, '35/37', '1/2', '0', '23/74', 'three omissions'), ('1/3', '1', 64, '35/37', '43/74', '-2/37', '13/74', 'three omissions'), ('1/3', '1', 65, '35/37', '43/74', '2/37', '13/74', 'three omissions'), ('1/3', '1', 66, '14/13', '0', '0', '15/26', 'two omissions'), ('1/3', '1', 67, '14/13', '1/13', '0', '1/2', 'two omissions'), ('1/3', '1', 68, '14/13', '15/104', '-15/52', '15/104', 'two omissions'), ('1/3', '1', 69, '14/13', '15/104', '-7/52', '31/104', 'two omissions'), ('1/3', '1', 70, '14/13', '15/104', '7/52', '31/104', 'two omissions'), ('1/3', '1', 71, '14/13', '15/104', '15/52', '15/104', 'two omissions'), ('1/3', '1', 72, '14/13', '31/104', '-7/52', '15/104', 'two omissions'), ('1/3', '1', 73, '14/13', '31/104', '7/52', '15/104', 'two omissions'), ('1/3', '1', 74, '14/13', '1/2', '0', '1/13', 'two omissions'), ('1/3', '1', 75, '14/13', '15/26', '0', '0', 'two omissions'), ('1/3', '1', 76, '8/7', '1/6', '0', '1', 'complete group'), ('1/3', '1', 77, '8/7', '7/24', '-1/4', '5/8', 'three omissions'), ('1/3', '1', 78, '8/7', '7/24', '1/4', '5/8', 'complete group'), ('1/3', '1', 79, '8/7', '1/2', '0', '2/3', 'complete group'), ('1/3', '1', 80, '8/7', '5/8', '-1/4', '7/24', 'three omissions'), ('1/3', '1', 81, '8/7', '5/8', '1/4', '7/24', 'three omissions'), ('1/3', '1', 82, '8/7', '2/3', '0', '1/2', 'complete group'), ('1/3', '1', 83, '8/7', '1', '0', '1/6', 'three omissions'), ('1/3', '1', 84, '7/5', '0', '0', '0', 'full rank'), ('1/3', '1', 85, '7/5', '0', '0', '4/15', 'two omissions'), ('1/3', '1', 86, '7/5', '1/15', '-2/15', '1/15', 'full rank'), ('1/3', '1', 87, '7/5', '1/15', '2/15', '1/15', 'two omissions'), ('1/3', '1', 88, '7/5', '4/15', '0', '0', 'full rank'), ('1/3', '1', 89, '11/7', '0', '0', '1', 'complete group'), ('1/3', '1', 90, '11/7', '1/8', '-1/4', '5/8', 'two omissions'), ('1/3', '1', 91, '11/7', '1/8', '1/4', '5/8', 'complete group'), ('1/3', '1', 92, '11/7', '1/4', '-1/2', '1/4', 'two omissions'), ('1/3', '1', 93, '11/7', '1/4', '0', '1/4', 'two omissions'), ('1/3', '1', 94, '11/7', '1/4', '1/2', '1/4', 'three omissions'), ('1/3', '1', 95, '11/7', '1/2', '0', '1/2', 'complete group'), ('1/3', '1', 96, '11/7', '5/8', '-1/4', '1/8', 'two omissions'), ('1/3', '1', 97, '11/7', '5/8', '1/4', '1/8', 'three omissions'), ('1/3', '1', 98, '11/7', '1', '0', '0', 'two omissions'), ('1/3', '1', 99, '31/14', '1/2', '0', '1/2', 'complete group'), ('1/3', '1', 100, '17/7', '1/6', '0', '1/2', 'three omissions'), ('1/3', '1', 101, '17/7', '1/2', '0', '1/6', 'three omissions'), ('1/3', '1', 102, '20/7', '0', '0', '1/2', 'two omissions'), ('1/3', '1', 103, '20/7', '1/8', '-1/4', '1/8', 'two omissions'), ('1/3', '1', 104, '20/7', '1/8', '1/4', '1/8', 'two omissions'), ('1/3', '1', 105, '20/7', '1/2', '0', '0', 'two omissions'), ('1/3', '1', 106, '7/2', '0', '0', '1/2', 'two omissions'), ('1/3', '1', 107, '7/2', '1/8', '-1/4', '1/8', 'two omissions'), ('1/3', '1', 108, '7/2', '1/8', '1/4', '1/8', 'two omissions'), ('1/3', '1', 109, '7/2', '1/6', '0', '1/2', 'three omissions'), ('1/3', '1', 110, '7/2', '1/2', '0', '0', 'two omissions'), ('1/3', '1', 111, '7/2', '1/2', '0', '1/6', 'three omissions'), ('1/3', '1', 112, '7/2', '1/2', '0', '1/2', 'complete group'))
    return (frozen_witnesses,)


@app.cell
def _(mo):
    mo.md(r"""
    ## An alternate positivity certificate

    A support excess has form c+e(Aq²+Bq+C)/(1+q²).
    To dominate it, a candidate must have a no-larger constant
    and a no-larger slope throughout the parameter interval.

    We reconstruct the quadratic slope difference directly.
    For a quadratic P on [l,r], its degree-two Bernstein
    coefficients are P(l), Alr+B(l+r)/2+C, and P(r).
    The Bernstein basis functions are nonnegative and sum to one,
    so nonnegative coefficients prove P(q)>=0 everywhere.

    We split at the rational stationary point if it is inside
    the interval. This preserves exact arithmetic and avoids
    numerical sampling. Together with the nonnegative constant
    gap, the result proves domination for every energy e>=0.

    Candidate costs are also checked to occur among the frozen
    support models. Thus pointwise domination gives equality of
    the two minima, conditional on the frozen support list.
    """)
    return


@app.cell
def _(Fraction, frozen_witnesses, random):
    F=Fraction

    def candidate(name,left,right):
        if name=="complete group":
            return F(0),F(1,2),F(0),F(1,2)
        if name=="three omissions":
            return F(1,8),F(1,2),F(0),F(1,6)
        if name=="full rank":
            return F(7,8),F(0),F(0),F(0)
        assert name=="two omissions"
        if right<=F(1,3):
            return F(7,20),F(1,2),F(0),F(0)
        assert left>=F(1,3)
        return F(7,20),F(1,8),F(-1,4),F(1,8)

    models={}
    certificate_results=[]
    for raw_left,raw_right,identifier,raw_c,raw_A,raw_B,raw_C,name in frozen_witnesses:
        left,right=F(raw_left),F(raw_right)
        c,A,B,C=map(F,(raw_c,raw_A,raw_B,raw_C))
        model=(c,A,B,C)
        if identifier in models:
            assert models[identifier]==model
        models[identifier]=model
        d,a,b,z=candidate(name,left,right)
        assert c>=d
        da,db,dc=A-a,B-b,C-z
        points=[left,right]
        if da and left<-db/(2*da)<right:
            points.insert(1,-db/(2*da))
        smallest=None
        for l,r in zip(points,points[1:]):
            bernstein=(da*l*l+db*l+dc,da*l*r+db*(l+r)/2+dc,da*r*r+db*r+dc)
            assert min(bernstein)>=0
            smallest=min(bernstein) if smallest is None else min(smallest,*bernstein)
        certificate_results.append({
            "model_id":identifier,
            "interval_from":str(left),"interval_to":str(right),
            "dominating_candidate":name,
            "exact_intercept_gap":str(c-d),
            "bernstein_subintervals":len(points)-1,
            "smallest_bernstein_coefficient":str(smallest),
            "passed":True,
        })
    assert len(models)==112 and len(certificate_results)==224
    model_set=set(models.values())
    for l,r in ((F(0),F(1,3)),(F(1,3),F(1))):
        for name in ("complete group","three omissions","two omissions","full rank"):
            assert candidate(name,l,r) in model_set

    rng=random.Random(5207)
    parameters=[F(0),F(1,3),F(1),F(1,3)-F(1,10**12),F(1,3)+F(1,10**12)]
    while len(parameters)<60:
        parameters.append(F(rng.randint(0,10**9),10**9))
    energy_cycle=(F(0),F(1,10**12),F(7,10),F(1),F(3,2),F(21,2),F(10**6))
    results=[]
    for index,q in enumerate(parameters):
        energy=energy_cycle[index%len(energy_cycle)]
        support_minimum=min(
            1+c+energy*(A*q*q+B*q+C)/(1+q*q)
            for c,A,B,C in models.values()
        )
        four_minimum=min(
            1+energy/2,
            F(9,8)+energy*(1+3*q*q)/(6*(1+q*q)),
            F(27,20)+energy*min(4*q*q,(1-q)**2)/(8*(1+q*q)),
            F(15,8),
        )
        assert support_minimum==four_minimum
        results.append({
            "seed":5207,
            "q":str(q),"energy":str(energy),
            "minimum_frozen_support_ratio":str(support_minimum),
            "four_formula_ratio":str(four_minimum),
            "passed":True,
        })
    return results,certificate_results


@app.cell
def _(certificate_results, csv, io, mo, results):
    def csv_bytes(rows):
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    _pieces=sum(row["bernstein_subintervals"] for row in certificate_results)
    mo.vstack([
        mo.md(f"""
        ## Independent positivity replay passed

        All **224 interval witnesses** passed the Bernstein check,
        using **{_pieces} exact subintervals**. All **60 parameter-and-energy
        comparisons** matched the four-formula minimum.

        This independently checks the positivity method and the
        frozen certificate's consequences, while retaining the
        support-cost derivation as an explicit input.
        """),
        mo.ui.table(results[:10],selection=None),
        mo.download(data=csv_bytes(results),
                    filename="run_52_exact_cost_crosschecks.csv",
                    mimetype="text/csv",label="Download 60 exact point checks"),
        mo.download(data=csv_bytes(certificate_results),
                    filename="run_52_bernstein_certificates.csv",
                    mimetype="text/csv",label="Download all 224 positivity checks"),
    ])
    return


if __name__=="__main__":
    app.run()
