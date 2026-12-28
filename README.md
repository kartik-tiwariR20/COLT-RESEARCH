# Data Selection for Scalar Linear Regression

*Research brief for a project motivated by Question 2 of the COLT 2025 open problem.*

Suppose you have a dataset with many labeled examples, but your learner can train on only a few. You get to choose those examples and decide how much weight each one gets during training. How close can the resulting model come to the fit obtained from all the data?

This project studies that question for **one numerical output**, **five or more features**, and **weighted least squares**. The proposed starting point is to keep at most **six of seven examples** in **five dimensions**, where all seven examples have nearly equal leverage. The goal is to find a smaller worst-case loss ratio than the unrestricted value of **11/5**, or show that even this restriction allows the same worst-case ratio.

## 1. The problem in plain words

A feature is an input used to make a prediction. For example, a model that predicts house prices might use floor area, age, distance from the city center, number of rooms, and lot size. That gives five features and one output, the price. A linear model multiplies each feature by a learned coefficient and adds the results.

The selector sees every feature and every recorded output. It picks a small set of original rows and gives each selected row a positive training weight. The learner fits a linear model by minimizing weighted squared prediction errors on those rows. We then grade the fitted model on **all** the original rows, with equal weight per row. The comparison is with the best linear model on that same full dataset. The research question concerns how much learning quality a small set of original examples can preserve. [COLT 2025 open-problem note](https://proceedings.mlr.press/v291/hanneke25e.html)

For example, take two rows with feature value 1 and outputs 1 and 3. The full-data fit predicts 2 and has average squared error 1. If you can keep only one row, the fit predicts either 1 or 3. Both choices have average squared error 2 on the original data, for a ratio of 2. Doubling the selected row’s training weight leaves its fitted prediction unchanged. With both rows and equal weights, the ratio is 1.

A **constant** here is a guarantee on that ratio. A constant of 1.4 means the selector can get the learner’s full-data error down to 1.4 times the best available error, or arbitrarily close when the infimum is approached by a sequence of weights. A **sharp** constant also has a matching hard example or a family of examples approaching the bound. The evaluation is performed on a fixed dataset, so the ratio measures how well the subset preserves the full-data fit.

## 2. What has already been done

Hanneke, Moran, Shlimovich, and Yehudayoff established the basic guarantees and asked what happens in the middle. Write $d$ for the number of features and $n$ for the maximum number of examples the selector may keep. [Data Selection for ERMs, COLT 2025](https://proceedings.mlr.press/v291/hanneke25a.html) · [Open-problem note, Question 2](https://proceedings.mlr.press/v291/hanneke25e.html)

| Budget | Unrestricted worst-case ratio | What it means |
| --- | --- | --- |
| $n<d$ | Unbounded | Too few selected rows can leave essential feature directions undetermined. |
| $n=d$ | $d+1$ | A suitable basis of rows gives a finite guarantee, and some datasets reach it. |
| $d<n<2d$ | Depends on $d$ and $n$ | The original open question asks for the exact constant at each budget in this range. |
| $nge 2d$ | $1$ | Suitable training weights on at most $2d$ rows recover the full-data optimum. |

Two ideas explain the original guarantees. **Volume sampling** favors sets of rows that span a large volume in feature space. At budget $d$, its expected squared-error bound implies that at least one set attains the guarantee. At budget $2d$, a geometric result due to **Steinitz** lets the selector retain enough rows to balance the gradients at the full-data optimum and preserve the feature span. [Reverse Iterative Volume Sampling for Linear Regression](https://jmlr.org/papers/v19/17-781.html) · [Data Selection for ERMs, Theorem 8](https://proceedings.mlr.press/v291/hanneke25a.html)

**Follow-up results.** Zhang’s 2026 preprint, version 2, gives the exact unrestricted ratios $F_w(3,4)=5/3$, $F_w(4,5)=2$, $F_w(4,6)=3/2$, and $F_w(d,2d-1)=1+1/d$. It constructs lower bounds for every intermediate budget by splitting feature space into independent blocks. The lower bound is sharp within that family. [Zhang, Exact Risk Ratios for Weighted Data Selection in Linear Regression, v2](https://arxiv.org/html/2608.28007v2)

Liu and Wang’s 2026 preprint reports $F_w(5,6)=11/5$ and the law $F_w(d,n)=3-n/d$ for $lceil 3d/2
ceille nle 2d-1$. Their evaluation model also allows arbitrary positive weights on the full dataset, which includes the equal-weight setting here. In five dimensions the law gives $F_w(5,8)=7/5$ and $F_w(5,9)=6/5$. A budget of seven selected rows in five dimensions lies outside that law. For this budget, the block lower bound gives $F_w(5,7)ge 8/5$, and the six-example result gives $F_w(5,7)le 11/5$ by monotonicity in the budget. [Liu and Wang, Weighted Data Selection: Sharp Upper-Half and Five-Dimensional Laws, Theorems 1–2 and Proposition 3](https://arxiv.org/html/2610.00101)

## 3. Mathematical formulation

### The dataset, the learner, and the score

Let $D=((x_i,y_i))_{i=1}^N$ be an indexed dataset, where $x_iinmathbb R^d$ is a feature vector and $y_iinmathbb R$ is its scalar output. Stack the feature rows $x_i^	op$ into the $N	imes d$ matrix $X$ and the outputs into the vector $y$. The model predicts $x_i^	op w$, where $winmathbb R^d$. An intercept can be included as one of the feature columns.

The full-data loss and its optimum are

$$
L_D(w)=rac{1}{N}sum_{i=1}^N(x_i^	op w-y_i)^2,
qquad
L_D^star=min_{winmathbb R^d}L_D(w).
$$

The selector chooses weights $q_ige0$ that sum to one and have at most $n$ positive entries. The indices with positive weights are the **support**. Write $widehat w(q)$ for the minimizer of

$$
sum_{i=1}^N q_i(x_i^	op w-y_i)^2
$$

with the smallest Euclidean norm $lVert w
Vert_2$. This is the **minimum-norm empirical risk minimizer**, or minimum-norm ERM. The tie-breaking rule matters when the selected feature vectors do not span the parameter space. For example, if the selected examples only depend on the first coefficient, the learner sets the remaining coefficients to zero.

For $L_D^star>0$, the ratio for the best selection and the unrestricted worst-case constant are

$$
R_D(n)=
inf_{substack{q_ige0, sum_i q_i=1\
                 |operatorname{supp}(q)|le n}}
rac{L_D(widehat w(q))}{L_D^star},
qquad
F_w(d,n)=sup_D R_D(n).
$$

The **infimum** permits a sequence of weight choices whose scores approach the best value. This matters because a minimum-norm solution can jump when weights go to zero and the selected design loses rank. The **supremum** asks for the worst possible ratio, including values that can be approached by a sequence of datasets. When $L_D^star=0$, the usual convention gives ratio 1 for an exact fit and infinity for a positive loss. In our budget range $nge d$, selecting a basis of the feature span preserves a zero-loss fit.

### Leverage

For a full-column-rank $X$, row $i$ has leverage

$$
h_i=x_i^	op(X^	op X)^{-1}x_i.
$$

Leverage measures how much of the feature geometry a row carries. It uses the features alone. A row can have small leverage and still have a large prediction error. Each $h_i$ lies in $[0,1]$, and the scores sum to $d$, so their average is $d/N$. The normalized bound

$$
max_i h_ile mu,rac{d}{N},qquad muge1
$$

says that no row carries more than $mu$ times the average leverage. At $mu=1$, all rows have exactly the same leverage. Rank-deficient datasets can be treated on their feature span using a pseudoinverse and the observed rank, but the proposed first problem uses full column rank.

### How geometry and prediction errors enter the ratio

Let $w^star$ minimize $L_D$, and let $r=y-Xw^star$ be the vector of full-data residuals. The normal equations give $X^	op r=0$. Expanding the squared loss gives

$$
rac{L_D(w)}{L_D^star}
=1+rac{lVert X(w-w^star)
Vert_2^2}{lVert r
Vert_2^2}
quad	ext{when }r
e0.
$$

Thus the excess above 1 is the squared change in predictions divided by the original squared residual. A convenient coordinate change, called **whitening**, makes the full-data feature geometry the identity. Put $G=X^	op X$, $u_i=G^{-1/2}x_i$, $
ho_i=r_i/lVert r
Vert_2$, and $z=G^{1/2}(w-w^star)/lVert r
Vert_2$. Then

$$
sum_i u_i u_i^	op=I_d,qquad
sum_i 
ho_i u_i=0,qquad
sum_i 
ho_i^2=1,qquad
h_i=lVert u_i
Vert_2^2.
$$

The ratio becomes $1+lVert z
Vert_2^2$, and the selected objective is proportional to $sum_i q_i(u_i^	op z-
ho_i)^2$. For a full-rank support, this is an equivalent way to find the unique learner output. For a rank-deficient support, the tie must still be broken by minimizing $lVert w^star+lVert r
Vert_2G^{-1/2}z
Vert_2$ in the original parameter coordinates.

A full-rank support recovers the full fit exactly if it has positive weights satisfying $sum_i q_i
ho_i u_i=0$. This gives a concrete proof strategy. Look for rows whose residual-weighted feature vectors balance exactly, or show that the learner’s fitted prediction stays close when exact balance requires too many rows.

## 4. Why the full dataset size matters

A cap on individual leverage can be met by splitting rows. Replace row $(x_i,y_i)$ by $m_i$ copies of $(x_i/sqrt{m_i},y_i/sqrt{m_i})$. Their squared losses sum to the original row’s squared loss at every $w$. The new average has a different denominator, but the loss ratio stays the same. Any selected copies can be merged into the original row with an effective training weight, and an original weighted selection can be recreated with one copy per selected row. Weight normalization only rescales the objective. The set of attainable learner outputs and the best ratio therefore stay the same.

Each copy has leverage $h_i/m_i$. A large common number of copies per row makes every leverage arbitrarily small in absolute terms. For the normalized cap, choose $m_i=max{1,lceil T h_i/d
ceil}$ for a large integer $T$. The new size $N'=sum_i m_i$ lies between $T$ and $T+N$. Each copy has leverage at most $d/T$, so its leverage divided by the new average $d/N'$ is at most $1+N/T$. Consequently, **for any fixed $mu>1$, the normalized cap alone leaves the unrestricted worst-case ratio unchanged when $N$ is free**. This argument uses indexed datasets that allow repeated rows. The same conclusion for $mu>1$ follows with distinct scaled copies: perturb the positive squared scaling factors slightly while keeping their sum equal to 1 for each original row. Starting with slack in the cap leaves room for the perturbations. Duplicate zero rows can be merged before splitting since their loss is identically zero.

Even exact equality of leverage can preserve the hard case in five dimensions. The seven-row example with two independent simplex blocks of dimensions 3 and 2 has four rows with leverage $3/4$ and three with leverage $2/3$. Split each row of the first block into nine copies and each row of the second into eight. All 60 rows then have leverage $1/12=5/60$, and the ratio at budget six is still $11/5$. The leverages follow because a block with $a+1$ simplex rows in $a$ dimensions has its feature column space orthogonal to the all-ones vector, so its projection matrix has diagonal $a/(a+1)$. [Zhang, Appendix C, uniform-evaluation construction](https://arxiv.org/html/2608.28007v2) · [Liu and Wang, Theorem 2](https://arxiv.org/html/2610.00101)

## 5. What we are trying to find out

### First target — six selected rows from seven

Hold the original dataset size $N$ fixed and define

$$
F_{mathrm{lev}}(d,n,N,mu)=
sup_{substack{D: |D|=N, operatorname{rank}(X)=d, L_D^star>0\
                 max_i h_ile mu d/N}}
R_D(n).
$$

The initial question is **whether $F_{mathrm{lev}}(5,6,7,mu)<11/5$ for some $1lemu<21/20$, and what the sharp constant is in that regime**. Start at $mu=1$, where each leverage equals $5/7$. Then ask how the best constant changes when small imbalances are allowed.

The endpoint $21/20$ comes from the known seven-row hard case. Its largest leverage is $3/4$, or $(3/4)/(5/7)=21/20$ times the average. That case and the unrestricted upper bound together give $F_{mathrm{lev}}(5,6,7,mu)=11/5$ for $muge21/20$. Below that threshold the same seven-row example falls outside the leverage cap. A proof of improvement would still have to control every dataset in the new class, including configurations with interacting feature directions. [Zhang, Appendix C, uniform-evaluation construction](https://arxiv.org/html/2608.28007v2) · [Liu and Wang, Theorem 2](https://arxiv.org/html/2610.00101)

### How to approach it

1. **Find a baseline upper bound.** With seven original examples and a budget of six, there are seven ways to omit one row. Compare the full-data errors of the resulting unweighted fits first. These fits are feasible weighted selections and give useful upper bounds. Then ask what the freedom to reweight the remaining six rows buys.
2. **Use the small dimension left over after fitting.** For $N=7$ and $d=5$, residuals lie in the two-dimensional space orthogonal to the columns of $X$. At equal leverage, the orthogonal projection onto that residual space has diagonal $2/7$. This gives a low-dimensional way to parameterize candidate designs and residuals.
3. **Search for hard examples.** Start with designs whose leverages are exactly equal, then allow caps just below $21/20$. For each candidate, compare all six-row supports and account for smaller or rank-deficient supports when certifying a lower bound. Equal-weight fits and local weight optimization can guide the search. A lower-bound proof must cover all feasible weights, including limits.
4. **Prove the upper and lower bounds.** An upper bound gives an allowable weighted selection for every dataset in the class, up to an arbitrarily small tolerance when needed. A lower bound gives one admissible dataset or a limiting family on which every selection pays at least that much. Matching bounds determine the sharp constant.

### How this can extend to five or more features

If the seven-row case yields a proof, test which parts carry over to $N=d+2$ and $n=d+1$ in higher dimensions. The residual space remains two-dimensional in this family. Larger $N$ and other intermediate budgets can then test how much of the guarantee depends on that structure. Any extension should specify how $N$, the budget, and the leverage cap interact, since allowing unrestricted row splitting can recover the original worst case.

The project’s intended result is a theorem for a clearly specified bounded-leverage class, with a matching construction if possible. A smaller constant would quantify the value of balanced leverage at a fixed dataset size. A sharp example retaining the old constant would identify a limit of leverage as a way to predict how well data can be compressed.

## Reading order

1. Hanneke, Moran, Shlimovich, and Yehudayoff (2025). Start with Section 3 and Question 2 for the original problem. [Open Problem: Data Selection for Regression Tasks](https://proceedings.mlr.press/v291/hanneke25e.html)
2. Hanneke, Moran, Shlimovich, and Yehudayoff (2025). Read the linear regression section and the proof of Theorem 8 for the original guarantees. [Data Selection for ERMs](https://proceedings.mlr.press/v291/hanneke25a.html)
3. Dereziński and Warmuth (2018). Read the size-$d$ loss bound for the volume-sampling argument. [Reverse Iterative Volume Sampling for Linear Regression](https://jmlr.org/papers/v19/17-781.html)
4. Zhang (2026). Read the whitening setup, the block lower bounds, and the proof tools for small budgets. [Exact Risk Ratios for Weighted Data Selection in Linear Regression, v2](https://arxiv.org/html/2608.28007v2)
5. Liu and Wang (2026). Read Theorem 2 and the seven-row sharpness example for the benchmark used in this project. [Weighted Data Selection: Sharp Upper-Half and Five-Dimensional Laws](https://arxiv.org/html/2610.00101)
