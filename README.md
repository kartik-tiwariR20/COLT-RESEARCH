# Sharp Bounds for Weighted Data Selection in Scalar Linear Regression

*Research proposal motivated by Question 2 of the COLT 2025 open problem on data selection for regression.*

## Research question

**How much does balanced leverage improve the best worst-case guarantee when we train on a small weighted subset?**

We study least squares with one numerical output and $d$ features. A selector sees all $N=d+2$ rows, chooses at most $n=d+1$ of them, and assigns training weights. The model is graded on all $N$ rows. We start with **five features, seven available rows, six selected rows, and equal leverage**.

The central goal is to find the **sharp constant** for this case and explain which datasets force it. The same formulation gives an exact answer for even $d$ and a strict improvement under equal leverage for odd $d$. The open goal for this project is to close the odd-dimensional gap and determine how the answer changes when the leverages are allowed to differ.

## 1. The problem from the beginning

Imagine predicting house prices from five features, such as floor area, age, room count, lot size, and distance to the city center. Each house is a row. The price is the single output. Linear regression learns one coefficient per feature and adds the products of features and coefficients to make its prediction. It measures error by squaring the difference between each prediction and the recorded price.

Suppose we can see every house and its price, but the learner can train on only a few houses. We choose which rows to keep and how much each selected row counts during training. Once the learner fits a model, we calculate its average squared error on **all** the original houses. We compare that number with the smallest average squared error any linear model can achieve on the full dataset.

For example, take two rows with feature value 1 and outputs 1 and 3. Training on both leads to prediction 2 and average squared error 1. Training on either row alone leads to a prediction of 1 or 3 and average squared error 2. The best one-row selection therefore has loss ratio 2.

The selector gets its best choice **for each dataset**. We then look for the dataset on which even that best choice does worst. A sharp constant needs two proofs. An **upper bound** works for every dataset in the class. A **lower bound** gives a dataset, or a family of datasets, for which every permitted selection incurs that much loss.

## 2. What previous work establishes

Hanneke, Moran, Shlimovich, and Yehudayoff studied selection followed by the minimum-norm least-squares learner. With fewer than $d$ rows, the worst-case ratio is unbounded. With $d$ rows it is $d+1$. With at least $2d$ rows it is 1. Their COLT 2025 open problem asks for the exact ratio at intermediate budgets $d<n<2d$. At budget $d$, volume sampling gives the upper bound. At budget $2d$, a geometric result due to Steinitz allows a weighted subset to balance the full-data gradients and preserve the feature span. [Data Selection for ERMs](https://proceedings.mlr.press/v291/hanneke25a.html) · [Open Problem: Data Selection for Regression Tasks](https://proceedings.mlr.press/v291/hanneke25e.html) · [Reverse Iterative Volume Sampling for Linear Regression](https://jmlr.org/papers/v19/17-781.html)

Zhang's 2026 preprint gives exact constants at several intermediate budgets and constructs lower bounds from independent blocks of features. A block of dimension $a$ contains $a+1$ rows that form a simplex, meaning that the rows span $a$ directions and that any $a$ of them form a basis. A full block can preserve its original fit. If we keep only $a$ rows, the learner interpolates those rows and can incur extra error on the omitted one. Zhang also gives a convex-hull description of the fits available on a fixed set of $d+1$ rows. [Zhang, Exact Risk Ratios for Weighted Data Selection in Linear Regression, v2](https://arxiv.org/html/2608.28007v2)

Liu and Wang's 2026 preprint gives the exact unrestricted ratio **$11/5$ for five features and a budget of six**, and the law $3-n/d$ for $lceil 3d/2
ceille nle 2d-1$. The seven-row lower-bound construction for the five-dimensional result has a three-dimensional block with four rows and a two-dimensional block with three rows. Its largest leverage in the uniform-evaluation formulation is $3/4$, while the mean leverage is $5/7$. [Liu and Wang, Theorems 1–2](https://arxiv.org/html/2610.00101) · [Zhang, uniform-evaluation construction in Appendix C](https://arxiv.org/html/2608.28007v2)

## 3. Mathematical model

A full-column-rank matrix $Xinmathbb R^{N	imes d}$ holds the feature rows $x_i^	op$. The vector $yinmathbb R^N$ holds their scalar outputs. The full-data loss and its minimum are

$$
L_D(w)=rac{1}{N}sum_{i=1}^N(x_i^	op w-y_i)^2,qquad
L_D^star=min_w L_D(w).
$$

We choose $q_ige0$ with $sum_i q_i=1$ and at most $n$ positive entries. Write $widehat w(q)$ for the minimum-Euclidean-norm minimizer of $sum_i q_i(x_i^	op w-y_i)^2$. The minimum-norm rule resolves ties when the selected features span fewer than $d$ directions. For $L_D^star>0$ define

$$
R_D(n)=inf_{substack{q_ige0, sum_iq_i=1\
                         |operatorname{supp}(q)|le n}}
rac{L_D(widehat w(q))}{L_D^star}.
$$

We use an infimum so that a sequence of selections with different positive weights can approach the best ratio. If the full-data loss is zero, selecting a basis of the full feature span gives an exact fit in our budget range.

### Leverage and the constant we want

The leverage of row $i$ is $h_i=x_i^	op(X^	op X)^{-1}x_i$. The scores lie in $[0,1]$ and sum to $d$. A bound of $max_i h_ilemu d/N$ limits every leverage to $mu$ times the average. At $mu=1$, all rows have equal leverage. Leverage only depends on $X$. A **residual** is the difference between an output and its full-data prediction, so it also depends on $y$.

We hold $N=d+2$ and $n=d+1$ fixed and study

$$
C_d(mu)=
sup_{substack{Xinmathbb R^{(d+2)	imes d}, operatorname{rank}X=d\
                L_D^star>0, max_i h_ilemu d/(d+2)}}
R_D(d+1).
$$

The sharp value $C_5(1)$ is our first theorem target. The known seven-row example has maximum leverage $(21/20)(5/7)$ and gives $C_5(mu)=11/5$ for $muge21/20$. Our baseline below gives $C_5(1)<11/5$, so the behavior between $1$ and $21/20$ is a concrete follow-up question.

### Why fix the original dataset size?

We can split any row $(x_i,y_i)$ into $m_i$ copies of $(x_i/sqrt{m_i},y_i/sqrt{m_i})$. The copies have the same total squared loss as the original row, and their training weights can be combined back into one effective weight. Every attainable fit and its full-data loss ratio are preserved. Each copy has leverage $h_i/m_i$. By choosing the copy counts approximately proportional to the original leverages, any normalized cap with $mu>1$ can be met if $N$ is free to grow.

Even exact equality allows the seven-row hard case to survive if $N$ can grow: split each of the four rows with leverage $3/4$ into nine copies and each of the three rows with leverage $2/3$ into eight copies. The resulting 60 rows all have leverage $1/12$. The six-row budget still has ratio $11/5$. This is why the main question controls the original dataset size as well as the selected size.

## 4. Why two residual dimensions make the project tractable

Let $w^star$ be the full-data fit and $r=y-Xw^star$ its residual vector. The normal equations $X^	op r=0$ place $r$ in the space perpendicular to all columns of $X$. The prediction change and the residual satisfy

$$
rac{L_D(w)}{L_D^star}
=1+rac{lVert X(w-w^star)
Vert_2^2}{lVert r
Vert_2^2}.
$$

With $N=d+2$, the space perpendicular to the columns has **two dimensions**. Choose an $N	imes2$ matrix $B$ with orthonormal columns spanning that space, and let $b_i^	op$ be its $i$th row. Since $BB^	op$ is the orthogonal projection onto the residual space, $lVert b_i
Vert_2^2=1-h_i$. At equal leverage, all $b_i$ have length $sqrt{2/N}$. After choosing coordinates so that $r/lVert r
Vert_2=B(1,0)^	op$, write

$$
b_i=sqrt{2/N},(cos	heta_i,sin	heta_i)^	op,qquad
sum_icos(2	heta_i)=sum_isin(2	heta_i)=0.
$$

Thus the normalized residual energy on row $i$ is $(1+cos(2	heta_i))/N$. This representation specifies the feature space and the response residual from a collection of planar directions.

### A condition for exact recovery

Suppose $r_i
e0$ for every row and the lines spanned by the $b_i$ are all distinct. Orient each $b_i$ by the sign of $r_i$, so the oriented vectors lie in the same open half-plane. Omit a row $j$ at one end of their angular ordering. There is a vector $sinmathbb R^2$ perpendicular to $b_j$ whose inner product with every other oriented row is positive. The remaining weights $q_ipropto b_i^	op s/r_i$ are positive, and $operatorname{diag}(q)r$ belongs to the residual space. The weighted normal equations therefore hold at $w^star$. Omitting $j$ preserves rank because $h_j<1$, so the selected learner returns $w^star$ exactly.

This explains why random continuous feature matrices can miss the hard cases. The search should directly include **repeated residual directions** and **zero residuals**. Very small positive weights may also matter near these configurations.

## 5. Baseline guarantees worked out for this proposal

The following bounds are derived here to guide the project. The exact odd-dimensional constant and the optimal leverage-dependent bound are the research targets.

### A universal bound and an exact even-dimensional benchmark

Deleting row $i$ and fitting the rest with equal training weights gives the loss ratio

$$
1+rac{h_i r_i^2}{(1-h_i)^2lVert r
Vert_2^2}
qquad (h_i<1).
$$

This follows from the rank-one update to the normal equations after deletion. A zero-leverage row can be omitted with no change to the fit. Otherwise, if the smallest deletion excess is $t$, then $r_i^2/lVert r
Vert_2^2ge t(1-h_i)^2/h_i$ for every $h_i<1$. Summing and applying convexity to $(1-h)^2/h$ gives $tle d/(N-d)^2=d/4$.

For even $d$, take two independent simplex blocks, each of dimension $d/2$. Each block has $d/2+1$ rows, identical residuals within the block, and half the total residual energy. The rows all have equal leverage. A full-rank support with only $d+1$ rows leaves at least one block with only $d/2$ rows. Those rows are forced to interpolate, adding excess ratio $(d/2)/2=d/4$ from the missing block row. A large linear term in the labels rules out improvements from rank-deficient supports, as described below. Therefore **$C_d(mu)=1+d/4$ for even $d$ and every $muge1$**. This provides exact checks at $d=6$ and $d=8$.

### A strict odd-dimensional improvement at equal leverage

For odd $N=d+2$, let $delta_N=2sqrt N/(N^2-1)$. At least one row has $cos(2	heta_i)le-delta_N$. Otherwise the cosine sum would put every cosine in $(-delta_N,(N-1)delta_N)$, so every sine would have magnitude strictly greater than $(N-1)/(N+1)$. At least $(N+1)/2$ sines have the same sign. Their absolute sum would exceed $(N-1)/2$, more than the other sines could cancel.

Deleting the resulting row yields

$$
C_d(1)le 1+rac d4left(1-rac{2sqrt{d+2}}{(d+2)^2-1}
ight)
qquad(d	ext{ odd}).
$$

In five dimensions this is about **$2.1122$**, below $11/5$. The bound uses equal weights on the retained rows. Finding the sharp weighted constant still requires accounting for all other weight choices. This strict improvement also persists for some interval $mu>1$. The set of orthonormal residual frames and unit residual directions is compact, and the best deletion bound is continuous when all leverages are bounded away from 1. This argument gives existence of an interval. Determining its size or the full function $C_5(mu)$ remains a target.

### A seven-row lower bound that covers all training weights

For $d=5$, take the rows of $B$ to be $sqrt{2/7}$ times three copies of $(1,0)$, two copies of $(1/sqrt8,sqrt{7/8})$, and two copies of $(1/sqrt8,-sqrt{7/8})$. The columns are orthonormal, all leverages equal $5/7$, and the unit residual $r=B(1,0)^	op$ has $r_i^2ge1/28$ for every row.

For a selection omitting row $j$, write $e=y-Xwidehat w$ for the fitted residual. Weighted stationarity says $operatorname{diag}(q)e=B s$ for some $sinmathbb R^2$, with $b_j^	op s=0$. For a support of six, at least one retained row $i$ has the same direction as $j$. It must satisfy $e_i=0$. Consequently the prediction change $p=X(widehat w-w^star)$ has $p_i=r_i$. Because $p$ is in the feature space, $p_i^2le h_ilVert p
Vert_2^2$. The resulting excess ratio is at least $(1/28)/(5/7)=1/20$. A smaller full-rank selection can be approximated by a six-row selection with extra weights tending to zero, so the same lower bound applies.

To handle rank-deficient supports, choose a feature matrix spanning the space perpendicular to $B$ and labels $y=Xw^star+r$. Take $w^star$ to be a large multiple of a vector outside every proper span of selected feature rows. There are finitely many such spans. Each rank-deficient minimum-norm output lies in its selected row span, so its distance from $w^star$ grows with the scale, uniformly over the weights. The scale leaves the full-data residual and leverages unchanged. It also leaves the excess ratios for full-rank supports unchanged. This gives the starting bracket

$$
rac{21}{20} le C_5(1)le 1+rac54left(1-rac{sqrt7}{24}
ight)
approx 2.1122.
$$

The bracket is a starting point for the research. Its width makes the lower-bound search and the use of optimal weights central to the project.

## 6. Research directions, in order of priority

| Priority | Question | Research output |
| --- | --- | --- |
| **1. Sharp odd-dimensional bound** | What is $C_5(1)$? Which configurations of residual directions force the highest ratio? Does the pattern extend to odd $d$? | A matching upper bound and hard example, with a structural explanation of the difference between even and odd dimensions. |
| **2. Sensitivity to leverage imbalance** | How does $C_5(mu)$ change for $1<mu<21/20$? At what cap does the known unrestricted value first become possible? | Explicit leverage-dependent bounds, ideally a sharp transition or a sharp tradeoff. |
| **3. How much reweighting is needed?** | When the exact fit is available with positive weights, how large must the ratio of largest to smallest positive weight be? What happens when that ratio is bounded? | A quantitative result connecting the geometry of nearly repeated residual directions to the benefit of reweighting. |

The primary project is the first direction. The second uses the same geometry with variable row lengths and a known endpoint. The third is a separate extension of the learner model. It becomes relevant if the analysis shows that extreme weights explain a large part of the gap between equal-weight deletion and optimized selection.

## 7. Plan for the first tests

1. **Build the exact inner benchmark.** For each omitted row $j$, let $T$ be the remaining $d+1$ rows. If $X_T$ has full rank, enumerate its $d$-row bases and their interpolation fits. The closure of the weighted fits on $T$ is the convex hull of those interpolation fits. Minimizing the full-data loss on that hull is a small convex quadratic problem. This covers all reweightings for the support, including limits. Smaller full-rank supports can be approximated by adding rows with tiny weights. [Zhang, Lemma G.2](https://arxiv.org/html/2608.28007v2)
2. **Verify the benchmarks.** Reproduce the seven-row $11/5$ case, the even-dimensional examples with value $1+d/4$, the distinct-direction exact-recovery condition, and the seven-row equal-leverage lower-bound construction. For lower bounds, handle rank-deficient supports explicitly or use the label translation described above.
3. **Search by repeated-direction pattern.** Generate planar frames that satisfy the orthonormality and leverage constraints. Search repeated directions and exact zero residuals directly. Compare the best equal-weight deletion with the best convex-hull selection. Record the frame, residual direction, winning support, and which interpolation fits enter the optimal convex combination.
4. **Turn candidates into proofs.** Numerical search can suggest a worst-case geometry. A sharp lower bound needs an exact or certified evaluation on an admissible instance. A sharp upper bound needs an argument that covers every admissible frame, including repeated directions, zero residuals, and transitions in the optimal support.

The intended paper result is a sharp odd-dimensional guarantee or a structural theorem that reduces the sharp constant to a tractable class of configurations. The five-dimensional case supplies the first test. The parity result, the fixed-size requirement, and the leverage-cap endpoint give a way to explain what any new constant tells us about data selection.
