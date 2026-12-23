<h1 align="center">
  <a href="../README.md"><img src="nard-avatar.png" width="176" alt="NARD"></a><br>
  Examples
</h1>

[← README](../README.md) · [Networks](#multi-output-regression) · [ARD and RVM](#single-output-regression) · [Digits](#handwritten-digit-completion) · [Prediction](#prediction) · [Models](#models) · [Updates](#reading-the-ard-updates) · [Credits](../README.md#methods-and-acknowledgements)

Install the plotting dependencies with `python -m pip install -e ".[examples]"` from the repository root.

<a name="multi-output-regression"></a>

## 🕸️ Network recovery

[plot_nard_recovery.py](../examples/plot_nard_recovery.py) fits Basic, Sequential, Surrogate and Hybrid to the same simulated data. The first command uses 480 samples, 960 predictors and 12 signals. The second reproduces the figure below with 1,500 samples, 5,000 predictors and 20 signals. Both use 30 responses.

```bash
python examples/plot_nard_recovery.py
python examples/plot_nard_recovery.py --full --save nard_recovery.png
```

![True off-diagonal precision and four estimates, feature relevance and log marginal likelihood](nard_recovery.png)

The maps show off-diagonal entries of the precision matrix. Blue indicates negative values and red positive ones. The colour bar uses the original units on an inverse hyperbolic sine scale. Partial correlations have the opposite sign.

In the lower left, orange rings mark the 20 true predictors and blue dots without rings mark the 11 others that Basic selected. All four fits recovered the 20 true predictors and 38 of the 39 true edges.

| Solver | Extra inputs | Relative precision error | Extra edges |
| --- | ---: | ---: | ---: |
| Basic | 11 | 30.5% | 80 |
| Sequential | 42 | 29.5% | 73 |
| Surrogate | 0 | 30.7% | 79 |
| Hybrid | 42 | 29.5% | 73 |

Relative error uses the Frobenius norm of the full precision matrix. The edge counts use the upper triangle and an absolute threshold of `1e-6`. Small changes near this threshold can affect the counts. The plots show all off-diagonal entries.

### Simulation

The full example uses seed 42. The predictors are independent standard normal variables. Each active predictor has one coefficient per response, drawn uniformly from −2 to 2. For each pair of responses the generator adds an edge if either of two independent Bernoulli draws with probability 0.05 succeeds. It symmetrizes the signed weights and sets each diagonal entry to the absolute off-diagonal row sum plus 0.1.

### Solver settings

The figure uses `network_penalty=0.1`, `penalize_diagonal=True`, `fit_intercept=False` and `tol=1e-8`. By default the estimator penalizes only off-diagonal entries. Basic, Sequential and Hybrid use `alpha_max=1000` in this example.

Surrogate uses its default `alpha_max=None`. It keeps the spectral bound fixed at the largest eigenvalue of the full design Gram matrix and checks discarded predictors before stopping. A predictor can re-enter the model. The attribute `inactive_residual_` records the largest positive violation of this check.

With a numeric `alpha_max`, Surrogate can lower the spectral bound after pruning. Discarded predictors cannot re-enter. In this case `inactive_residual_` is `None` and `converged_` applies only to the retained predictors and the network. Compare surrogate objective values only at the same bound.

### Log marginal likelihood

The lower-right panel plots Basic’s `log_marginal_likelihood` per sample, measured after the network update and before the next feature update. The algorithm optimizes a penalized objective, so the unpenalized likelihood can decrease.

For the uncentered example, let $C=I+X \mathrm{diag}(\gamma)X^\top$ and $P$ be the residual precision. With $n$ rows and $m$ outputs the log marginal likelihood is

$$
\ell = \frac{1}{2}\left[n\log|P|-m\log|C|-\mathrm{tr}(P Y^\top C^{-1}Y)-nm\log(2\pi)\right].
$$

This quantity integrates out the regression weights. It excludes the graphical lasso penalty and diagonal loading terms. The separate `evidence_before_alpha_update` field records twice the penalized objective in maximization form, omitting the Gaussian constant. For an independent check, the [density tests](../tests/test_likelihood.py) evaluate the full Gaussian with covariance $C\otimes P^{-1}$ on a small example.

<a name="single-output-regression"></a>

## 📈 Single-output regression

### [EM and MacKay](../examples/plot_ard_recovery.py)

```bash
python examples/plot_ard_recovery.py
```

![ARD coefficient estimates and evidence trajectories for EM and MacKay](ard_recovery.png)

EM and MacKay start with the same variances and both estimate the noise variance. With the same stopping tolerance, their [updates](#reading-the-ard-updates) took 441 and 82 iterations respectively. The left panel offsets the points slightly so both estimates are visible.

### [Relevance vector regression](../examples/plot_rvm_regression.py)

```bash
python examples/plot_rvm_regression.py
```

![RBF relevance vector regression on noisy sinc data](rvm_regression.png)

The orange circles mark the four training points that the RVM uses as kernel centres. The shaded band extends two predictive standard deviations above and below the mean. It includes observation noise and treats the fitted hyperparameters as fixed.

<a name="handwritten-digit-completion"></a>

## ✏️ Handwritten digit completion

[plot_digits_completion.py](../examples/plot_digits_completion.py) uses the 48 border pixels of each 8 × 8 digit to predict its 4 × 4 centre. The model receives no digit labels.

```bash
python examples/plot_digits_completion.py
```

![The same five masked digits, their NARD completions and originals, with held-out errors for all methods](digits_completion.png)

Digit images adapted from E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example rescales the pixels, masks the centre and reconstructs it with NARD.

The 1,797 images in scikit-learn come from the UCI test set. We divide the pixel values by 16 and use the first 1,350 images for training and the remaining 447 for testing, in dataset order.

The figure shows the first five test images. The chart scores all 7,152 missing pixel values without clipping. Each ARD solver fits 16 separate regressions. NARD fits the 16 responses jointly. NARD and Ridge had similar errors on this split, both below the training-mean baseline.

<a name="prediction"></a>

## 🎯 Prediction on held-out data

Each row of `X` and `Y` represents one sample. Fit the response scaler on the training rows, then transform predictions back to the original units.

```python
from sklearn.datasets import load_linnerud
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nard.linear_model import NARDRegressor

X, Y = load_linnerud(return_X_y=True)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=42)
scale = StandardScaler().fit(Y_train)

model = NARDRegressor(network_penalty=0.1)
model.fit(X_train, scale.transform(Y_train))
if not (model.converged_ and model.network_converged_):
    raise RuntimeError(model.stop_reason_)

Y_pred = scale.inverse_transform(model.predict(X_test))
print(model.active_set_)                   # indices of selected input columns
print(model.partial_correlation_.round(2))  # residual network
```

On this split, Basic selects chin-ups and sit-ups. The estimated partial correlation between waist circumference and pulse rounds to zero.

<a name="models"></a>

## 🧭 Models

| Estimator | What it selects | Options |
| --- | --- | --- |
| [NARDRegressor](../nard/linear_model/network.py) | Features shared across outputs and edges in the residual network | `solver="basic"`, `"sequential"`, `"surrogate"`, `"hybrid"` |
| [ARDRegressor](../nard/linear_model/ard.py) | Features for a single response | `solver="mackay"`, `"em"`, `"sequential"`, `"minmin"`, `"reweighted_l1"` |
| [RVMRegressor](../nard/linear_model/rvm.py) | Training samples used as kernel centres for a single response | `kernel="rbf"` or `"linear"`, with sequential updates by default |

For a single response, use a one-dimensional target. Continue from the prediction example above.

```python
from nard.linear_model import ARDRegressor, RVMRegressor

y = Y_train[:, 0]
ard = ARDRegressor(solver="sequential").fit(X_train, y)
rvm = RVMRegressor(kernel="rbf").fit(X_train, y)
print(ard.active_set_, rvm.relevance_indices_)
```

When the number of responses exceeds the sample size, compare Basic’s test error with a training-mean baseline. Basic stores a dense covariance matrix for the active predictors. With many more predictors than samples, Sequential and Hybrid can require many updates and Surrogate can return an empty active set.

The active set records which predictors have positive prior variance. It carries no significance threshold. Predictive standard deviations condition on the fitted hyperparameters and, for NARD, the estimated network.

### 🧪 Solver comparison and tests

```bash
python -m pip install -e ".[examples,test]"
python examples/regression_quickstart.py
python -m pytest -q tests
```

The quickstart fixes `alpha_max=1000` for all four solvers. The [network figure](#multi-output-regression) uses Surrogate’s default, which lets discarded features return.

<a name="reading-the-ard-updates"></a>

## 🧮 ARD updates

The [batch loop](../nard/_solvers/batch.py) evaluates the [posterior](../nard/_core/gaussian.py), updates the variances and checks the noise floor, pruning and convergence. A user-supplied noise variance stays fixed.

Write $g_j$ for the prior variance of weight $j$, $v$ for noise variance, $C=vI+X \mathrm{diag}(g)X^\top$, $r_j=g_j x_j^\top C^{-1} x_j$, $t=\mathrm{tr}(C^{-1})$ and $R=\lVert y-X\mu\rVert^2$. The posterior mean and covariance are $\mu$ and $\Sigma$.

| Module | Proposed feature variance | Proposed noise variance |
| --- | --- | --- |
| [EM](../nard/_solvers/em.py) | $\mu_j^2+\Sigma_{jj}$ | $(R+v\sum_j r_j)/n$ |
| [MacKay](../nard/_solvers/mackay.py) | $\mu_j^2/r_j$ for $r_j>0$ | $R/(vt)$ |
| [Min-Min](../nard/_solvers/minmin.py) | $\sqrt{g_j(\mu_j^2+b)/(r_j+c)}$ | $\sqrt{v(R+b)/(vt+c)}$ |

MacKay also checks for profitable increases near the zero-variance boundary when hard pruning is off. Min-Min includes a prior on each positive variance with $b=0.00002$ and $c=2.00002$. The objectives differ, so we compare predictions on held-out data.

The [one-step tests](../tests/test_batch_updates.py) recompute the posterior in weight space for correlated tall and wide designs, including a repeated column. They independently check the feature update, noise update and final objective.

<a name="reweighted-l1"></a>

### Reweighted L1

The [weighted Lasso solver](../nard/_solvers/reweighted_l1.py) implements [Wipf and Nagarajan (2007), Section 2.1, Lemma 2](https://proceedings.neurips.cc/paper_files/paper/2007/file/9c01802ddb981e6bcfbec0f0516b8e35-Paper.pdf#page=3). Set `noise_variance` to a fixed value $v>0$. At each step, set $d_j=\sqrt{x_j^\top C^{-1}x_j}$ for nonzero design columns and solve

$$
w_* = \arg\min_w \|y-Xw\|_2^2 + 2v\sum_j d_j |w_j|,
\qquad g_j^{\mathrm{new}} = |w_{*,j}| / d_j.
$$

The implementation uses scikit-learn's Lasso on columns $x_j/d_j$. When QR compression leaves a zero projected response, the weighted problem has the exact solution $w_*=0$. The orthogonal residual still contributes to the evidence. The final posterior mean is computed from the updated variances as in Step 5 of the paper.

<a name="references"></a>

[← README](../README.md) · [Quick start](../README.md#quick-start) · [Methods and acknowledgements](../README.md#methods-and-acknowledgements)
