<a name="top"></a>

<h1 align="center">
  <img src="docs/nard-logo.png" width="360" alt="NARD">
</h1>

<p align="center"><strong>Sparse Bayesian regression in Python</strong></p>

<p align="center">
  <a href="https://proceedings.mlr.press/v267/zhang25co.html"><strong>Efficient Network Automatic Relevance Determination</strong></a> · ICML 2025
</p>

<p align="center">
  Hongwei Zhang · Ziqi Ye · Xinyuan Wang · Xin Guo<br>
  Zenglin Xu · Yuan Cheng · Zixin Hu · Yuan Qi
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2506.12352">📄 arXiv</a> ·
  <a href="#installation">📦 Install</a> ·
  <a href="#quick-start">🚀 Quick start</a> ·
  <a href="#examples-and-tests">🎨 Examples</a> ·
  <a href="#methods-and-acknowledgements">🤝 Credits</a> ·
  <a href="#citation">📚 BibTeX</a>
</p>

NARD fits several responses jointly. It selects a shared set of predictors and estimates the partial correlations between the responses after accounting for those predictors. For a single response, the package also provides ARD and relevance vector regression.

<a name="multi-output-regression-with-nard"></a>

## 🕸️ Network recovery

In this [simulation](examples/plot_nard_recovery.py), 20 of the 5,000 predictors affect all 30 responses. The top row shows the true residual precision matrix and four NARD estimates, with the diagonals hidden.

[![True and estimated residual networks, feature relevance and log marginal likelihood](docs/nard_recovery.png)](docs/README.md#multi-output-regression)

All four solvers recovered the 20 predictors. Surrogate selected no additional predictors, Basic selected 11, and Sequential and Hybrid each selected 42. Counting edges with absolute precision above `1e-6`, all four recovered 38 of 39 true edges and selected [73–80 additional edges](docs/README.md#multi-output-regression).

<a name="installation"></a>

## 📦 Installation

With Python 3.10+ and `gfortran` installed, run this from the repository root.

```bash
python -m pip install -e .
```

<a name="quick-start"></a>

## 🚀 Quick start

<a href="docs/README.md"><img align="right" src="docs/nard-avatar.png" width="88" alt="NARD examples — a narwhal holding the NARD wordmark"></a>

The Linnerud dataset pairs three exercise counts with weight, waist circumference and pulse. We standardize the three responses because the network penalty depends on their scale.<br clear="right">

```python
from sklearn.datasets import load_linnerud
from sklearn.preprocessing import StandardScaler

from nard.linear_model import NARDRegressor

data = load_linnerud()
Y = StandardScaler().fit_transform(data.target)
model = NARDRegressor(network_penalty=0.1).fit(data.data, Y)

print([data.feature_names[i] for i in model.active_set_])
print(model.partial_correlation_.round(2))
```

The model selects `Situps`. The estimated partial correlation between weight and waist circumference is 0.70. The [prediction example](docs/README.md#prediction) uses a train/test split.

<a name="models"></a>
<a name="examples-and-tests"></a>

## 🎨 Examples

<a name="single-output-regression-with-ard-and-rvm"></a>

### 📈 Automatic relevance determination

[EM and MacKay](examples/plot_ard_recovery.py) give similar estimates for the seven nonzero coefficients in this simulation. With the same initial variances and stopping tolerance, EM took 441 iterations and MacKay took 82.

[![EM and MacKay reach similar coefficients along different paths](docs/ard_recovery.png)](docs/README.md#single-output-regression)

### 〰️ Relevance vector regression

The [relevance vector machine](examples/plot_rvm_regression.py) fits a noisy sinc curve using four of the 75 training points as kernel centres. The orange circles mark those points.

[![RVM fit with four selected kernel centres and a predictive band](docs/rvm_regression.png)](docs/README.md#single-output-regression)

### ✏️ Handwritten digits

NARD predicts the 16 missing pixels in the centre of each digit from the 48 surrounding pixels. The figure shows the first five test images and the errors across all 447 test images.

[![Masked digits, NARD predictions and originals](docs/digits_completion.png)](docs/README.md#handwritten-digit-completion)

<sub>Masked and reconstructed from [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin &amp; C. Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

[Reproduce the figures](docs/README.md) · [Model options](docs/README.md#models)

<a name="methods-and-acknowledgements"></a>

## 🤝 Methods and acknowledgements

NARD builds on [Zhang et al. (ICML 2025)](https://proceedings.mlr.press/v267/zhang25co.html). The network step uses the [graphical lasso](https://doi.org/10.1093/biostatistics/kxm045) and penalizes off-diagonal entries by default.

We thank Matyas A. Sustik and Ben Calderhead for GLASSOFAST and Julien Clavel for the [glassoFast R package](https://github.com/cran/glassoFast). NARD includes a [modified copy of the Fortran solver](nard/_vendor/README.md) under its [original license](nard/_vendor/COPYING).

For single-output regression, [EM](nard/_solvers/em.py), [MacKay](nard/_solvers/mackay.py) and [Min-Min](nard/_solvers/minmin.py) share a [common iteration loop](nard/_solvers/batch.py). See the [update equations](docs/README.md#reading-the-ard-updates) for the differences.

| Method | Papers | Implementations |
| --- | --- | --- |
| ARD and RVM | [MacKay (1992)](https://doi.org/10.1162/neco.1992.4.3.415), [Tipping (2001)](https://www.jmlr.org/papers/v1/tipping01a.html) | [scikit-learn ARD](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_bayes.py) uses different hyperpriors and pruning defaults. |
| Fast sequential updates | [Faul & Tipping (2001)](https://proceedings.neurips.cc/paper_files/paper/2001/hash/02b1be0d48924c327124732726097157-Abstract.html), [Tipping & Faul (2003)](https://proceedings.mlr.press/r4/tipping03a.html) | Tipping’s [SparseBayes MATLAB toolbox](https://www.miketipping.com/downloads.htm) |
| Reweighted ℓ₁ | Wipf & Nagarajan [2007](https://proceedings.neurips.cc/paper_files/paper/2007/hash/9c01802ddb981e6bcfbec0f0516b8e35-Abstract.html), [2010](https://doi.org/10.1109/JSTSP.2010.2042413) | [Weighted Lasso step in NARD](docs/README.md#reweighted-l1) |
| Min-Min | [Wang et al. (ICML 2024)](https://proceedings.mlr.press/v235/wang24al.html) | The authors’ MATLAB code in [MinMinSBL](https://github.com/ArthinYS/MinMinSBL) |

Related Python implementations include [fastrvm](https://github.com/brdav/fastrvm), [sklearn-bayes](https://github.com/AmazaspShumik/sklearn-bayes), [scikit-rvm](https://github.com/JamesRitchie/scikit-rvm) and [sklearn-rvm](https://github.com/Mind-the-Pineapple/sklearn-rvm).

<a name="citation"></a>

## 📚 Citation

```bibtex
@inproceedings{pmlr-v267-zhang25co,
  title     = {Efficient Network Automatic Relevance Determination},
  author    = {Zhang, Hongwei and Ye, Ziqi and Wang, Xinyuan and Guo, Xin
               and Xu, Zenglin and Cheng, Yuan and Hu, Zixin and Qi, Yuan},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  pages     = {76541--76562},
  year      = {2025},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v267/zhang25co.html}
}
```

<a name="license"></a>

## ⚖️ License

[GPL-3.0-or-later](LICENSE)
