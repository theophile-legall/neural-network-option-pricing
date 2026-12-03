# Neural-Network Option Pricing

**Learning the Black–Scholes call price from exact and Monte Carlo labels · autograd Greeks**

> **M1 Applied Mathematics — Statistical Learning (*Apprentissage statistique*), Université Paris Dauphine-PSL**
> **May 2023** · Team project with Virgile Paillet, Lucas Tonet, Simon Sananes and Anthony Dopke

A small neural network (PyTorch) learns the price of a European call as a function of volatility, $\sigma \mapsto C(\sigma)$, in the Black–Scholes model ($S_0=100$, $K=105$, $r=1\%$, $T=1$, $\sigma\in[0.001,2]$). The network is trained on two kinds of labels:

1. **exact labels** from the closed-form formula;
2. **Monte Carlo labels** from an Euler–Maruyama scheme, which is the realistic case for products with no closed form. The labels come either from one set of paths shared by every $\sigma$ or from fresh paths for each $\sigma$.

In every case the network is evaluated against the **true** price, not only against its own (noisy) labels. This is what turns the project from a curve-fitting exercise into a lesson about training on simulated data.

👉 **Full analysis, with code, output and figures: [`nn_option_pricing.ipynb`](nn_option_pricing.ipynb)**

## Results

**Exact labels.** One hidden layer, ReLU, 50,000 mini-batch steps. Test set of 3,300 volatilities; prices range from 0 to 67.

| Network | Test RMSE | Max abs. error |
|---|---:|---:|
| width 32, SGD | 0.148 | 1.28 |
| width 64, SGD | 0.116 | 1.06 |
| width 128, SGD (original final model) | 0.084 | 0.84 |
| width 256, SGD | 0.074 | 0.79 |
| width 128, Adam | **0.031** | **0.36** |

**Monte Carlo labels.** 10,000 Euler paths per label, width-128 network trained by SGD. All errors are RMSEs on the test set.

| Labels | Labels vs truth | Network vs its labels | **Network vs truth** |
|---|---:|---:|---:|
| common paths for every σ | 0.91 | 0.07 | **0.91** |
| fresh paths for each σ | 2.46 | 2.42 | **0.38** |

<p align="center">
  <img src="figures/mc_fit.png" width="95%" alt="Network trained on Monte Carlo labels: error against the true price">
</p>

## What the project shows

- **The structure of the label error matters more than its size.**
  - With **fresh paths**, label errors are independent. The regression averages them out over neighbouring volatilities, and the network ends up **6.5× closer to the true price than its own training labels**.
  - With **common paths**, the Monte Carlo error is a smooth curve in σ. The network learns it as if it were signal: train and test loss are ≈ 0, yet the pricing error is unchanged.
- **A good test loss can be meaningless.** When the test labels share the training labels' systematic error, the test loss cannot detect it. A pricing network has to be validated against an independent reference.
- **The apparent high-volatility "bias" is sampling error.** The original report attributed it to the model. In fact, the standard error of a label reaches about 6 at σ = 2 (the payoff is heavy-tailed), and the labels are consistent with their confidence band.
- **Greeks by autograd.** Differentiating the trained network gives the vega. With ReLU it is a step function; with tanh it is smooth, with an RMSE of about 2% of its level. A lower price error does not imply better Greeks.

<p align="center">
  <img src="figures/mc_labels.png" width="95%" alt="Monte Carlo labels and their confidence band">
</p>
<p align="center">
  <img src="figures/exact_fit.png" width="62%" alt="Fit on exact labels">
  <img src="figures/vega.png" width="36%" alt="Vega by automatic differentiation">
</p>

## Repository

```
├── nn_option_pricing.ipynb   # the analysis (executed, ~3.5 min on a laptop CPU)
├── nnpricing.py              # Black–Scholes reference, Euler–Maruyama MC labels, MLP + training loop
├── tests/                    # pytest: closed form, MC within confidence band, network + autograd vega
├── figures/
└── report/
    ├── original_report_fr.pdf      # original 12-page report (French, May 2023)
    └── original_notebook_fr.ipynb  # original notebook (French, May 2023)
```

```bash
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute nn_option_pricing.ipynb
```

## Changes from the original submission

The project was submitted in May 2023, in French. For publication (December 2026) it was translated into English, refactored into a small module with tests, and re-run with fixed seeds. The question, the contract, the architecture (one hidden layer, ReLU, width 128) and the training method (mini-batch SGD, learning rate 10⁻³) are unchanged. The changes are:

- **Fixed inconsistent interest rate.** The report states r = 1%, but the code used r = 0.1%. The code now uses 1%.
- **Fixed Euler horizon.** The scheme stored 100 dates but took only 99 steps, so paths stopped at t = 0.99 instead of T = 1.
- **Corrected the interpretation of the Monte Carlo results.**
  - The report attributed the gap at high volatility to the Black–Scholes model or the Euler scheme. It is Monte Carlo sampling error: standard errors are now computed and shown.
  - The report found it "surprising" that the training MSE ended above the test MSE. This is explained by heteroscedastic label noise and is now quantified.
- **Measured against the true price.** The network trained on Monte Carlo labels is now also evaluated against the closed-form price. This is what reveals the difference between the two label designs.
- **Fixed smaller code issues.**
  - The width search reused hand-edited cells; it is now a seeded loop.
  - The training logs of one model printed metrics computed on another dataset.
  - The quantity `np.var(prices)/N`, reported as an MSE, was meaningless and has been replaced by standard errors.
  - An undefined variable has been removed.
- **Added** an Adam baseline and the autograd vega section. The Euler–Monte Carlo label generation is now vectorised, and the fresh-path labels use 10,000 paths per volatility, as stated in the report (the original code used 5,000).

The original report and notebook are kept unchanged in [`report/`](report/).
