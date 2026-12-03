"""Learning the Black-Scholes call price as a function of volatility with a neural network.

Helpers for the notebook ``nn_option_pricing.ipynb``:

* closed-form Black-Scholes price and vega (the ground truth),
* Monte Carlo labels from an Euler-Maruyama scheme, with either one set of paths
  shared by every volatility (common random numbers) or fresh paths for each one,
* a one-hidden-layer MLP and a small mini-batch training loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import norm
from torch import nn

# Contract used throughout the project.
S0, K, R, T = 100.0, 105.0, 0.01, 1.0


# --------------------------------------------------------------------------- #
# Black-Scholes reference
# --------------------------------------------------------------------------- #
def _d1(sigma, S=S0, K=K, r=R, T=T):
    sigma = np.asarray(sigma, dtype=float)
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def bs_call(sigma, S=S0, K=K, r=R, T=T):
    """Black-Scholes price of a European call at t = 0."""
    d1 = _d1(sigma, S, K, r, T)
    d2 = d1 - np.asarray(sigma) * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_vega(sigma, S=S0, K=K, r=R, T=T):
    """dC/dsigma."""
    return S * norm.pdf(_d1(sigma, S, K, r, T)) * np.sqrt(T)


# --------------------------------------------------------------------------- #
# Monte Carlo labels (Euler-Maruyama)
# --------------------------------------------------------------------------- #
def mc_call_euler(sigmas, n_paths=10_000, n_steps=100, common=True, seed=0,
                  chunk=250, S=S0, K=K, r=R, T=T):
    """Monte Carlo call prices for each volatility in ``sigmas``.

    The asset follows dS = r S dt + sigma S dW, discretised by Euler-Maruyama
    over the full horizon [0, T] with ``n_steps`` steps.

    common=True  : one set of Brownian increments is reused for every sigma
                   (common random numbers). The estimation error is then a smooth
                   function of sigma: it is a systematic error, not noise.
    common=False : fresh increments for each sigma, so the errors are independent
                   across sigma and behave like label noise.

    Returns (price, standard_error), both arrays shaped like ``sigmas``.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    h = T / n_steps
    g = torch.Generator().manual_seed(seed)
    disc = np.exp(-r * T)
    price = np.empty_like(sigmas)
    stderr = np.empty_like(sigmas)
    if common:
        dW = torch.randn(n_steps, n_paths, generator=g, dtype=torch.float64) * np.sqrt(h)
    for i in range(0, len(sigmas), chunk):
        s = torch.from_numpy(sigmas[i:i + chunk])[:, None]
        X = torch.full((len(s), n_paths), S, dtype=torch.float64)
        for k in range(n_steps):
            inc = dW[k] if common else torch.randn(len(s), n_paths, generator=g,
                                                    dtype=torch.float64) * np.sqrt(h)
            X *= 1.0 + r * h + s * inc
        payoff = disc * torch.clamp(X - K, min=0.0)
        price[i:i + chunk] = payoff.mean(1).numpy()
        stderr[i:i + chunk] = (payoff.std(1) / np.sqrt(n_paths)).numpy()
    return price, stderr


# --------------------------------------------------------------------------- #
# Neural network
# --------------------------------------------------------------------------- #
def make_mlp(width=128, activation=nn.ReLU, seed=0):
    """1 -> width -> 1 perceptron with one hidden layer."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(1, width), activation(), nn.Linear(width, 1))


def to_tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32)).reshape(-1, 1)


@dataclass
class TrainLog:
    steps: list = field(default_factory=list)
    train_mse: list = field(default_factory=list)
    test_mse: list = field(default_factory=list)


def train(model, X_train, y_train, X_test, y_test, *, optimizer="sgd", lr=1e-3,
          n_steps=50_000, batch_size=2_500, log_every=2_500, seed=0):
    """Mini-batch training on the MSE loss.

    ``optimizer='sgd'`` is plain stochastic gradient descent, as in the original
    course project; ``'adam'`` is offered for comparison. The logged MSEs are
    measured against the labels given (which may themselves be noisy).
    """
    Xtr, ytr, Xte, yte = map(to_tensor, (X_train, y_train, X_test, y_test))
    opt = (torch.optim.SGD if optimizer == "sgd" else torch.optim.Adam)(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    log = TrainLog()
    for step in range(n_steps + 1):
        if step % log_every == 0:
            with torch.no_grad():
                log.steps.append(step)
                log.train_mse.append(loss_fn(model(Xtr), ytr).item())
                log.test_mse.append(loss_fn(model(Xte), yte).item())
        if step == n_steps:
            break
        idx = torch.randint(len(Xtr), (batch_size,), generator=g)
        opt.zero_grad()
        loss_fn(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    return log


def predict(model, x):
    with torch.no_grad():
        return model(to_tensor(x)).numpy().ravel()


def network_vega(model, x):
    """d(network output)/d(sigma), by automatic differentiation."""
    xt = to_tensor(x).requires_grad_(True)
    model(xt).sum().backward()
    return xt.grad.numpy().ravel()
