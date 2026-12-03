import numpy as np
import pytest

from nnpricing import K, R, S0, T, bs_call, bs_vega, make_mlp, mc_call_euler, network_vega, train, predict


def test_bs_known_value_and_limits():
    # S0=100, K=105, r=1%, T=1, sigma=20%: d1 = -0.09395, d2 = -0.29395  ->  C = 6.2973
    assert bs_call(0.2) == pytest.approx(6.2973, abs=1e-3)
    # sigma -> 0: intrinsic value of the forward, here 0 (out of the money)
    assert bs_call(1e-6) == pytest.approx(max(S0 - K * np.exp(-R * T), 0), abs=1e-8)
    # price is increasing in sigma and bounded by S0
    p = bs_call(np.linspace(0.01, 2, 200))
    assert np.all(np.diff(p) > 0) and p.max() < S0


def test_bs_vega_matches_finite_difference():
    s, h = np.array([0.1, 0.5, 1.5]), 1e-5
    fd = (bs_call(s + h) - bs_call(s - h)) / (2 * h)
    assert np.allclose(bs_vega(s), fd, rtol=1e-6)


@pytest.mark.parametrize("common", [True, False])
def test_mc_labels_within_confidence_band(common):
    sig = np.array([0.1, 0.3, 0.6, 1.0])
    price, se = mc_call_euler(sig, n_paths=50_000, n_steps=50, common=common, seed=3)
    # Euler bias is O(dt) and small next to 4 standard errors here
    assert np.all(np.abs(price - bs_call(sig)) < 4 * se + 0.05)


def test_common_paths_give_smooth_labels():
    sig = np.linspace(0.2, 0.4, 50)
    crn, _ = mc_call_euler(sig, n_paths=5_000, n_steps=20, common=True, seed=0)
    fresh, _ = mc_call_euler(sig, n_paths=5_000, n_steps=20, common=False, seed=0)
    # second differences: smooth curve vs independent noise
    assert np.abs(np.diff(crn, 2)).mean() < 0.1 * np.abs(np.diff(fresh, 2)).mean()


def test_network_learns_price_and_autograd_vega():
    sig = np.linspace(0.05, 2, 2_000)
    m = make_mlp(64, seed=0)
    train(m, sig, bs_call(sig), sig[:10], bs_call(sig[:10]), optimizer="adam",
          lr=1e-2, n_steps=3_000, batch_size=500, log_every=1_000)
    assert np.sqrt(np.mean((predict(m, sig) - bs_call(sig)) ** 2)) < 0.5
    v = network_vega(m, np.array([0.5, 1.0]))
    assert np.allclose(v, bs_vega(np.array([0.5, 1.0])), rtol=0.15)
