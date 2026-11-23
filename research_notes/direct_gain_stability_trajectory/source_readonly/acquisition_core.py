"""Gaussian-mixture active acquisition utilities (NumPy; optional high-order SciPy).

The likelihood assumes conditionally independent channels given (model, class).
D and U are Gauss-Hermite NUMERICAL APPROXIMATIONS, measured in nats, not
closed-form/exact mutual information. Integration uses model parameters only;
no hidden sample values or test labels enter utility computation. Negative
quadrature estimates are deliberately not clipped: callers can audit accuracy.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import time

import numpy as np


def _logsumexp(a, axis, keepdims=False):
    peak = np.max(a, axis=axis, keepdims=True)
    out = peak + np.log(np.sum(np.exp(a - peak), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


class GaussianCommittee:
    """A fixed diagonal Gaussian likelihood committee, shape (M, C, D).

    All supplied log_joint arrays are normalized internally. Thus a singleton
    model can evaluate log_joint[:, m:m+1, :] without altering the shared
    committee used for diagnosis. Model weights update jointly with classes.
    """

    def __init__(self, mu, var, batch_size=24, cache_max_bytes=128 * 1024**2):
        self.mu = np.array(mu, dtype=np.float64, copy=True)
        self.var = np.array(var, dtype=np.float64, copy=True)
        if self.mu.ndim != 3 or self.mu.shape != self.var.shape:
            raise ValueError("mu and var must have identical (M,C,D) shape")
        if min(self.mu.shape) < 1:
            raise ValueError("empty model, class, or channel dimension")
        if not np.isfinite(self.mu).all() or not np.isfinite(self.var).all():
            raise ValueError("parameters must be finite")
        if not (self.var > 0).all():
            raise ValueError("variances must be strictly positive")
        if int(batch_size) < 1 or int(cache_max_bytes) < 0:
            raise ValueError("batch_size must be positive; cache budget nonnegative")
        self.M, self.C, self.D = self.mu.shape
        self.K = self.M * self.C
        self.batch_size = int(batch_size)
        self.cache_max_bytes = int(cache_max_bytes)
        self.mu.flags.writeable = False
        self.var.flags.writeable = False
        self._quadratures = {}
        self._cache = OrderedDict()
        self._cache_bytes = 0

    def initial(self, n):
        if int(n) != n or n < 0:
            raise ValueError("n must be a nonnegative integer")
        return np.full((int(n), self.M, self.C), -np.log(self.K))

    def _posterior(self, log_joint):
        a = np.asarray(log_joint, dtype=np.float64)
        if a.ndim != 3 or a.shape[1:] != (self.M, self.C):
            raise ValueError("log_joint must have shape (N,M,C)")
        if not np.isfinite(a).all():
            raise ValueError("log_joint must be finite (use finite log probabilities)")
        return a - _logsumexp(a, axis=(1, 2), keepdims=True)

    def observe(self, log_joint, channel, values):
        posterior = self._posterior(log_joint)
        channels = np.asarray(channel)
        values = np.asarray(values, dtype=np.float64)
        n = len(posterior)
        if channels.shape != (n,) or values.shape != (n,):
            raise ValueError("channel and values must each have shape (N,)")
        if not np.issubdtype(channels.dtype, np.integer):
            raise ValueError("channel must have integer dtype")
        if ((channels < 0) | (channels >= self.D)).any():
            raise ValueError("channel out of range")
        if not np.isfinite(values).all():
            raise ValueError("observations must be finite")
        means = self.mu[:, :, channels].transpose(2, 0, 1)
        variances = self.var[:, :, channels].transpose(2, 0, 1)
        ll = -0.5 * (np.log(2 * np.pi * variances)
                     + (values[:, None, None] - means)**2 / variances)
        return self._posterior(posterior + ll)

    def predict(self, log_joint):
        posterior = self._posterior(log_joint)
        return np.exp(_logsumexp(posterior, axis=1))

    def _integration_likelihoods(self, channel, nodes):
        key = (nodes, channel)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if nodes not in self._quadratures:
            if nodes <= 321:
                x, w = np.polynomial.hermite.hermgauss(nodes)
                w = w / np.sqrt(np.pi)
            else:
                try:
                    from scipy.special import roots_hermitenorm
                except ImportError as exc:
                    raise RuntimeError("Quadrature orders >321 require scipy.special.roots_hermitenorm") from exc
                z, w = roots_hermitenorm(nodes)
                x, w = z / np.sqrt(2.0), w / np.sqrt(2.0 * np.pi)
            if not (np.isfinite(x).all() and np.isfinite(w).all() and (w >= 0).all()
                    and np.isclose(w.sum(), 1.0, atol=1e-12)):
                raise FloatingPointError("Invalid Gaussian quadrature nodes or weights")
            self._quadratures[nodes] = (x, w)
        x, w = self._quadratures[nodes]
        means = self.mu[:, :, channel].reshape(self.K)
        variances = self.var[:, :, channel].reshape(self.K)
        points = (means[:, None] + np.sqrt(2 * variances[:, None]) * x).reshape(-1)
        # Axes: source component * quadrature node, likelihood model, class.
        ll = (-0.5 * (np.log(2 * np.pi * variances)[None, :]
               + (points[:, None] - means[None, :])**2 / variances[None, :]))
        ll = ll.reshape(self.K * nodes, self.M, self.C)
        own_ll = -0.5 * np.log(2 * np.pi * variances[:, None]) - x[None, :]**2
        max_ll = ll.max(axis=(1, 2))
        scaled_density = np.exp(ll - max_ll[:, None, None])
        value = (ll, own_ll, w, scaled_density, max_ll)
        size = sum(v.nbytes for v in value)
        while self._cache and self._cache_bytes + size > self.cache_max_bytes:
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= sum(v.nbytes for v in old)
        if size <= self.cache_max_bytes:
            self._cache[key] = value
            self._cache_bytes += size
        return value

    def utilities(self, log_joint, quadrature_nodes=11, batch_size=None, backend="scaled_matmul"):
        """Return (I(Y;Xj|O), E_Y I(M;Xj|Y,O), mean separation).

        The third score is Var_Y(E[Xj|Y,O]) / E_(M,Y)[Var(Xj|M,Y)].
        It is an explicitly non-information-theoretic heuristic; its denominator
        is component noise, excluding model disagreement. Previously acquired
        channels and unavailable channels must be masked by the caller.
        backend="log_reference" retains the original log-sum-exp computation
        for independent numerical parity audits. The default avoids the large
        (batch, integration_point, model, class) broadcast intermediate.
        """
        if int(quadrature_nodes) != quadrature_nodes or quadrature_nodes < 2:
            raise ValueError("quadrature_nodes must be an integer >= 2")
        nodes = int(quadrature_nodes)
        batch = self.batch_size if batch_size is None else int(batch_size)
        if batch < 1:
            raise ValueError("batch_size must be positive")
        if backend not in ("scaled_matmul", "log_reference"):
            raise ValueError("backend must be scaled_matmul or log_reference")
        posterior = self._posterior(log_joint)
        n = len(posterior)
        discriminative = np.zeros((n, self.D))
        uncertainty = np.zeros_like(discriminative)
        disagreement = np.zeros_like(discriminative)
        source_class = np.arange(self.K) % self.C
        # Feature first: each cached likelihood matrix is built at most once
        # in this invocation, even when its size exceeds the LRU cache budget.
        for j in range(self.D):
            ll, own_ll, weights_q, scaled_density, max_ll = self._integration_likelihoods(j, nodes)
            for start in range(0, n, batch):
                stop = min(start + batch, n)
                logw = posterior[start:stop]
                weights_mc = np.exp(logw).reshape(-1, self.K)
                log_py = _logsumexp(logw, axis=1)
                # Correct joint marginalization retains posterior M|Y,
                # rather than averaging models uniformly after observations.
                if backend == "log_reference":
                    log_pxy = _logsumexp(ll[None, :, :, :] + logw[:, None, :, :], axis=2)
                    log_px = _logsumexp(log_pxy, axis=2).reshape(-1, self.K, nodes)
                    log_cond = (log_pxy - log_py[:, None, :]).reshape(-1, self.K, nodes, self.C)
                    log_own_class = np.take_along_axis(
                        log_cond, source_class[None, :, None, None], axis=3)[..., 0]
                else:
                    # Batched C matrix products: (C,B,M) @ (C,M,P).
                    # A per-point log-density offset is common to all classes.
                    # Very small joint masses are floored only before logs;
                    # exact log-domain fallback handles affected source terms.
                    joint_scaled = np.matmul(
                        np.exp(logw).transpose(2, 0, 1),
                        scaled_density.transpose(2, 1, 0)).transpose(1, 2, 0)
                    tiny = np.finfo(np.float64).tiny
                    own_joint = np.take_along_axis(
                        joint_scaled.reshape(-1, self.K, nodes, self.C),
                        source_class[None, :, None, None], axis=3)[..., 0]
                    log_own_class = (np.log(np.maximum(own_joint, tiny))
                                     + max_ll.reshape(1, self.K, nodes)
                                     - log_py[:, source_class, None])
                    marginal_scaled = joint_scaled.sum(axis=2)
                    log_px = (np.log(np.maximum(marginal_scaled, tiny))
                              + max_ll[None, :]).reshape(-1, self.K, nodes)
                    # Only the class of the source quadrature component enters
                    # the integral. Resolve underflow at those individual
                    # points in log space, rather than recomputing whole rows.
                    relevant = (weights_mc[:, :, None] * weights_q[None, None, :]) > 0
                    row, component, q = np.nonzero((own_joint < tiny) & relevant)
                    if len(row):
                        point = component * nodes + q
                        cls = source_class[component]
                        exact = _logsumexp(ll[point, :, cls] + logw[row, :, cls], axis=1)
                        log_own_class[row, component, q] = exact - log_py[row, cls]
                    row, component, q = np.nonzero(
                        (marginal_scaled.reshape(-1, self.K, nodes) < tiny) & relevant)
                    if len(row):
                        point = component * nodes + q
                        exact = _logsumexp(ll[point] + logw[row], axis=(1, 2))
                        log_px[row, component, q] = exact
                quadrature_weights = weights_mc[:, :, None] * weights_q[None, None, :]
                discriminative[start:stop, j] = np.sum(
                    quadrature_weights * (log_own_class - log_px), axis=(1, 2))
                uncertainty[start:stop, j] = np.sum(
                    quadrature_weights * (own_ll[None, :, :] - log_own_class), axis=(1, 2))
                py = np.exp(log_py)
                means_y = np.sum(np.exp(logw - log_py[:, None, :])
                                 * self.mu[None, :, :, j], axis=1)
                mean_all = np.sum(py * means_y, axis=1, keepdims=True)
                between = np.sum(py * (means_y - mean_all)**2, axis=1)
                noise = np.sum(weights_mc * self.var[:, :, j].reshape(1, self.K), axis=1)
                disagreement[start:stop, j] = between / noise
        return discriminative, uncertainty, disagreement


def self_check():
    results = {"method": "finite Gauss-Hermite quadrature, not exact MI", "checks": {}}
    checks = results["checks"]
    mu = np.array([[[-0.7, 0.1], [-0.7, 0.1]], [[0.9, 0.5], [0.9, 0.5]]])
    committee = GaussianCommittee(mu, np.ones_like(mu))
    d, u, _ = committee.utilities(committee.initial(2))
    checks["identical_classes_zero_D"] = bool(np.max(np.abs(d)) < 1e-12)
    results["identical_classes_max_abs_D"] = float(np.max(np.abs(d)))
    mu = np.array([[[-1.5, 0.2], [1.5, -0.2]], [[-1.5, 0.2], [1.5, -0.2]]])
    committee = GaussianCommittee(mu, np.ones_like(mu))
    d, u, _ = committee.utilities(committee.initial(2))
    checks["identical_models_zero_U"] = bool(np.max(np.abs(u)) < 1e-12)
    checks["separated_classes_positive_D"] = bool(d[0, 0] > 0.1)
    results["separated_classes_D"] = d[0].tolist()
    results["identical_models_max_abs_U"] = float(np.max(np.abs(u)))
    rng = np.random.default_rng(20261118)
    mu = rng.normal(0, 0.9, (3, 4, 5))
    var = rng.uniform(0.8, 1.4, mu.shape)
    committee = GaussianCommittee(mu, var, batch_size=3)
    state = committee.observe(committee.initial(7), np.arange(7) % 5, rng.normal(size=7))
    d11, u11, h11 = committee.utilities(state, 11)
    d21, u21, _ = committee.utilities(state, 21)
    d41, u41, _ = committee.utilities(state, 41)
    swapped = GaussianCommittee(mu.transpose(1, 0, 2), var.transpose(1, 0, 2))
    ds, us, _ = swapped.utilities(state.transpose(0, 2, 1), 11)
    chain_error = float(np.max(np.abs(d11 + u11 - ds - us)))
    checks["class_model_exchange_chain_rule"] = chain_error < 1e-11
    results["class_model_exchange_max_error"] = chain_error
    results["quadrature_11_vs_21_max_abs_D"] = float(np.max(np.abs(d11 - d21)))
    results["quadrature_11_vs_21_max_abs_U"] = float(np.max(np.abs(u11 - u21)))
    results["quadrature_21_vs_41_max_abs_D"] = float(np.max(np.abs(d21 - d41)))
    results["quadrature_21_vs_41_max_abs_U"] = float(np.max(np.abs(u21 - u41)))
    checks["fixed_moderate_state_quadrature_sensitivity_below_0_005"] = bool(
        max(np.max(np.abs(d11 - d21)), np.max(np.abs(u11 - u21))) < 0.005)
    checks["posterior_normalized"] = bool(np.allclose(np.exp(state).sum(axis=(1, 2)), 1))
    checks["predict_normalized"] = bool(np.allclose(committee.predict(state).sum(axis=1), 1))
    checks["finite_outputs"] = bool(all(np.isfinite(a).all() for a in (d11, u11, h11)))
    checks["moderate_example_nonnegative_with_numerical_tolerance"] = bool(
        min(d11.min(), u11.min(), h11.min()) >= -1e-10)
    db, ub, hb = committee.utilities(state, 11, batch_size=1)
    checks["batch_invariance"] = bool(all(np.allclose(a, b, atol=1e-13, rtol=1e-13)
                                         for a, b in ((db, d11), (ub, u11), (hb, h11))))
    single = GaussianCommittee(mu[:1], var[:1])
    _, single_u, _ = single.utilities(state[:, :1, :])
    checks["single_model_slice_renormalization_and_zero_U"] = bool(np.max(np.abs(single_u)) < 1e-12)
    results["limitations"] = [
        "Accuracy checks concern fixed moderate synthetic states only; sharp mixtures require sensitivity audits.",
        "Conditional independence is a model assumption, not a verified property of TEP or arbitrary SCMs.",
        "Utilities do not mask acquired channels and cannot prevent repeated acquisition by the caller.",
        "Negative numerical estimates are returned unchanged, not silently clipped."]
    results["passed"] = all(checks.values())
    return results


def benchmark_backends(train_data=None):
    """Compare identical quadrature rules; reads SCM TRAIN arrays only."""
    rng = np.random.default_rng(20261118)
    mu = rng.normal(0, 0.9, (3, 4, 5))
    model = GaussianCommittee(mu, rng.uniform(0.8, 1.4, mu.shape))
    state = model.observe(model.initial(24), np.arange(24) % 5, rng.normal(size=24))
    cases = [("moderate_synthetic", model, state)]
    extreme_state = model.initial(24) - rng.uniform(0, 1200, (24, 3, 4))
    cases.append(("extreme_posterior_synthetic", model, extreme_state))
    if train_data is not None:
        with np.load(train_data, allow_pickle=False) as z:
            train_y, train_x = z["train_y"], z["train_x"]
            ids = np.concatenate([np.flatnonzero(train_y == c)[:2] for c in np.unique(train_y)])
            for scenario in ("clean", "perturbed"):
                fitted = GaussianCommittee(z[f"mu_{scenario}"], z[f"var_{scenario}"])
                observed = fitted.initial(len(ids))
                for channel in (0, 4):
                    observed = fitted.observe(observed, np.full(len(ids), channel, dtype=int),
                                              train_x[ids, channel])
                states = np.concatenate([fitted.initial(len(ids)), observed])
                cases.append((f"SCM_train_{scenario}", fitted, states))
    rows = []
    for name, model, state in cases:
        for nodes in (11, 41, 161):
            for j in range(model.D):
                model._integration_likelihoods(j, nodes)
            start = time.perf_counter()
            reference = model.utilities(state, nodes, backend="log_reference")
            reference_seconds = time.perf_counter() - start
            start = time.perf_counter()
            optimized = model.utilities(state, nodes, backend="scaled_matmul")
            optimized_seconds = time.perf_counter() - start
            errors = [float(np.max(np.abs(a - b))) for a, b in zip(reference, optimized)]
            rows.append({"case": name, "nodes": nodes, "states": len(state),
                         "max_abs_error_D_U_mean_separation": errors,
                         "reference_seconds": reference_seconds,
                         "scaled_matmul_seconds": optimized_seconds,
                         "speedup": reference_seconds / optimized_seconds,
                         "passed": bool(max(errors) < 1e-9 and all(np.isfinite(a).all() for a in optimized))})
    high_order = {"nodes": 641, "uses": "scipy.special.roots_hermitenorm"}
    try:
        check_model = cases[0][1]
        hi = check_model.utilities(cases[0][2][:2], 641)
        x, w = check_model._quadratures[641]
        high_order.update({"available": True, "finite_outputs": bool(all(np.isfinite(a).all() for a in hi)),
                           "weight_sum": float(w.sum()), "normal_second_moment": float(np.sum(w * 2*x*x))})
    except RuntimeError as exc:
        high_order.update({"available": False, "reason": str(exc)})
    return {"passed": all(r["passed"] for r in rows), "tolerance": 1e-9,
            "train_data_path": str(train_data) if train_data else None,
            "data_access": "mu/var likelihood parameters, train_y and train_x only; no validation/test results",
            "timing": "one warm likelihood-cache call per backend; local CPU, not a universal speed claim",
            "numpy_version": np.__version__, "comparisons": rows, "high_order_check": high_order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--benchmark-backends", action="store_true")
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.self_check or args.benchmark_backends):
        parser.error("use --self-check or --benchmark-backends, or import GaussianCommittee")
    report = benchmark_backends(args.train_data) if args.benchmark_backends else self_check()
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
