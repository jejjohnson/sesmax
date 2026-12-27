"""The scales of a covariance from the evidence of several windows."""

from __future__ import annotations

import re
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sesmax_experiment.mapping import SeparableParts, fit_covariance, log_evidence
from sesmax_experiment.problem import PointObservations


DAYS, SIDE = 14.0, 30.0
#: Two scales, whose slow one is longer than a window.
TRUTH = {
    "length": np.log([1.5, 3.5]),
    "time": np.log([2.0, 20.0]),
    "size": np.log([0.05, 0.1]),
}
START = {
    "length": np.log([1.5, 3.0]),
    "time": np.log([5.0, 10.0]),
    "size": np.log([0.07, 0.07]),
}


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _two_scales(scales: Any) -> kl.AbstractKernel:
    def of_one(index: int) -> kl.AbstractKernel:
        time, length = jnp.exp(scales["time"][index]), jnp.exp(scales["length"][index])
        return kl.RBF(
            lengthscale=jnp.stack([time, length, length]),
            variance=jnp.exp(2.0 * scales["size"][index]),
        )

    return kl.Sum(of_one(0), of_one(1))


def _drawn(seed: int, count: int = 350, noise: float = 0.01) -> PointObservations:
    """Points of a field drawn from the two scales, at random in a window."""
    draw = np.random.default_rng(seed)
    times = draw.uniform(0.0, DAYS, count)
    coords = draw.uniform(0.0, SIDE, (count, 2))
    points = jnp.asarray(np.column_stack([times, coords]))
    gram = np.asarray(_two_scales(TRUTH).gram(points)) + 1e-10 * np.eye(count)
    field = np.linalg.cholesky(gram) @ draw.normal(size=count)
    return PointObservations(
        values=jnp.asarray(field + noise * draw.normal(size=count)),
        std=0.01,
        coords=jnp.asarray(coords),
        times=jnp.asarray(times),
        valid=jnp.ones(count, dtype=bool),
        observable="ssh",
    )


def _wide(scales: Any) -> Any:
    """A normal of width 3 in the logarithms, around the start."""
    return -0.5 * sum(jnp.sum((scales[k] - START[k]) ** 2) for k in START) / 3.0**2


@pytest.mark.slow
def test_six_windows_find_the_scales_that_one_does_not() -> None:
    """One window finds the slow time by luck, and this one is 73 % off.

    In 9 draws six windows were within 16 % each time, and one window was more
    than 20 % off in 4.
    """
    windows = [_drawn(seed) for seed in range(42, 48)]
    fit = fit_covariance(_two_scales, START, windows, log_prior=_wide)
    assert bool(fit.converged)
    for name, truth in TRUTH.items():
        np.testing.assert_allclose(
            np.exp(fit.scales[name] - truth), 1.0, atol=0.2, err_msg=name
        )
    alone = fit_covariance(_two_scales, START, windows[:1], log_prior=_wide)
    assert abs(float(jnp.exp(alone.scales["time"][1] - TRUTH["time"][1])) - 1.0) > 0.4


def test_the_evidence_is_the_density_of_the_valid_points() -> None:
    """Windows of 12 and 20 points, dates far from zero, and rows that do not count."""
    short, long = _drawn(0, count=12), _drawn(1, count=20)
    valid = np.arange(20) % 3 > 0
    far = PointObservations(
        values=jnp.where(valid, long.values, jnp.nan),
        std=jnp.linspace(0.01, 0.02, 20),
        coords=long.coords,
        times=long.times + 1.0e4,
        valid=jnp.asarray(valid),
        observable="ssh",
    )
    kernel = _two_scales(TRUTH)
    expected = []
    for window, rows in ((short, np.ones(12, bool)), (far, valid)):
        points = np.column_stack([window.times, window.coords])[rows]
        std = np.broadcast_to(np.asarray(window.std), rows.shape)[rows]
        gram = np.asarray(kernel(jnp.asarray(points), jnp.asarray(points)))
        expected.append(
            multivariate_normal(cov=gram + np.diag((1.5 * std) ** 2)).logpdf(
                np.asarray(window.values)[rows]
            )
        )
    found = log_evidence(kernel, [short, far], noise=1.5)
    np.testing.assert_allclose(found, expected, rtol=1e-6)


def test_the_gradient_adds_up_over_the_windows() -> None:
    windows = [_drawn(0, count=12), _drawn(1, count=12)]
    scales = jax.tree.map(jnp.asarray, START)

    def total(scales: Any, some: list[PointObservations]) -> Any:
        return jnp.sum(log_evidence(_two_scales(scales), some))

    together = jax.grad(total)(scales, windows)
    each = [jax.grad(total)(scales, [window]) for window in windows]
    apart = jax.tree.map(lambda *leaves: sum(leaves), *each)
    for name in START:
        np.testing.assert_allclose(together[name], apart[name], rtol=1e-9)


def test_without_data_the_fit_is_the_mode_of_the_prior() -> None:
    window = _drawn(0, count=5)
    empty = PointObservations(
        values=window.values,
        std=0.01,
        coords=window.coords,
        times=window.times,
        valid=jnp.zeros(5, dtype=bool),
        observable="ssh",
    )
    mode = {"length": np.log([2.0, 5.0]), "time": np.log([4.0, 40.0])}

    def log_prior(scales: Any) -> Any:
        off = [scales["size"] + 2.0, *(scales[k] - mode[k] for k in mode)]
        return -0.5 * sum(jnp.sum(each**2) for each in off)

    fit = fit_covariance(_two_scales, START, [empty], log_prior=log_prior)
    for name, value in {**mode, "size": -2.0}.items():
        np.testing.assert_allclose(fit.scales[name], value, atol=1e-4)
    assert float(fit.noise) == 1.0
    assert fit.log_evidence.tolist() == [0.0]


def test_the_noise_is_fitted_or_kept() -> None:
    """Noise four times as large as the observations say."""
    windows = [_drawn(seed, count=100, noise=0.04) for seed in (0, 1)]
    settings = {"log_prior": lambda size: -0.5 * (size / 3.0) ** 2}

    def kernel_of(size: Any) -> kl.AbstractKernel:
        return _two_scales({**TRUTH, "size": TRUTH["size"] + size})

    fitted = fit_covariance(kernel_of, 0.0, windows, **settings)
    # a standard deviation from 200 points is good to 5 %, and the fast scale of the
    # field, which few pairs of points resolve, passes for noise in part
    assert float(fitted.noise) == pytest.approx(4.0, rel=0.3)
    kept = fit_covariance(kernel_of, 0.0, windows, fit_noise=False, **settings)
    assert float(kept.noise) == 1.0
    assert float(kept.log_evidence.sum()) < float(fitted.log_evidence.sum())


def test_a_fit_that_cannot_start_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one window"):
        fit_covariance(_two_scales, START, [], log_prior=_wide)
    with pytest.raises(ValueError, match="at least one window"):
        log_evidence(kl.RBF(), [])
    twice = PointObservations(
        values=jnp.array([0.0, 1.0]),
        std=0.0,
        coords=jnp.zeros((2, 2)),
        times=jnp.zeros(2),
        valid=jnp.ones(2, dtype=bool),
        observable="ssh",
    )
    with pytest.raises(Exception, match="the cost at the start is not finite"):
        fit_covariance(_two_scales, START, [twice], log_prior=_wide)


class _Counted(kl.AbstractPointwiseKernel):
    """A pattern in place that counts how often it is computed."""

    kernel: kl.AbstractKernel
    calls: list[int] = eqx.field(static=True)

    def pairwise(self, x: Any, y: Any) -> Any:
        return self.kernel.pairwise(x, y)

    def gram(self, X: Any) -> Any:
        jax.debug.callback(lambda: self.calls.append(1))
        return self.kernel.gram(X)


def _split(calls: list[int]) -> SeparableParts:
    """The two scales, of which the lengths are not fitted."""
    lengths = np.exp(START["length"])

    def in_time(scales: Any) -> list[kl.AbstractKernel]:
        return [
            kl.RBF(
                lengthscale=jnp.exp(scales["time"][index]),
                variance=jnp.exp(2.0 * scales["size"][index]),
            ).select((0,))
            for index in range(2)
        ]

    patterns = [
        _Counted(kl.RBF(lengthscale=each).select((1, 2)), calls) for each in lengths
    ]
    return SeparableParts(patterns, in_time)


def test_fixed_patterns_give_the_fit_of_the_whole_kernel() -> None:
    windows = [_drawn(0, count=30), _drawn(1, count=20)]
    start = {name: jnp.asarray(START[name]) for name in ("time", "size")}
    calls: list[int] = []
    parts = _split(calls)

    def prior(scales: Any) -> Any:
        return -0.5 * sum(jnp.sum((scales[k] - start[k]) ** 2) for k in start)

    settings = {"log_prior": prior, "max_steps": 12}
    found = fit_covariance(parts, start, windows, **settings)
    # each of the two patterns once in each of the two windows, whatever the steps
    assert found.n_steps > 1
    assert len(calls) == 4
    plain = fit_covariance(lambda scales: parts(scales), start, windows, **settings)
    # the same steps, which take the same evidence and gradient
    np.testing.assert_allclose(found.log_evidence, plain.log_evidence, rtol=1e-8)
    for name in start:
        np.testing.assert_allclose(found.scales[name], plain.scales[name], atol=1e-6)


def _months(seed: int, count: int, months: int) -> tuple[PointObservations, np.ndarray]:
    """Many draws of the field at the points of one window, not all of which count."""
    seen = _drawn(seed, count)
    points = jnp.column_stack([seen.times, seen.coords])
    gram = np.asarray(_two_scales(TRUTH).gram(points)) + 0.01**2 * np.eye(count)
    draws = np.random.default_rng(seed).normal(size=(months, count))
    values = draws @ np.linalg.cholesky(gram).T
    valid = np.arange(count) % 9 != 0
    # what an invalid point holds does not matter
    values[:, ~valid] = np.nan
    return eqx.tree_at(lambda each: each.valid, seen, jnp.asarray(valid)), values


def _one_by_one(seen: PointObservations, values: np.ndarray) -> list[PointObservations]:
    return [
        eqx.tree_at(lambda each: each.values, seen, jnp.asarray(month))
        for month in values
    ]


def test_the_evidence_of_many_series_is_that_of_each() -> None:
    """In two windows with different numbers of points and series."""
    first, second = _months(1, 40, 3), _months(2, 25, 5)
    kernel = _two_scales(TRUTH)
    together = log_evidence(
        kernel, [first[0], second[0]], values=[first[1], second[1]], noise=1.3
    )
    alone = log_evidence(
        kernel, [*_one_by_one(*first), *_one_by_one(*second)], noise=1.3
    )
    assert together.shape == (8,)
    np.testing.assert_allclose(together, alone, rtol=1e-11)


@pytest.mark.parametrize("separable", [False, True])
def test_a_fit_to_many_series_is_that_to_one_window_each(separable: bool) -> None:
    pattern = kl.RBF(lengthscale=2.0).select((1, 2))

    def in_time(scales: Any) -> tuple[kl.AbstractKernel, ...]:
        length, size = jnp.exp(scales["time"]), jnp.exp(2.0 * scales["size"])
        return (kl.RBF(lengthscale=length, variance=size).select((0,)),)

    parts = SeparableParts(patterns=(pattern,), in_time=in_time)
    kernel_of = parts if separable else (lambda scales: pattern * in_time(scales)[0])
    start = {"time": np.log(5.0), "size": np.log(0.07)}

    def log_prior(scales: Any) -> Any:
        return -0.5 * sum((scales[name] - start[name]) ** 2 for name in start)

    seen, values = _months(3, 40, 4)
    settings = {"log_prior": log_prior, "fit_noise": False}
    together = fit_covariance(kernel_of, start, [seen], values=[values], **settings)
    alone = fit_covariance(kernel_of, start, _one_by_one(seen, values), **settings)
    assert together.converged and alone.converged
    for name in start:
        np.testing.assert_allclose(together.scales[name], alone.scales[name], atol=1e-6)
        assert abs(float(together.scales[name]) - start[name]) > 0.05
    np.testing.assert_allclose(together.log_evidence, alone.log_evidence, rtol=1e-8)


def test_the_series_must_fit_the_windows() -> None:
    seen, values = _months(1, 20, 2)
    for wrong in ([values, values], [values[:, 1:]], [values[0]]):
        with pytest.raises(ValueError, match="one array"):
            log_evidence(_two_scales(TRUTH), [seen], values=wrong)


@pytest.mark.parametrize("many", [False, True])
def test_the_evidence_and_its_gradient_compile(many: bool) -> None:
    first, second = _months(1, 20, 3), _months(2, 15, 2)
    sets = [first[0], second[0]]
    values = [first[1], second[1]] if many else None

    def total(noise: Any) -> Any:
        kernel = _two_scales(TRUTH)
        return jnp.sum(log_evidence(kernel, sets, values=values, noise=noise))

    expected, slope = jax.value_and_grad(total)(1.2)
    found, compiled = jax.jit(jax.value_and_grad(total))(1.2)
    np.testing.assert_allclose(found, expected, rtol=1e-10)
    np.testing.assert_allclose(compiled, slope, rtol=1e-10)


def test_the_evidence_of_many_series_takes_one_factor() -> None:
    seen, values = _months(1, 20, 6)
    program = jax.make_jaxpr(
        lambda noise: log_evidence(
            _two_scales(TRUTH), [seen], values=[values], noise=noise
        )
    )(1.0)
    shapes = re.findall(r":f64\[([\d,]+)\] = cholesky\b", str(program))
    # a matrix of the valid points, not one per series
    assert set(shapes) == {"17,17"}
