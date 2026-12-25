# Experiment problems

The estimation half of `sesmax-experiment`: a `Problem` says which of the state, the parameters and the forcing are unknown, with what priors, over which `TimeWindow` and against which `Observations` or `PointObservations`, and the verbs `simulate` and `estimate` use it. The unknowns map a path to a `Gaussian` or, for a prior whose square root is an operator (a Kronecker product, a low-rank update), an `OperatorGaussian` (both re-exported from `sesmax_param`); what is not listed is fixed, and with no unknowns given the problem reads the defaults that the terms (`sesmax_param.priors`) and the components (`Component.priors`) declare. The control every method takes is whitened, $z = \mu_z + \Sigma_z^{1/2} w$, so the cost is $\mathcal{J}(w) = \frac{1}{2} \Vert w \Vert^2 + \frac{1}{2} \Vert r(w) \Vert^2$ with $r$ the stacked misfits divided by the observation error.

Run an estimation in float64 (`jax.enable_x64`): 4D-Var on a chaotic model loses digits in float32.

```python
import dataclasses

import jax
import optimistix as optx
import sesmax_experiment.problem as sxe
from sesmax_testing import Lorenz96

jax.config.update("jax_enable_x64", True)

model = Lorenz96.create(F=8.0)
window = sxe.TimeWindow(dt=0.05, n_steps=20)

# Simulate: x_t at the prior means, no observations needed
trajectory = sxe.simulate(sxe.Problem(model=model, state=state, window=window, observations=None))

# Estimate a state: y_t = x_t[::2] + ε_t, with σ_ε = 0.5
observations = sxe.Observations(values=y, std=0.5, operator=lambda s: s.x[::2])
problem = sxe.Problem(
    model=model,
    state=background,
    window=window,
    observations=observations,
    unknowns={"state": sxe.Gaussian(background, 1.0)},
)
result = sxe.estimate(problem, method=sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)))

# Estimate the state and a parameter together: one more key
joint = dataclasses.replace(
    problem,
    unknowns={"state": sxe.Gaussian(background, 1.0), "params.F": sxe.Gaussian(7.0, 1.0)},
)
result = sxe.estimate(joint, method=sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)))
print(result.estimate["params.F"], result.dof_signal)
```

## Compare methods on the same problem

One problem goes to every method, so a difference in the answer is a difference in the method. `LeastSquares` takes the residual $(w, r)$ of `Problem.residual` with optimistix's `LevenbergMarquardt` or argminax's `GaussNewtonCG`; both need forward-mode products through the window, so the problem gets `adjoint=diffrax.DirectAdjoint()`. `Ensemble` hands the problem to a filterax process such as `filterax.EKI`, which moves members drawn from the whitened prior to fit $G(w) = -r(w)$ to zero, so the prior enters once, through the draw, and for a linear $r$ the members at pseudo-time 1 are the posterior; the members come back in `EstimateResult.members` and there is no covariance. `VariationalMethod` hands a problem whose one unknown is the initial state to vardax's `StrongFourDVar` or `WeakFourDVar` (with `model_err_cov_op`), through `sesmax_core.da.VardaxForwardModel`; it needs `sesmax-experiment[da]`. Over the windows of a year, `Minimise` and `LeastSquares` compile in the first one only, if the observations of every window are padded to one length, its time counts from its own start and its functions are the same objects.

```python
import diffrax as dfx
import filterax as fx
import vardax as vdx
from argminax.solve import GaussNewtonCG

forward = dataclasses.replace(joint, adjoint=dfx.DirectAdjoint())
for problem, method in (
    (joint, sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8))),
    (forward, sxe.LeastSquares(optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8))),
    (forward, sxe.LeastSquares(GaussNewtonCG(rtol=1e-8, atol=1e-8))),
    (joint, sxe.Ensemble(fx.EKI, n_members=50)),
):
    result = sxe.estimate(problem, method=method)

# the state alone: 4D-Var, with a model error of standard deviation 1e-3 per step
state_only = dataclasses.replace(joint, model=Lorenz96.create(F=8.0), unknowns={"state": sxe.Gaussian(background, 1.0)})
eta = lx.DiagonalLinearOperator(jnp.full(40, 1e-3**2))
result = sxe.estimate(state_only, method=sxe.VariationalMethod(vdx.WeakFourDVar, {"model_err_cov_op": eta, "minimiser": optx.BFGS(rtol=1e-8, atol=1e-8), "max_steps": 10_000}))
```

On the Lorenz-96 twin of the tests (40 variables, 20 steps of 0.05, 400 observations of standard deviation 0.5, truth F = 8, prior F ~ N(7, 1), seed 0, float64), measured on one CPU:

| Method | Steps | Cost at the end | F | State error at the start (RMS) |
| --- | --- | --- | --- | --- |
| `Minimise(BFGS)` | 308 | 199.98 | 7.649 ± 0.108 | 0.330 |
| `LeastSquares(LevenbergMarquardt)` | 19 | 199.98 | 7.649 ± 0.108 | 0.330 |
| `LeastSquares(GaussNewtonCG)` | 18 | 199.98 | 7.649 ± 0.108 | 0.330 |
| `Ensemble(EKI, n_members=50)` | 5 | 356.09 | 7.896 ± 0.059 | 0.818 |

The three gradient methods find the same minimum of $\mathcal{J}$, the Gauss–Newton ones in a sixteenth of the steps of BFGS, because they see the least-squares structure of the cost. The ensemble inversion uses no gradient: filterax's default `DataMisfitController` reaches a pseudo-time of 1 in 5 iterations, and on this nonlinear window it ends above the minimum (356.09 against 199.98), with a state only a little closer to the truth than the background (0.818 against 0.932); its F is within two of its spreads of the truth. For the state alone with F = 8, `Variational(StrongFourDVar)` finds the minimum of `Minimise(BFGS)` (cost 204.65, whitened controls equal to $2 \times 10^{-8}$), and `Variational(WeakFourDVar)` with $\sigma_\eta = 10^{-3}$ is $1.4 \times 10^{-3}$ RMS away from it in the initial state, the part the model error absorbs.

## A control in a basis or a decoder

Whitening is one map from the numbers a method moves to the unknowns. An entry of the unknowns may be any `ControlMap`, the shape of vardax's `StateParameterization`: a map $z = g_\mathrm{dec}(\omega)$ with a penalty $\mathcal{R}(\omega)$, such as a reduced basis $z = \mu_z + \Phi \omega$ (`vardax.LinearParameterization`). `Gaussian` is the whitening map in the same shape, with `decode`, a penalty $\frac{1}{2} \Vert w \Vert^2$ and `init_control`. The problem takes the penalty to be a quadratic with a positive definite Hessian $H$, $\mathcal{R}(\omega) = \mathcal{R}(\hat\omega) + \frac{1}{2} (\omega - \hat\omega)^\top H (\omega - \hat\omega)$, and whitens it about its minimiser, $u = L^\top (\omega - \hat\omega)$ with $L L^\top = H$, so every method sees $\frac{1}{2} \Vert u \Vert^2$ and the problem has one control per mode. The minimiser $\hat\omega = \omega_0 - H^{-1} g$ comes from the gradient $g$ and the Hessian at $\omega_0$ = `init_control()`, and the problem checks the Hessian and the value of the penalty at a second point: a zero weight decay (a Hessian that is not positive definite) or a term of higher order is an error, not a penalty silently replaced by its quadratic. Every method starts at $u = 0$, which is $\hat\omega$ and not $\omega_0$; for a network with a weight decay about zero (`vardax.NeuralFieldParameterization`) that is the zero network, so centre its penalty on the weights it should start from. The trajectory is still that of the full model. `Problem.latent` gives $\omega$ back from the control, and `Problem.unknown_covariance` maps the covariance of the control to each unknown, $\Phi P \Phi^\top$ for a basis, so the part of the state outside the span has none.

`Ensemble` with a latent filter such as `filterax.LatentETKF` runs through the window on a problem whose one unknown is the state. The members are drawn in the latent control, the forecast is the model in the latent coordinates (`sesmax_core.TransformedModel`, a Galerkin projection for a basis), the observation operator is lifted through the decoder, and `EstimateResult.trajectory` holds the analysis mean at each saved time.

```python
modes = vdx.linear_basis(Phi, variance=1.0)  # Phi: (40, 12)
reduced = dataclasses.replace(forward, unknowns={"state": vdx.LinearParameterization(modes, background=background.x)})
result = sxe.estimate(reduced, method=sxe.LeastSquares(GaussNewtonCG(rtol=1e-10, atol=1e-10)))
filtered = sxe.estimate(reduced, method=sxe.Ensemble(fx.LatentETKF, n_members=30))
```

## A twin

A twin is the only place where an estimate can be wrong in a way we can see: the truth is a model of our own, the observations are drawn from it, and the estimate is scored against it. `twin` spins the truth up (`spinup` steps, so that it lies on its attractor), runs it over the window, replaces the values of each set of observations by a draw $y = h(x_\text{truth}) + \varepsilon$ from its own operator, error and mask, estimates, and returns a `TwinResult` with the RMS error of the estimate and of the prior mean by path (`diagnostix.skill.rmse`). The model that makes the truth must not be the one that assimilates it, or the twin shows the method in its best case, so `twin` refuses a truth equal to the problem's model. For the same reason, when the state is an unknown it needs `start=` or `spinup=` > 0, since a truth that starts at the background would make the state's estimate a best case.

```python
report = sxe.twin(Lorenz96.create(F=8.0), joint, method=method, key=jax.random.key(0), start=truth_state)
print(report.rmse, report.prior_rmse)
print(report.result.diagnose())
```

`EstimateResult.diagnose` adds, to the cost summaries, the mean and RMS of the innovation $d = r(0)$, the spread of the estimate, and $\chi^2 = d^\top S^{-1} d / N_y$ with $S = I + J_r J_r^\top$ in whitened units, which averages to 1 when the priors and the observation error are right. For a linear operator $S^{-1} d$ is the residual at the estimate, so $\chi^2 = d^\top r(\hat w) / N_y$ (filterax's `chi2_normalized`); it is also the diagnosis of the observation error by [Desroziers et al. (2005)](https://doi.org/10.1256/qj.05.108) in these units.

## A fit, an iteration at a time

A minimiser of $\mathcal{J}(w)$ is a loop with a state, $(w_i, s_i) \mapsto (w_{i+1}, s_{i+1})$, where $s_i$ is its memory (a quasi-Newton approximation of the Hessian, a trust-region radius). Given monitors, a record or checkpoints, `Minimise` steps the optimistix solver from the host, so an iteration plays the part of a chunk of a run: the fit monitors of `sesmax_experiment.monitor` are asked with the problem as the model and an `Iterate` as the state, the record gets the line a run writes (through the run's `HealthRecord`, with the cost, the gradient norm and $\mathcal{J} / (N_y / 2)$ beside it), and `FitCheckpointing` writes $(w_i, s_i)$. The control equals that of the one compiled call; without any of them `Minimise` stays that call. A fit continued from its checkpoint is the uninterrupted fit, while a fit continued from $w_i$ alone is another fit, because the memory $s_i$ is lost.

```python
from sesmax_experiment.monitor import CostMonitor, ExpectedCostMonitor, InnovationMonitor
from sesmax_experiment.run import every_chunks
from pipekit_experiment import JSONLWriter

checkpointing = sxe.FitCheckpointing(every_chunks(50), Path("fit"))
method = sxe.Minimise(
    optx.BFGS(rtol=1e-8, atol=1e-8),
    monitors=(CostMonitor(), ExpectedCostMonitor(problem.count), InnovationMonitor()),
    record=JSONLWriter(Path("fit.jsonl"), layout="flat", nonfinite="null"),
    checkpointing=checkpointing,
)
result = sxe.estimate(problem, method=method)

# continue from the last checkpoint, with the minimiser's memory
start = checkpointing.latest(method.initial(problem))
result = sxe.estimate(problem, method=dataclasses.replace(method, start=start))
```

With a prior that is too wide a fit goes on to fit the noise: its cost falls while its estimate gets worse. `HeldOutMonitor` follows observations that the cost does not see, such as the track of one satellite, ends the fit once their misfit has risen, and `Minimise` returns the iterate where it was smallest. That satellite has then helped to choose the estimate, so score the estimate against another.

```python
from sesmax_experiment.monitor import HeldOutMonitor

method = sxe.Minimise(solver, posterior=False, monitors=(HeldOutMonitor(left_out_track, patience=10),))
result = sxe.estimate(problem, method=method)

# in a twin, of the sets of observations of the problem the third is drawn and left out
report = sxe.twin(
    truth,
    problem,
    method=lambda held_out: sxe.Minimise(solver, monitors=(HeldOutMonitor(held_out),)),
    leave_out=2,
    key=jax.random.key(0),
)
```

A monitor that asks to stop raises `RunStopped`, as in a run, with its reason; when every monitor that asks says the state is good, `resumable` is true and `frame.state` is the iterate to continue from. Monitors read concrete numbers on the host, so a fit monitor given a traced iterate raises `TypeError`.

## A retrieval

A retrieval estimates a field from one image through its observation operator alone, with no model and no time: radtrax's var3d is one. Its problem has `model=None` and `TimeWindow.at(t0)`, the window of one time, which saves the state as it is ($T = 1$) and runs nothing, so the cost is $\mathcal{J}(w) = \frac{1}{2} \Vert w \Vert^2 + \frac{1}{2} \Vert (y - h(x_b + \Sigma^{1/2} w)) / \sigma_\varepsilon \Vert^2$, radtrax's `build_cost_xi` with a diagonal background. A problem with no model needs its unknowns given (there are no defaults to read), names only the state or the observations in them, and takes `Observations`, not `PointObservations`, which read an observable of the model.

```python
problem = sxe.Problem(
    model=None,
    state=background,
    window=sxe.TimeWindow.at(t0=0.0),
    observations=sxe.Observations(values=cube.ravel()[None], std=std, operator=h),
    unknowns={"state": sxe.Gaussian(background, std_b)},
)
method = sxe.Minimise(optx.BFGS(rtol=1e-10, atol=1e-10))
result = sxe.estimate(problem, method=method)
report = sxe.twin(None, problem, method=method, key=jax.random.key(0), start=true_field)
```

`Minimise`, `LeastSquares` and `Ensemble` solve it as they solve any problem. `VariationalMethod` refuses it, because vardax's 4D-Var runs a window of steps of a model. `twin` takes `truth=None` and the true field as `start`, and refuses a truth model or a spin-up. With a model and `TimeWindow.at`, `twin` refuses a `spinup` too, since no model is run in a window of one time; and the problem refuses an unknown that is a leaf of the model, since the data would not constrain it (a model is still useful there for `PointObservations`, which read it exactly).

## Read a field along a track

An observation scattered in space and time, such as the sea-surface height an altimeter saw, is a row of `PointObservations`. Its operator is $h = m \circ L \circ o$: the observable $o$ is a field the model can show, which its component names (`Component.observables`, each an `Observable` of `sesmax_core.component`); the reading $L$ is a functax plan from the coordinates of the field's own point and the window's step times to the places and times of the rows, which drops land and renormalises its row; and the instrument $m$ maps the values read to what is measured. A row with `valid` False, outside the window or with no wet tap carries no weight, so a set is padded to a fixed count and a new pass does not compile again. A problem takes one set or several, and their misfits stack.

```python
# the testing component shows "ssh", "u" and "v" of LinearShallowWater2D
track = sxe.PointObservations(
    values=ssh, std=0.03, coords=places, times=times, valid=valid, observable="ssh"
)
problem = sxe.Problem(
    model=model,
    state=state,
    window=window,
    observations=track,
    unknowns={"state": sxe.Gaussian(background, 1.0)},
)
# h on the saved window: (T, ...) in each field to (N_y,), NaN where a row has no weight
values = sxe.observation_operator(track, model, window)(sxe.simulate(problem))
```

`track_observations` builds the rows from the tracks of several satellites, each anything indexed by name, such as an open `xarray.Dataset`. It keeps the points inside the window and the box, and `block` moves each to the nearest multiple of a block, the way Le Guillou et al. group the passes:

```python
tracks = [xr.open_dataset(path) for path in paths]
observations = sxe.track_observations(
    tracks,
    value="ssh_model",
    std=0.01,
    start="2012-10-01",
    length=75 * 86400.0,
    place=lambda lon, lat: (lat_to_y(lat), lon_to_x(lon)),  # degrees to the (y, x) of the grid
    box=((0.0, Ly), (0.0, Lx)),
    block=21600.0,
)
```

Fit a large control with `Minimise(optx.OptaxMinimiser(optax.lbfgs(), rtol=1e-3, atol=1e-3), posterior=False)`: optax shortens the first step by the size of the gradient, where optimistix's own `LBFGS` tries the whole gradient, which can be long enough to blow the model up. `posterior=False` skips the dense covariance.

## A field beside the model

Not every signal is one that the model can make. A summer that warms the water lifts the sea level of a whole region by centimetres, and one-layer QG has no way to do that, so a 4D-Var puts the rise into its corrections, where QG then moves it like an eddy. `rest` adds a field to the path of the model before it is compared with the observations, $y_t \approx h(x_t(w) + \Phi_t w_\delta)$. The model never sees it.

```python
# a plane over the box, with a hat every 20 days
rise = BasisForcing(
    coeffs=jnp.zeros((K, 3)),
    spatial=SpatialBasis.from_array(jnp.stack([jnp.ones_like(x), x, y], axis=1)),
    temporal=HatInTime(knots=days * 86400.0),
    grid_shape=state.sea_level.shape,
)
problem = sxe.Problem(
    ...,
    rest={"sea_level": rise},
    unknowns={
        **priors(model),
        "rest.sea_level.coeffs": sxe.Gaussian(jnp.zeros((K, 3)), 0.1),
    },
)
result = sxe.estimate(problem, method=method)
problem.run(result.white).sea_level  # x_t, the eddies
problem.rest_path(result.white)["sea_level"]  # Φ_t w_δ, the rise
```

- Only the width of its shapes separates the rest from the eddies, so make them much broader than the corrections of the model. The knots set how long it lasts.
- A start or an edge of QG from a map holds the rest too. Take it out of them first, or it counts twice.
- `Minimise`, `LeastSquares` and an `Ensemble` with a process such as `filterax.EKI` take a rest. `VariationalMethod`, the latent filters and `twin` step the model themselves and refuse it.

## Learn a prior scale

`bilevel` learns scales $\nu$ of a problem (a prior standard deviation, an error variance) by the gradient of an outer loss $\mathcal{L}(\hat{z}(\nu))$ through the estimate $\hat{z}(\nu) = \mathrm{argmin}_z \mathcal{J}(z; \nu)$, with argminax's `hypergradient` and an optax transform for $\nu$. The gradient is implicit, one linear solve with the inner Hessian per outer step, so the window needs forward-mode products: give the problem `adjoint=diffrax.DirectAdjoint()`, or argminax raises a `ValidationError` that names the default `RecursiveCheckpointAdjoint`. A gradient through an inner solve that did not converge is refused. Here $\nu$ is the logarithm of the prior standard deviation of the state, and the outer loss is the misfit on the observations held out of the inner cost; `misfit` is the square of `diagnostix.skill.rmse` over them. With `misfit(p, w, held_out=track)` it reads observations that the problem does not have, such as the track of a satellite that was left out.

```python
import optax

# held_out: a (T, D_y) mask of the values left out of the inner cost
inner = dataclasses.replace(
    problem,
    observations=dataclasses.replace(observations, mask=~held_out),
    adjoint=dfx.DirectAdjoint(),
)
tuned = sxe.bilevel(
    inner,
    outer=lambda p, w: sxe.misfit(p, w, held_out),
    # σ_x = e^ν
    over=lambda p, nu: sxe.with_prior_std(p, "state", jnp.exp(nu[0])),
    nu0=jnp.zeros(1),
    method=sxe.Minimise(optx.BFGS(rtol=1e-10, atol=1e-10), posterior=False),
    optimiser=optax.adam(0.2),
    n_steps=20,
)
result = sxe.estimate(tuned.problem, method=sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)))
```

A `EstimateResult` holds the estimate by path, the whitened Gauss–Newton posterior covariance $P = (I + J_r^\top J_r)^{-1}$ and the degrees of freedom for signal $d_s = D_z - \operatorname{tr} P$ (both from argminax), and the cost at the start, at the end and its expectation $\frac{1}{2} N_y$.

::: sesmax_experiment.problem
