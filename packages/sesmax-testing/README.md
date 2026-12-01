# sesmax-testing

The toy models that sesmax's tests and tutorials run on: the Lorenz-63, Lorenz-96 and two-tier Lorenz-96 systems, the one- and two-dimensional PDE test problems of the "12 steps to Navier–Stokes", and the linear and nonlinear shallow-water toys with their geophysical test cases.

```python
from sesmax_testing import L96State, Lorenz96
```

No package imports sesmax-testing at run time; the other packages take it as a development dependency. The design is [`docs/design/sesmax_testing.md`](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_testing.md); the checks that say whether a model is right (`Case`, `Report`) come next, in sesmax#258.
