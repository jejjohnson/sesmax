# Runs in chunks

A model runs from one time of a `Timeline` to the next, as one compiled integration per chunk, and after each chunk the same stages run on the host: the monitors, a sink for the snapshots, and any [pipekit](https://github.com/jejjohnson/pipekit) operators. Nothing is written unless a stage writes it. With `members=` the state is an ensemble on a leading axis, each chunk is one compiled call mapped over the members, optionally split over the devices of a `mesh` of one automatic axis, and a member that fails is held while the others go on.

::: sesmax_experiment.run
