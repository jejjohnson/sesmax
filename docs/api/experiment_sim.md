# Runs described by a spec

Needs the `[sim]` extra (`pip install sesmax-experiment[sim]`). A `RunSpec`, usually a YAML file, says which scenario and model to run and for how long. `simulate`, `spinup` and `restart` find the component that offers the model, run it in chunks and write the artifacts, and the command `sesmax-experiment` does the same from a shell. A run can write checkpoints, and one that a monitor stops resumably is continued by `restart`. The restart writes in a new directory and names the run it continues as `parent` in its `manifest.json`, beside the `options` given with the spec, and `open_run` follows those links to read the snapshots of a run of several jobs as one dataset.

::: sesmax_experiment.sim
    options:
      filters: ["!^app$", "!^main$"]
