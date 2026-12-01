# Monitors

Host-side observers of a run, called between integration chunks: non-finite states, energy growth, conservation drift, solver health, throughput, a wall-clock watchdog, a stop at the next edge after SIGTERM or SIGINT, and a steady state that ends a run early as complete. The fit monitors (`CostMonitor`, `ExpectedCostMonitor`, `InnovationMonitor`) watch a fit that `Minimise` steps an iteration at a time.

::: sesmax_experiment.monitor
