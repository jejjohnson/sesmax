# Monitors

Host-side observers of a run, called between integration chunks: non-finite states, energy growth, conservation drift, solver health, throughput, a wall-clock watchdog, a stop at the next edge after SIGTERM or SIGINT, a steady state that ends a run early as complete, and two record-only early signs of an instability: the largest local tendency of each field (`TendencyMonitor`) and the share of its variance in the highest wavenumbers (`SpectralTailMonitor`). The fit monitors (`CostMonitor`, `ExpectedCostMonitor`, `InnovationMonitor`, `HeldOutMonitor`) watch a fit that `Minimise` steps an iteration at a time.

::: sesmax_experiment.monitor
