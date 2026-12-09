# Changelog

## 0.1.0 (2026-12-09)


### ⚠ BREAKING CHANGES

* **experiment:** the five old names are gone from sesmax_experiment.problem, with no deprecation.
* **experiment:** Due is removed, and | and & no longer combine schedules.
* **ocean:** descriptive names for the public physics fields ([#420](https://github.com/jejjohnson/sesmax/issues/420))
* **sesmax-core:** sesmax_core.positive and sesmax_core.interval are removed, with the private _inv_softplus and _IntervalTransform of sesmax_core._src.types. positive(v) -> gauss_flows_maps.reparam.Reparametrised("softplus").parameter(v) interval(v, a, b) -> gauss_flows_maps.reparam.Reparametrised("sigmoid", lower=a, upper=b).parameter(v)
* **experiment:** the package, with the monitors and the `Component` type ([#197](https://github.com/jejjohnson/sesmax/issues/197))

### Features

* **core:** add Accumulated, a model that carries running means, and output.means in the run ([#334](https://github.com/jejjohnson/sesmax/issues/334)) ([4d09360](https://github.com/jejjohnson/sesmax/commit/4d0936030367303118658702e3083aecc0543124)), closes [#281](https://github.com/jejjohnson/sesmax/issues/281)
* **experiment:** a control in a basis or a decoder, and LatentETKF through Ensemble ([#371](https://github.com/jejjohnson/sesmax/issues/371)) ([dc49e60](https://github.com/jejjohnson/sesmax/commit/dc49e60abbd88ca285af63a4c6dacd573b9fba98))
* **experiment:** a Gaussian unknown takes a gaussx scale operator ([#387](https://github.com/jejjohnson/sesmax/issues/387)) ([7b553c3](https://github.com/jejjohnson/sesmax/commit/7b553c3808401d4c06b0c2904506ede5250faa86))
* **experiment:** a masked Gaussian unknown that scatters its active cells onto the grid ([#353](https://github.com/jejjohnson/sesmax/issues/353)) ([f2bcbee](https://github.com/jejjohnson/sesmax/commit/f2bcbee17dcc790e9146de12410ae01fe57b0656)), closes [#324](https://github.com/jejjohnson/sesmax/issues/324)
* **experiment:** a problem with no model and a single-time window, for a retrieval ([#372](https://github.com/jejjohnson/sesmax/issues/372)) ([6624265](https://github.com/jejjohnson/sesmax/commit/6624265cb0ba88f8e0c6c49a3babecc5cef58d39))
* **experiment:** a Problem, a Result, simulate and estimate with Minimise ([#341](https://github.com/jejjohnson/sesmax/issues/341)) ([fbc3845](https://github.com/jejjohnson/sesmax/commit/fbc384522e9656c06298f4c6f0f4507391f9ad18)), closes [#270](https://github.com/jejjohnson/sesmax/issues/270)
* **experiment:** a window over given save times, apart from the solver step ([#351](https://github.com/jejjohnson/sesmax/issues/351)) ([dd02c60](https://github.com/jejjohnson/sesmax/commit/dd02c60804e5ec22f3b6ebdee9bd17912ea549ef)), closes [#322](https://github.com/jejjohnson/sesmax/issues/322)
* **experiment:** add TrackerWriter, and let a run write to any MetricWriter ([#386](https://github.com/jejjohnson/sesmax/issues/386)) ([58287d5](https://github.com/jejjohnson/sesmax/commit/58287d570790f537e27222894c8b508fcbcd1ac0))
* **experiment:** end a run early without failing it, and add SteadyStateMonitor ([#332](https://github.com/jejjohnson/sesmax/issues/332)) ([9da930e](https://github.com/jejjohnson/sesmax/commit/9da930ee2c0a2f66fbfc33d781499fb272418e8b)), closes [#279](https://github.com/jejjohnson/sesmax/issues/279)
* **experiment:** end runs with pipekit's Stop, opened and run guards ([#422](https://github.com/jejjohnson/sesmax/issues/422)) ([9b0f3c9](https://github.com/jejjohnson/sesmax/commit/9b0f3c9361840a3b7df245910cc9ec9c7ad62bdb)), closes [#421](https://github.com/jejjohnson/sesmax/issues/421)
* **experiment:** learn the scales of a problem with argminax's bilevel gradient ([#385](https://github.com/jejjohnson/sesmax/issues/385)) ([c8c8525](https://github.com/jejjohnson/sesmax/commit/c8c8525439ab2bba02bae7889e827079d007e87f))
* **experiment:** least-squares, ensemble and variational methods for a Problem ([#347](https://github.com/jejjohnson/sesmax/issues/347)) ([756ce6b](https://github.com/jejjohnson/sesmax/commit/756ce6b7f47835e2ba251419c7d22cea40312e68)), closes [#272](https://github.com/jejjohnson/sesmax/issues/272)
* **experiment:** monitors and a record for fits and analyses ([#349](https://github.com/jejjohnson/sesmax/issues/349)) ([4910a45](https://github.com/jejjohnson/sesmax/commit/4910a45a27b370dc996c1380eac101cf05913b10)), closes [#276](https://github.com/jejjohnson/sesmax/issues/276)
* **experiment:** name the solver and its controller in the run spec and the manifest ([#331](https://github.com/jejjohnson/sesmax/issues/331)) ([868f86b](https://github.com/jejjohnson/sesmax/commit/868f86b1324a4104cd13859cfe0394917b457a11)), closes [#278](https://github.com/jejjohnson/sesmax/issues/278)
* **experiment:** observables and observations at places and times ([#346](https://github.com/jejjohnson/sesmax/issues/346)) ([2a6be2c](https://github.com/jejjohnson/sesmax/commit/2a6be2cb6d4a85e29b0286446d39e7ad699ed5a6)), closes [#271](https://github.com/jejjohnson/sesmax/issues/271)
* **experiment:** raise when a monitor reads a traced state ([#319](https://github.com/jejjohnson/sesmax/issues/319)) ([bc7378c](https://github.com/jejjohnson/sesmax/commit/bc7378c5f784d259b5111f4e5955744f79a2f39b)), closes [#277](https://github.com/jejjohnson/sesmax/issues/277)
* **experiment:** record the parent run and the options in the manifest, and add open_run ([#336](https://github.com/jejjohnson/sesmax/issues/336)) ([d4dd63a](https://github.com/jejjohnson/sesmax/commit/d4dd63a21590b3b4b8c4687cbeca35ae86c3badd)), closes [#284](https://github.com/jejjohnson/sesmax/issues/284)
* **experiment:** report stability as a survival fraction over an ensemble ([#375](https://github.com/jejjohnson/sesmax/issues/375)) ([ad25a9e](https://github.com/jejjohnson/sesmax/commit/ad25a9ee510e21a7561e37d8d4132dd3fc083826))
* **experiment:** run an ensemble as one run with members= and a survival count ([#335](https://github.com/jejjohnson/sesmax/issues/335)) ([65f1b16](https://github.com/jejjohnson/sesmax/commit/65f1b161f304d25588b2f935995852c8f2a161a5)), closes [#283](https://github.com/jejjohnson/sesmax/issues/283)
* **experiment:** run specs, the component registry and a command ([#203](https://github.com/jejjohnson/sesmax/issues/203)) ([f3fd415](https://github.com/jejjohnson/sesmax/commit/f3fd415731b3bf9819803778d6e11034ef03f782))
* **experiment:** runs in chunks, a pipeline on pipekit ([#198](https://github.com/jejjohnson/sesmax/issues/198)) ([7359333](https://github.com/jejjohnson/sesmax/commit/73593337d53a3834359179401b125fb7476cffc2))
* **experiment:** stop a run at the next edge on SIGTERM with SignalMonitor ([#333](https://github.com/jejjohnson/sesmax/issues/333)) ([0917cef](https://github.com/jejjohnson/sesmax/commit/0917cef7615f760819cf1a2e4169aed5255f1ab0)), closes [#280](https://github.com/jejjohnson/sesmax/issues/280)
* **experiment:** the checks of a run, and a spec's model as an operator ([#208](https://github.com/jejjohnson/sesmax/issues/208)) ([6ee6f1c](https://github.com/jejjohnson/sesmax/commit/6ee6f1c197876b5992717f05b6d4bc7434755d82))
* **experiment:** the package, with the monitors and the `Component` type ([#197](https://github.com/jejjohnson/sesmax/issues/197)) ([2dd5b83](https://github.com/jejjohnson/sesmax/commit/2dd5b83166a37cdd24fb829d815bd9dfcffed068))
* **experiment:** twin experiments and the diagnostics of a Result ([#348](https://github.com/jejjohnson/sesmax/issues/348)) ([58f105f](https://github.com/jejjohnson/sesmax/commit/58f105fa6d99cb0d9608e0772be011a0bee17b3f)), closes [#274](https://github.com/jejjohnson/sesmax/issues/274)
* **experiment:** unknowns named by path in the observation operator and its covariates ([#352](https://github.com/jejjohnson/sesmax/issues/352)) ([4e8ea8d](https://github.com/jejjohnson/sesmax/commit/4e8ea8d1c08dc24ebde3c8d01e0ed0c0799902ef)), closes [#323](https://github.com/jejjohnson/sesmax/issues/323)
* **experiment:** versioned checkpoints, a resumable stop and a record per chunk ([#207](https://github.com/jejjohnson/sesmax/issues/207)) ([0368fc2](https://github.com/jejjohnson/sesmax/commit/0368fc2232d502ecbd516d27b236aad571544028))
* **experiment:** write named fields and observables on their own cadence ([#376](https://github.com/jejjohnson/sesmax/issues/376)) ([f37c5ba](https://github.com/jejjohnson/sesmax/commit/f37c5bab6c0e2348289160c0b6723b7cca3f8602))
* **monitor:** record the largest local tendency and the high-wavenumber tail ([#374](https://github.com/jejjohnson/sesmax/issues/374)) ([15be1d1](https://github.com/jejjohnson/sesmax/commit/15be1d180b653011d3179fd610f8777642379de2))
* **ocean:** register ocean_priors on the ocean Component ([#359](https://github.com/jejjohnson/sesmax/issues/359)) ([71ef59a](https://github.com/jejjohnson/sesmax/commit/71ef59a760e92dd7ad3745470e119620bb1ab665)), closes [#295](https://github.com/jejjohnson/sesmax/issues/295)
* **ocean:** the scenarios, the model registry and the configs, registered as a component ([#210](https://github.com/jejjohnson/sesmax/issues/210)) ([b44fad1](https://github.com/jejjohnson/sesmax/commit/b44fad1e4434736902ba43dc1f6d6aa3557dc9ad))
* **param:** a basis forcing with a separable frame and a Kronecker prior on its coefficients ([#388](https://github.com/jejjohnson/sesmax/issues/388)) ([222a537](https://github.com/jejjohnson/sesmax/commit/222a537a1eab363036397c585e38c3236cca62f1))
* **testing:** add Case, Report and the checks conservation, translation, boundary, contract and reference ([#345](https://github.com/jejjohnson/sesmax/issues/345)) ([2b96f0e](https://github.com/jejjohnson/sesmax/commit/2b96f0e53016154978e162bcd318a9b4d8aff9fe)), closes [#258](https://github.com/jejjohnson/sesmax/issues/258)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#431](https://github.com/jejjohnson/sesmax/issues/431)) ([848c660](https://github.com/jejjohnson/sesmax/commit/848c6608cfc174c0ed83c9d6e7b58ee9761b4281)), closes [#412](https://github.com/jejjohnson/sesmax/issues/412)
* **deps:** declare gridax in sesmax-experiment and vardax in sesmax-param's da extra ([#432](https://github.com/jejjohnson/sesmax/issues/432)) ([d3e0920](https://github.com/jejjohnson/sesmax/commit/d3e0920d60b2a1da359005385f554ef3a3fcbc39))
* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **deps:** pipekit at pipekit-array-v0.3.0, gridax v0.3.4 and geophysix v0.0.10 ([#242](https://github.com/jejjohnson/sesmax/issues/242)) ([4420115](https://github.com/jejjohnson/sesmax/commit/44201150bb439442c9edc092aa6bdbdefc5c62d6))
* **deps:** pipekit-array 0.2.0 ([#204](https://github.com/jejjohnson/sesmax/issues/204)) ([1d41f4b](https://github.com/jejjohnson/sesmax/commit/1d41f4bf3aea9a60a7b954de2ac37673ecfb5110))
* **deps:** sesmax-experiment and sesmax-testing declare what they import ([#363](https://github.com/jejjohnson/sesmax/issues/363)) ([dda38e4](https://github.com/jejjohnson/sesmax/commit/dda38e4270fb0d4de2235fe7caf5c2d8d5b22261))
* **experiment:** held ensemble members no longer inflate a run's solver statistics ([#393](https://github.com/jejjohnson/sesmax/issues/393)) ([05c652d](https://github.com/jejjohnson/sesmax/commit/05c652dfba6c1318ae4e1386fb5c215e550039a1)), closes [#390](https://github.com/jejjohnson/sesmax/issues/390)


### Code Refactoring

* **experiment:** rename five sesmax_experiment.problem names that clash with other libraries ([#436](https://github.com/jejjohnson/sesmax/issues/436)) ([29b4322](https://github.com/jejjohnson/sesmax/commit/29b43226ca47f2dab4a33e123440e42571175494)), closes [#435](https://github.com/jejjohnson/sesmax/issues/435)
* **experiment:** schedules are pipekit operators, in place of Due ([#430](https://github.com/jejjohnson/sesmax/issues/430)) ([2d50cdc](https://github.com/jejjohnson/sesmax/commit/2d50cdcd03c7f00b663419697aa635eeb25cb700)), closes [#426](https://github.com/jejjohnson/sesmax/issues/426)
* **ocean:** descriptive names for the public physics fields ([#420](https://github.com/jejjohnson/sesmax/issues/420)) ([658d09a](https://github.com/jejjohnson/sesmax/commit/658d09ae6b36f4e1c50d728cf99f5ca97b9a84e6))
* **sesmax-core:** positive and interval from gauss-flows-maps ([#357](https://github.com/jejjohnson/sesmax/issues/357)) ([cc6ef88](https://github.com/jejjohnson/sesmax/commit/cc6ef881764892370da235c271feb0138f9eb18f))
