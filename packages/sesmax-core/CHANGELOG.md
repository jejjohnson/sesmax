# Changelog

## [0.5.0](https://github.com/jejjohnson/sesmax/compare/sesmax-core-v0.4.0...sesmax-core-v0.5.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **ocean:** SphericalSWM.viscosity is replaced by the method SphericalSWM.friction, and TimeDomain has a fourth field, nt.
* **core:** a whole number given to as_parameter becomes a float, and the private names of sesmax_core._src.terms and sesmax_core._src.model are gone.

### Features

* **experiment:** store runs with coordinates, units and no ghost cells ([#530](https://github.com/jejjohnson/sesmax/issues/530)) ([f23c2fd](https://github.com/jejjohnson/sesmax/commit/f23c2fd1621118dec3b474a2869ca7b364bb4766))
* give a run spec a discretization, apart from its scenario and model ([#482](https://github.com/jejjohnson/sesmax/issues/482)) ([cff576a](https://github.com/jejjohnson/sesmax/commit/cff576a4b959b97da82fdbeeb1b46a603e25cdf6))
* **ocean:** let f and the deformation radius of SeaLevelQG vary over the box ([#592](https://github.com/jejjohnson/sesmax/issues/592)) ([4bccfe0](https://github.com/jejjohnson/sesmax/commit/4bccfe0845677299e35f4952b50548c28902770c)), refs [#512](https://github.com/jejjohnson/sesmax/issues/512)
* **ocean:** run one-layer QG on a triangle mesh ([#486](https://github.com/jejjohnson/sesmax/issues/486)) ([44d67d4](https://github.com/jejjohnson/sesmax/commit/44d67d48a470dc7fc1247ce82445894ec8b3dd28))
* **ocean:** step the sea level in blocks, with a flux on wave packets ([#500](https://github.com/jejjohnson/sesmax/issues/500)) ([906b6bc](https://github.com/jejjohnson/sesmax/commit/906b6bc602bc09b5fa33384b02d4a48913192821))
* **param:** add the loss of methane to OH, on systemax's shared rules ([#587](https://github.com/jejjohnson/sesmax/issues/587)) ([65215b9](https://github.com/jejjohnson/sesmax/commit/65215b9494831f94fc58c94f5d52d42c15f889da))
* **param:** close the eddies of a layered ocean with an energy budget ([#537](https://github.com/jejjohnson/sesmax/issues/537)) ([e0b4f0d](https://github.com/jejjohnson/sesmax/commit/e0b4f0df3780ddd47fcabc3042477ebbdad9a115)), refs [#445](https://github.com/jejjohnson/sesmax/issues/445) [#446](https://github.com/jejjohnson/sesmax/issues/446) [#447](https://github.com/jejjohnson/sesmax/issues/447)
* **param:** covariances of rossby waves and of internal tides ([#580](https://github.com/jejjohnson/sesmax/issues/580)) ([95aaf8b](https://github.com/jejjohnson/sesmax/commit/95aaf8bc9b88375c8a425aeef7b1fffca0f5e800))
* start a fine run from a spin-up on a coarse grid ([#487](https://github.com/jejjohnson/sesmax/issues/487)) ([4b642a6](https://github.com/jejjohnson/sesmax/commit/4b642a6f34f69423732d2ae81f5a5858e4d974b2))


### Bug Fixes

* **core:** store states with two sizes, and step batches of lorenz-96 ([#586](https://github.com/jejjohnson/sesmax/issues/586)) ([f859117](https://github.com/jejjohnson/sesmax/commit/f8591172e1a6109591ba34b8611e003918998989))
* **ocean:** read coriolis and wind at the cell centres, and eight smaller numerical bugs ([#583](https://github.com/jejjohnson/sesmax/issues/583)) ([bda1d70](https://github.com/jejjohnson/sesmax/commit/bda1d70c30f9004b7140fa7a0cd868b56c025586))


### Code Refactoring

* **core:** import the shared core from systemax ([#582](https://github.com/jejjohnson/sesmax/issues/582)) ([c898a5a](https://github.com/jejjohnson/sesmax/commit/c898a5aa691a067dc823d496442134d796e4c869))

## [0.4.0](https://github.com/jejjohnson/sesmax/compare/sesmax-core-v0.3.1...sesmax-core-v0.4.0) (2026-12-22)


### ⚠ BREAKING CHANGES

* **sesmax-core:** sesmax_core.positive and sesmax_core.interval are removed, with the private _inv_softplus and _IntervalTransform of sesmax_core._src.types. positive(v) -> gauss_flows_maps.reparam.Reparametrised("softplus").parameter(v) interval(v, a, b) -> gauss_flows_maps.reparam.Reparametrised("sigmoid", lower=a, upper=b).parameter(v)
* **experiment:** the package, with the monitors and the `Component` type ([#197](https://github.com/jejjohnson/sesmax/issues/197))

### Features

* **core:** add Accumulated, a model that carries running means, and output.means in the run ([#334](https://github.com/jejjohnson/sesmax/issues/334)) ([4d09360](https://github.com/jejjohnson/sesmax/commit/4d0936030367303118658702e3083aecc0543124)), refs [#281](https://github.com/jejjohnson/sesmax/issues/281)
* **core:** add Covariates, the known fields from outside a model, by name and in time ([#318](https://github.com/jejjohnson/sesmax/issues/318)) ([67d098e](https://github.com/jejjohnson/sesmax/commit/67d098e070d7b258f66d9c03a83c910150402a72)), refs [#238](https://github.com/jejjohnson/sesmax/issues/238)
* **core:** add TransformedModel, a model seen through an encode and decode pair ([#370](https://github.com/jejjohnson/sesmax/issues/370)) ([3d1a6ec](https://github.com/jejjohnson/sesmax/commit/3d1a6ec315c312c497a4c57a314690360ac86084))
* **core:** public validators, Burger-number helpers and located-field helpers ([#163](https://github.com/jejjohnson/sesmax/issues/163)) ([9825cea](https://github.com/jejjohnson/sesmax/commit/9825ceae887c7cf1f50b763f290fc854ee253941)), refs [#153](https://github.com/jejjohnson/sesmax/issues/153)
* **core:** rollout and rollout_loss take an integrix adjoint ([#317](https://github.com/jejjohnson/sesmax/issues/317)) ([451986f](https://github.com/jejjohnson/sesmax/commit/451986f9b184e08d1b53b0e3e86d95c77435a252)), refs [#269](https://github.com/jejjohnson/sesmax/issues/269)
* **experiment:** a Problem, a Result, simulate and estimate with Minimise ([#341](https://github.com/jejjohnson/sesmax/issues/341)) ([fbc3845](https://github.com/jejjohnson/sesmax/commit/fbc384522e9656c06298f4c6f0f4507391f9ad18)), refs [#270](https://github.com/jejjohnson/sesmax/issues/270)
* **experiment:** end runs with pipekit's Stop, opened and run guards ([#422](https://github.com/jejjohnson/sesmax/issues/422)) ([9b0f3c9](https://github.com/jejjohnson/sesmax/commit/9b0f3c9361840a3b7df245910cc9ec9c7ad62bdb)), refs [#421](https://github.com/jejjohnson/sesmax/issues/421)
* **experiment:** observables and observations at places and times ([#346](https://github.com/jejjohnson/sesmax/issues/346)) ([2a6be2c](https://github.com/jejjohnson/sesmax/commit/2a6be2cb6d4a85e29b0286446d39e7ad699ed5a6)), refs [#271](https://github.com/jejjohnson/sesmax/issues/271)
* **experiment:** run specs, the component registry and a command ([#203](https://github.com/jejjohnson/sesmax/issues/203)) ([f3fd415](https://github.com/jejjohnson/sesmax/commit/f3fd415731b3bf9819803778d6e11034ef03f782))
* **experiment:** the checks of a run, and a spec's model as an operator ([#208](https://github.com/jejjohnson/sesmax/issues/208)) ([6ee6f1c](https://github.com/jejjohnson/sesmax/commit/6ee6f1c197876b5992717f05b6d4bc7434755d82))
* **experiment:** the package, with the monitors and the `Component` type ([#197](https://github.com/jejjohnson/sesmax/issues/197)) ([2dd5b83](https://github.com/jejjohnson/sesmax/commit/2dd5b83166a37cdd24fb829d815bd9dfcffed068))
* **experiment:** unknowns named by path in the observation operator and its covariates ([#352](https://github.com/jejjohnson/sesmax/issues/352)) ([4e8ea8d](https://github.com/jejjohnson/sesmax/commit/4e8ea8d1c08dc24ebde3c8d01e0ed0c0799902ef)), refs [#323](https://github.com/jejjohnson/sesmax/issues/323)
* **models:** physical constants as differentiable leaves in the monolithic models ([#358](https://github.com/jejjohnson/sesmax/issues/358)) ([f03339e](https://github.com/jejjohnson/sesmax/commit/f03339ebf5cd1c9656833894c0a90f25d265b138)), refs [#231](https://github.com/jejjohnson/sesmax/issues/231)
* **ocean:** sesmax-ocean, with the resolution checks, the metrics and the forcing presets ([#164](https://github.com/jejjohnson/sesmax/issues/164)) ([2bf6494](https://github.com/jejjohnson/sesmax/commit/2bf6494436e2daa6b23e16ee6e8f428a2bc190eb)), refs [#154](https://github.com/jejjohnson/sesmax/issues/154)
* **ocean:** the scenarios, the model registry and the configs, registered as a component ([#210](https://github.com/jejjohnson/sesmax/issues/210)) ([b44fad1](https://github.com/jejjohnson/sesmax/commit/b44fad1e4434736902ba43dc1f6d6aa3557dc9ad))
* **param:** add the sesmax-param package with the bases, forcing terms and presets ([#337](https://github.com/jejjohnson/sesmax/issues/337)) ([a2a9d9a](https://github.com/jejjohnson/sesmax/commit/a2a9d9a188a0c60b8ce8a79643e09098f450904b)), refs [#261](https://github.com/jejjohnson/sesmax/issues/261)
* **testing:** add Case, Report and the checks conservation, translation, boundary, contract and reference ([#345](https://github.com/jejjohnson/sesmax/issues/345)) ([2b96f0e](https://github.com/jejjohnson/sesmax/commit/2b96f0e53016154978e162bcd318a9b4d8aff9fe)), refs [#258](https://github.com/jejjohnson/sesmax/issues/258)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#431](https://github.com/jejjohnson/sesmax/issues/431)) ([848c660](https://github.com/jejjohnson/sesmax/commit/848c6608cfc174c0ed83c9d6e7b58ee9761b4281)), refs [#412](https://github.com/jejjohnson/sesmax/issues/412)
* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **deps:** pipekit at pipekit-array-v0.3.0, gridax v0.3.4 and geophysix v0.0.10 ([#242](https://github.com/jejjohnson/sesmax/issues/242)) ([4420115](https://github.com/jejjohnson/sesmax/commit/44201150bb439442c9edc092aa6bdbdefc5c62d6))
* **deps:** pipekit-array 0.1.6, and DiffraxForwardModel from integrix ([#181](https://github.com/jejjohnson/sesmax/issues/181)) ([5c998e6](https://github.com/jejjohnson/sesmax/commit/5c998e6f8a3188875822ee95a32aa540f5411c5f))
* **deps:** pipekit-array 0.2.0 ([#204](https://github.com/jejjohnson/sesmax/issues/204)) ([1d41f4b](https://github.com/jejjohnson/sesmax/commit/1d41f4bf3aea9a60a7b954de2ac37673ecfb5110))
* **model:** compile `Model.integrate` once across calls ([#196](https://github.com/jejjohnson/sesmax/issues/196)) ([dfbda8a](https://github.com/jejjohnson/sesmax/commit/dfbda8a82624fc1013ef3d68439d801b753dc4dc))
* **model:** the states a run returns have their boundary conditions ([#201](https://github.com/jejjohnson/sesmax/issues/201)) ([91de391](https://github.com/jejjohnson/sesmax/commit/91de391485df8a67648669134c16c9955ad1d459))
* **param:** parameterizations work on states whose fields are located ([#392](https://github.com/jejjohnson/sesmax/issues/392)) ([5f24e2e](https://github.com/jejjohnson/sesmax/commit/5f24e2e4923b46c8c3382b22bb6735cfa6cca0f2)), refs [#391](https://github.com/jejjohnson/sesmax/issues/391)


### Code Refactoring

* **sesmax-core:** positive and interval from gauss-flows-maps ([#357](https://github.com/jejjohnson/sesmax/issues/357)) ([cc6ef88](https://github.com/jejjohnson/sesmax/commit/cc6ef881764892370da235c271feb0138f9eb18f))

## [0.3.1](https://github.com/jejjohnson/sesmax/compare/sesmax-core-v0.3.0...sesmax-core-v0.3.1) (2026-11-25)


### Bug Fixes

* **deps:** declare gaussx, which the elliptic inversions import ([#150](https://github.com/jejjohnson/sesmax/issues/150)) ([566b3c7](https://github.com/jejjohnson/sesmax/commit/566b3c760086b00cdd6aca65ce1c98063b98563e))

## [0.3.0](https://github.com/jejjohnson/sesmax/compare/sesmax-core-v0.2.0...sesmax-core-v0.3.0) (2026-11-24)


### ⚠ BREAKING CHANGES

* **deps:** move to gridax 42fe52d, GridOps and the functions in place of the operator classes ([#146](https://github.com/jejjohnson/sesmax/issues/146))

### Miscellaneous

* **deps:** move to gridax 42fe52d, GridOps and the functions in place of the operator classes ([#146](https://github.com/jejjohnson/sesmax/issues/146)) ([629103f](https://github.com/jejjohnson/sesmax/commit/629103f373d41f413d67705737c0ba8d92bc754e))

## [0.2.0](https://github.com/jejjohnson/sesmax/compare/sesmax-core-v0.1.0...sesmax-core-v0.2.0) (2026-11-23)


### ⚠ BREAKING CHANGES

* **core:** states of located fields, on gridax's canonical functions ([#138](https://github.com/jejjohnson/sesmax/issues/138))
* **deps:** sesmax-core moves to gridax with the jax and pipekit extras, at 5de277f ([#135](https://github.com/jejjohnson/sesmax/issues/135))

### Features

* **core:** forcing, vertical modes, relaxation and the barotropic filter, moved from gridax-jax ([#122](https://github.com/jejjohnson/sesmax/issues/122)) ([e40d702](https://github.com/jejjohnson/sesmax/commit/e40d702f8758b3a69f28008cc5503ec695cb6560))
* **core:** sampled forcing takes any functax 1-D scheme, and reports its step times ([#141](https://github.com/jejjohnson/sesmax/issues/141)) ([3c64811](https://github.com/jejjohnson/sesmax/commit/3c64811ed8d7bdb4d4300f3101de9eecd48fd608)), closes [#130](https://github.com/jejjohnson/sesmax/issues/130)
* **core:** solve_pde integrates a right-hand-side function with state and tendency corrections at every stage ([#128](https://github.com/jejjohnson/sesmax/issues/128)) ([a13567e](https://github.com/jejjohnson/sesmax/commit/a13567ecf46248e2dd0b8ba98b9d23af8f20e2e1)), closes [#127](https://github.com/jejjohnson/sesmax/issues/127)
* **core:** states of located fields, on gridax's canonical functions ([#138](https://github.com/jejjohnson/sesmax/issues/138)) ([65fda09](https://github.com/jejjohnson/sesmax/commit/65fda09f998003f87023f27ee9cd52660789da9f))
* **core:** the streamfunction, pressure and QG PV inversions move to sesmax_core.gfd, with their tests and notebooks ([#129](https://github.com/jejjohnson/sesmax/issues/129)) ([995adc8](https://github.com/jejjohnson/sesmax/commit/995adc8c92fb85f479ae8d68cfefdf79676d7328))


### Miscellaneous

* **deps:** sesmax-core moves to gridax with the jax and pipekit extras, at 5de277f ([#135](https://github.com/jejjohnson/sesmax/issues/135)) ([071d73a](https://github.com/jejjohnson/sesmax/commit/071d73a530027975b6a36370949bc798c53f2248))

## 0.1.0 (2026-11-10)


### Features

* **core:** domains, the IMEX solver helpers, scales, ScaledModel and StateAffine ([#40](https://github.com/jejjohnson/sesmax/issues/40)) ([ec68a5c](https://github.com/jejjohnson/sesmax/commit/ec68a5cbe5b560290fc46dab14f64bab25b131e0))
* **core:** forcing, spatial and temporal bases, and the generic forcing bank ([#43](https://github.com/jejjohnson/sesmax/issues/43)) ([a2258ea](https://github.com/jejjohnson/sesmax/commit/a2258ea8f5d2b21b1c022cf7fbe0970518662198))
* **core:** monitors, training rollouts and the ModelOp bridge ([#44](https://github.com/jejjohnson/sesmax/issues/44)) ([1543818](https://github.com/jejjohnson/sesmax/commit/15438185981176c89eab9d997df39f98824c5ef5))
* **core:** state and parameter types, the model base classes, guards and validators ([#37](https://github.com/jejjohnson/sesmax/issues/37)) ([102179b](https://github.com/jejjohnson/sesmax/commit/102179bcb08a1227042394fcf4c246c8b967e08b))
* **core:** the DA adapters behind [da] and the flowjax bridge behind [flows] ([#47](https://github.com/jejjohnson/sesmax/issues/47)) ([e17fb65](https://github.com/jejjohnson/sesmax/commit/e17fb653c357c2dc6974abe2e283ae768bde9651))
* **core:** the gfd module — stratification, modal transform, Helmholtz caches, Burger helpers ([#42](https://github.com/jejjohnson/sesmax/issues/42)) ([0b68f39](https://github.com/jejjohnson/sesmax/commit/0b68f3958c8ae86bd296d58756a32affde8051e9))
* **core:** the term algebra and OperatorTerm ([#39](https://github.com/jejjohnson/sesmax/issues/39)) ([d7810cb](https://github.com/jejjohnson/sesmax/commit/d7810cb93a6186a09102558cea64c0744d5f25ce))
* **core:** xarray I/O behind [xarray] and the checkpointer behind [checkpoint] ([#48](https://github.com/jejjohnson/sesmax/issues/48)) ([81d638b](https://github.com/jejjohnson/sesmax/commit/81d638bc5d3d441168a47c1c9b219a2c66203797))
* **da:** add WindowOperator, a control through a whole model run to the observations ([#97](https://github.com/jejjohnson/sesmax/issues/97)) ([314de57](https://github.com/jejjohnson/sesmax/commit/314de57f1acb1ecbbcf8989ef2c0f8ba9ac26ce7))
* **da:** let VardaxForwardModel forward an adjoint to the model ([#80](https://github.com/jejjohnson/sesmax/issues/80)) ([1859370](https://github.com/jejjohnson/sesmax/commit/185937010a091de52b67b4de2534e5ebcd4deb5c))
* **forcing:** add HatInTime, a piecewise-linear temporal basis ([#96](https://github.com/jejjohnson/sesmax/issues/96)) ([9f704e5](https://github.com/jejjohnson/sesmax/commit/9f704e5f8f2b05ff6f3ffd68285b9f921e6d330f))
* **model:** add Model.as_forward_model ([#94](https://github.com/jejjohnson/sesmax/issues/94)) ([dc0c54d](https://github.com/jejjohnson/sesmax/commit/dc0c54dbc6de899c769d6c97586744bd672cf36d))
* **solvers:** add stable_step, the summed advective and diffusive bound ([#93](https://github.com/jejjohnson/sesmax/issues/93)) ([518876b](https://github.com/jejjohnson/sesmax/commit/518876b9b114923732418995b49f9848973ab0b7))
* **testing:** periodic box and re-entrant channel for IncompressibleNS2D ([#63](https://github.com/jejjohnson/sesmax/issues/63)) ([128cbb2](https://github.com/jejjohnson/sesmax/commit/128cbb26db1bd7c89b3fa88026ab814a5ed90636))
* **testing:** the 1D PDE test problems ([#49](https://github.com/jejjohnson/sesmax/issues/49)) ([718f9f5](https://github.com/jejjohnson/sesmax/commit/718f9f552524e2ad64f3ac5c14a06e618bb7b90b))
* **testing:** the 1D shallow-water and 2D linear shallow-water models ([#51](https://github.com/jejjohnson/sesmax/issues/51)) ([b30c6a8](https://github.com/jejjohnson/sesmax/commit/b30c6a88c54dbde0eb46918ce6177dbb6a75b66e))
* **testing:** the 2D PDE test problems, the Burgers terms and Burgers2DOp ([#50](https://github.com/jejjohnson/sesmax/issues/50)) ([9c68871](https://github.com/jejjohnson/sesmax/commit/9c68871d948600e3ee521f5a0523f610abf2f1a3))
* **testing:** the Lorenz systems in sesmax_core.testing ([#46](https://github.com/jejjohnson/sesmax/issues/46)) ([9ede05c](https://github.com/jejjohnson/sesmax/commit/9ede05c01b72618cdd590eb41b4a483e9bbe6208))


### Bug Fixes

* **testing:** correct the nonlinear models' rate and their periodic edges ([#75](https://github.com/jejjohnson/sesmax/issues/75)) ([307bf9e](https://github.com/jejjohnson/sesmax/commit/307bf9e8e9597396493638b1192e939e66fb07fe))
* **testing:** put the cavity's wall vorticity on the wall nodes ([#58](https://github.com/jejjohnson/sesmax/issues/58)) ([7b9277d](https://github.com/jejjohnson/sesmax/commit/7b9277d7bb03110a8c53c8a1176e51c01a55ca87))

## Changelog
