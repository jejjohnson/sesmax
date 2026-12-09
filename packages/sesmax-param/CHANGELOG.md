# Changelog

## 0.1.0 (2026-12-09)


### ⚠ BREAKING CHANGES

* **sesmax-core:** sesmax_core.positive and sesmax_core.interval are removed, with the private _inv_softplus and _IntervalTransform of sesmax_core._src.types. positive(v) -> gauss_flows_maps.reparam.Reparametrised("softplus").parameter(v) interval(v, a, b) -> gauss_flows_maps.reparam.Reparametrised("sigmoid", lower=a, upper=b).parameter(v)

### Features

* **experiment:** a control in a basis or a decoder, and LatentETKF through Ensemble ([#371](https://github.com/jejjohnson/sesmax/issues/371)) ([dc49e60](https://github.com/jejjohnson/sesmax/commit/dc49e60abbd88ca285af63a4c6dacd573b9fba98))
* **experiment:** a Gaussian unknown takes a gaussx scale operator ([#387](https://github.com/jejjohnson/sesmax/issues/387)) ([7b553c3](https://github.com/jejjohnson/sesmax/commit/7b553c3808401d4c06b0c2904506ede5250faa86))
* **experiment:** a masked Gaussian unknown that scatters its active cells onto the grid ([#353](https://github.com/jejjohnson/sesmax/issues/353)) ([f2bcbee](https://github.com/jejjohnson/sesmax/commit/f2bcbee17dcc790e9146de12410ae01fe57b0656)), closes [#324](https://github.com/jejjohnson/sesmax/issues/324)
* **experiment:** a Problem, a Result, simulate and estimate with Minimise ([#341](https://github.com/jejjohnson/sesmax/issues/341)) ([fbc3845](https://github.com/jejjohnson/sesmax/commit/fbc384522e9656c06298f4c6f0f4507391f9ad18)), closes [#270](https://github.com/jejjohnson/sesmax/issues/270)
* **param:** a basis forcing with a separable frame and a Kronecker prior on its coefficients ([#388](https://github.com/jejjohnson/sesmax/issues/388)) ([222a537](https://github.com/jejjohnson/sesmax/commit/222a537a1eab363036397c585e38c3236cca62f1))
* **param:** add ModelError and bias, and fold them into vardax's weak-constraint 4D-Var ([#384](https://github.com/jejjohnson/sesmax/issues/384)) ([86e11ce](https://github.com/jejjohnson/sesmax/commit/86e11ce64740a25e45ecdff994da2cdeb40774e8))
* **param:** add NeuralTendency, and a learnable drag whose gradient reaches a zero rate ([#378](https://github.com/jejjohnson/sesmax/issues/378)) ([e6def34](https://github.com/jejjohnson/sesmax/commit/e6def346fba670951e0547bb602a58f155721730))
* **param:** add the sesmax-param package with the bases, forcing terms and presets ([#337](https://github.com/jejjohnson/sesmax/issues/337)) ([a2a9d9a](https://github.com/jejjohnson/sesmax/commit/a2a9d9a188a0c60b8ce8a79643e09098f450904b)), closes [#261](https://github.com/jejjohnson/sesmax/issues/261)
* **param:** add the Smagorinsky and LearnedViscosity terms ([#383](https://github.com/jejjohnson/sesmax/issues/383)) ([a2f231e](https://github.com/jejjohnson/sesmax/commit/a2f231ef304d60136c4c201ce1dc4345311392ae))
* **param:** attach priors to leaves with with_prior and read them with priors ([#339](https://github.com/jejjohnson/sesmax/issues/339)) ([7c67c44](https://github.com/jejjohnson/sesmax/commit/7c67c440f0be20691a960c7669ea7305134a79ce)), closes [#263](https://github.com/jejjohnson/sesmax/issues/263) [#268](https://github.com/jejjohnson/sesmax/issues/268)
* **param:** hyperviscosity of any order as a scale-selective term ([#379](https://github.com/jejjohnson/sesmax/issues/379)) ([d5b5bb6](https://github.com/jejjohnson/sesmax/commit/d5b5bb6a10e4226faac613e03f27d9b736f859dd))
* **param:** residual, the subgrid tendency of a coarse model ([#380](https://github.com/jejjohnson/sesmax/issues/380)) ([b1fdfa7](https://github.com/jejjohnson/sesmax/commit/b1fdfa7f8d8b1aceeec7b29db880995b5d1051ca))


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#431](https://github.com/jejjohnson/sesmax/issues/431)) ([848c660](https://github.com/jejjohnson/sesmax/commit/848c6608cfc174c0ed83c9d6e7b58ee9761b4281)), closes [#412](https://github.com/jejjohnson/sesmax/issues/412)
* **deps:** declare gridax in sesmax-experiment and vardax in sesmax-param's da extra ([#432](https://github.com/jejjohnson/sesmax/issues/432)) ([d3e0920](https://github.com/jejjohnson/sesmax/commit/d3e0920d60b2a1da359005385f554ef3a3fcbc39))
* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **param:** parameterizations work on states whose fields are located ([#392](https://github.com/jejjohnson/sesmax/issues/392)) ([5f24e2e](https://github.com/jejjohnson/sesmax/commit/5f24e2e4923b46c8c3382b22bb6735cfa6cca0f2)), closes [#391](https://github.com/jejjohnson/sesmax/issues/391)


### Code Refactoring

* **sesmax-core:** positive and interval from gauss-flows-maps ([#357](https://github.com/jejjohnson/sesmax/issues/357)) ([cc6ef88](https://github.com/jejjohnson/sesmax/commit/cc6ef881764892370da235c271feb0138f9eb18f))
