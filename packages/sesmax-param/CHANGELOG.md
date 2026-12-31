# Changelog

## [0.1.1](https://github.com/jejjohnson/sesmax/compare/sesmax-param-v0.1.0...sesmax-param-v0.1.1) (2026-12-31)


### Features

* covariances that change by region, equatorial waves and a deep current in SeaLevelQG ([#565](https://github.com/jejjohnson/sesmax/issues/565)) ([f926758](https://github.com/jejjohnson/sesmax/commit/f92675881d9dd48aec6ee5152fbe967f06a5709f))
* **experiment:** dymost, and packet sizes and lifetimes from maps ([#502](https://github.com/jejjohnson/sesmax/issues/502)) ([2a910c0](https://github.com/jejjohnson/sesmax/commit/2a910c0fbef76a4b70b24e99c921b7048a8fd341))
* **experiment:** map tracks by optimal interpolation, miost and nudging ([#501](https://github.com/jejjohnson/sesmax/issues/501)) ([1ab888d](https://github.com/jejjohnson/sesmax/commit/1ab888db0349b6c1e3f206de9d68ae7145969b02))
* **ocean:** layered qg under a mixed layer driven by a reanalysis ([#594](https://github.com/jejjohnson/sesmax/issues/594)) ([b65b814](https://github.com/jejjohnson/sesmax/commit/b65b8141f003e6eda92e59ae41d5c0a67721baba))
* **ocean:** let f and the deformation radius of SeaLevelQG vary over the box ([#592](https://github.com/jejjohnson/sesmax/issues/592)) ([4bccfe0](https://github.com/jejjohnson/sesmax/commit/4bccfe0845677299e35f4952b50548c28902770c)), refs [#512](https://github.com/jejjohnson/sesmax/issues/512)
* **ocean:** run one-layer QG on a triangle mesh ([#486](https://github.com/jejjohnson/sesmax/issues/486)) ([44d67d4](https://github.com/jejjohnson/sesmax/commit/44d67d48a470dc7fc1247ce82445894ec8b3dd28))
* **ocean:** step the sea level in blocks, with a flux on wave packets ([#500](https://github.com/jejjohnson/sesmax/issues/500)) ([906b6bc](https://github.com/jejjohnson/sesmax/commit/906b6bc602bc09b5fa33384b02d4a48913192821))
* **param:** add the loss of methane to OH, on systemax's shared rules ([#587](https://github.com/jejjohnson/sesmax/issues/587)) ([65215b9](https://github.com/jejjohnson/sesmax/commit/65215b9494831f94fc58c94f5d52d42c15f889da))
* **param:** close the eddies of a layered ocean with an energy budget ([#537](https://github.com/jejjohnson/sesmax/issues/537)) ([e0b4f0d](https://github.com/jejjohnson/sesmax/commit/e0b4f0df3780ddd47fcabc3042477ebbdad9a115)), refs [#445](https://github.com/jejjohnson/sesmax/issues/445) [#446](https://github.com/jejjohnson/sesmax/issues/446) [#447](https://github.com/jejjohnson/sesmax/issues/447)
* **param:** covariances of rossby waves and of internal tides ([#580](https://github.com/jejjohnson/sesmax/issues/580)) ([95aaf8b](https://github.com/jejjohnson/sesmax/commit/95aaf8bc9b88375c8a425aeef7b1fffca0f5e800))
* **param:** fit the lifetimes of a wave packet covariance by gradient ([#504](https://github.com/jejjohnson/sesmax/issues/504)) ([61f6848](https://github.com/jejjohnson/sesmax/commit/61f68484ef23791a254617de96547612fbf675cd))


### Performance Improvements

* **param:** compute the wave-packet flux of every block in one matrix product ([#518](https://github.com/jejjohnson/sesmax/issues/518)) ([3669a9b](https://github.com/jejjohnson/sesmax/commit/3669a9b9cc531169fc65104e37d84d9811341211))
* **param:** split the envelopes of a wave packet covariance with one lifetime ([#534](https://github.com/jejjohnson/sesmax/issues/534)) ([b888145](https://github.com/jejjohnson/sesmax/commit/b88814519c0a182d0fc097ed04beefbe1fe10158))

## 0.1.0 (2026-12-22)


### ⚠ BREAKING CHANGES

* **sesmax-core:** sesmax_core.positive and sesmax_core.interval are removed, with the private _inv_softplus and _IntervalTransform of sesmax_core._src.types. positive(v) -> gauss_flows_maps.reparam.Reparametrised("softplus").parameter(v) interval(v, a, b) -> gauss_flows_maps.reparam.Reparametrised("sigmoid", lower=a, upper=b).parameter(v)

### Features

* **experiment:** a control in a basis or a decoder, and LatentETKF through Ensemble ([#371](https://github.com/jejjohnson/sesmax/issues/371)) ([dc49e60](https://github.com/jejjohnson/sesmax/commit/dc49e60abbd88ca285af63a4c6dacd573b9fba98))
* **experiment:** a Gaussian unknown takes a gaussx scale operator ([#387](https://github.com/jejjohnson/sesmax/issues/387)) ([7b553c3](https://github.com/jejjohnson/sesmax/commit/7b553c3808401d4c06b0c2904506ede5250faa86))
* **experiment:** a masked Gaussian unknown that scatters its active cells onto the grid ([#353](https://github.com/jejjohnson/sesmax/issues/353)) ([f2bcbee](https://github.com/jejjohnson/sesmax/commit/f2bcbee17dcc790e9146de12410ae01fe57b0656)), refs [#324](https://github.com/jejjohnson/sesmax/issues/324)
* **experiment:** a Problem, a Result, simulate and estimate with Minimise ([#341](https://github.com/jejjohnson/sesmax/issues/341)) ([fbc3845](https://github.com/jejjohnson/sesmax/commit/fbc384522e9656c06298f4c6f0f4507391f9ad18)), refs [#270](https://github.com/jejjohnson/sesmax/issues/270)
* **param:** a basis forcing with a separable frame and a Kronecker prior on its coefficients ([#388](https://github.com/jejjohnson/sesmax/issues/388)) ([222a537](https://github.com/jejjohnson/sesmax/commit/222a537a1eab363036397c585e38c3236cca62f1))
* **param:** add ModelError and bias, and fold them into vardax's weak-constraint 4D-Var ([#384](https://github.com/jejjohnson/sesmax/issues/384)) ([86e11ce](https://github.com/jejjohnson/sesmax/commit/86e11ce64740a25e45ecdff994da2cdeb40774e8))
* **param:** add NeuralTendency, and a learnable drag whose gradient reaches a zero rate ([#378](https://github.com/jejjohnson/sesmax/issues/378)) ([e6def34](https://github.com/jejjohnson/sesmax/commit/e6def346fba670951e0547bb602a58f155721730))
* **param:** add the sesmax-param package with the bases, forcing terms and presets ([#337](https://github.com/jejjohnson/sesmax/issues/337)) ([a2a9d9a](https://github.com/jejjohnson/sesmax/commit/a2a9d9a188a0c60b8ce8a79643e09098f450904b)), refs [#261](https://github.com/jejjohnson/sesmax/issues/261)
* **param:** add the Smagorinsky and LearnedViscosity terms ([#383](https://github.com/jejjohnson/sesmax/issues/383)) ([a2f231e](https://github.com/jejjohnson/sesmax/commit/a2f231ef304d60136c4c201ce1dc4345311392ae))
* **param:** attach priors to leaves with with_prior and read them with priors ([#339](https://github.com/jejjohnson/sesmax/issues/339)) ([7c67c44](https://github.com/jejjohnson/sesmax/commit/7c67c440f0be20691a960c7669ea7305134a79ce)), refs [#263](https://github.com/jejjohnson/sesmax/issues/263) [#268](https://github.com/jejjohnson/sesmax/issues/268)
* **param:** hyperviscosity of any order as a scale-selective term ([#379](https://github.com/jejjohnson/sesmax/issues/379)) ([d5b5bb6](https://github.com/jejjohnson/sesmax/commit/d5b5bb6a10e4226faac613e03f27d9b736f859dd))
* **param:** residual, the subgrid tendency of a coarse model ([#380](https://github.com/jejjohnson/sesmax/issues/380)) ([b1fdfa7](https://github.com/jejjohnson/sesmax/commit/b1fdfa7f8d8b1aceeec7b29db880995b5d1051ca))


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#431](https://github.com/jejjohnson/sesmax/issues/431)) ([848c660](https://github.com/jejjohnson/sesmax/commit/848c6608cfc174c0ed83c9d6e7b58ee9761b4281)), refs [#412](https://github.com/jejjohnson/sesmax/issues/412)
* **deps:** declare gridax in sesmax-experiment and vardax in sesmax-param's da extra ([#432](https://github.com/jejjohnson/sesmax/issues/432)) ([d3e0920](https://github.com/jejjohnson/sesmax/commit/d3e0920d60b2a1da359005385f554ef3a3fcbc39))
* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **param:** parameterizations work on states whose fields are located ([#392](https://github.com/jejjohnson/sesmax/issues/392)) ([5f24e2e](https://github.com/jejjohnson/sesmax/commit/5f24e2e4923b46c8c3382b22bb6735cfa6cca0f2)), refs [#391](https://github.com/jejjohnson/sesmax/issues/391)


### Code Refactoring

* **sesmax-core:** positive and interval from gauss-flows-maps ([#357](https://github.com/jejjohnson/sesmax/issues/357)) ([cc6ef88](https://github.com/jejjohnson/sesmax/commit/cc6ef881764892370da235c271feb0138f9eb18f))
