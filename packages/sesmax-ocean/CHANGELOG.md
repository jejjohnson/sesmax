# Changelog

## 0.1.0 (2026-12-22)


### ⚠ BREAKING CHANGES

* **ocean:** descriptive names for the public physics fields ([#420](https://github.com/jejjohnson/sesmax/issues/420))
* **sesmax-core:** sesmax_core.positive and sesmax_core.interval are removed, with the private _inv_softplus and _IntervalTransform of sesmax_core._src.types. positive(v) -> gauss_flows_maps.reparam.Reparametrised("softplus").parameter(v) interval(v, a, b) -> gauss_flows_maps.reparam.Reparametrised("sigmoid", lower=a, upper=b).parameter(v)

### Features

* **experiment:** the checks of a run, and a spec's model as an operator ([#208](https://github.com/jejjohnson/sesmax/issues/208)) ([6ee6f1c](https://github.com/jejjohnson/sesmax/commit/6ee6f1c197876b5992717f05b6d4bc7434755d82))
* **models:** physical constants as differentiable leaves in the monolithic models ([#358](https://github.com/jejjohnson/sesmax/issues/358)) ([f03339e](https://github.com/jejjohnson/sesmax/commit/f03339ebf5cd1c9656833894c0a90f25d265b138)), refs [#231](https://github.com/jejjohnson/sesmax/issues/231)
* **ocean:** a layered QG spectral energy budget with a reported residual ([#361](https://github.com/jejjohnson/sesmax/issues/361)) ([e0ce5cc](https://github.com/jejjohnson/sesmax/commit/e0ce5ccf61eca19be6cea3e875730f7daa226e4d)), refs [#104](https://github.com/jejjohnson/sesmax/issues/104)
* **ocean:** a library of initial conditions and test cases for the shallow-water and QG models ([#364](https://github.com/jejjohnson/sesmax/issues/364)) ([0c704a0](https://github.com/jejjohnson/sesmax/commit/0c704a0ef4d5c3225e19650808fa1104cc35ac84)), refs [#145](https://github.com/jejjohnson/sesmax/issues/145)
* **ocean:** add a scenario of decaying two-dimensional turbulence on BarotropicQG with beta=0 ([#344](https://github.com/jejjohnson/sesmax/issues/344)) ([f04fad9](https://github.com/jejjohnson/sesmax/commit/f04fad972d2e911d07c773a977ec5798ae96f20f)), refs [#299](https://github.com/jejjohnson/sesmax/issues/299)
* **ocean:** add from_reduced_gravity(g_prime, H) on NonlinearShallowWater2D ([#342](https://github.com/jejjohnson/sesmax/issues/342)) ([27b2f9d](https://github.com/jejjohnson/sesmax/commit/27b2f9d730ee45ac74c313461e2db41242824345)), refs [#298](https://github.com/jejjohnson/sesmax/issues/298)
* **ocean:** feed a wind product, bathymetry and mask to Covariates from ForcingFields and the basin bundles ([#343](https://github.com/jejjohnson/sesmax/issues/343)) ([228eb3f](https://github.com/jejjohnson/sesmax/commit/228eb3fc52b6a283010e72111ca1b8ebb6f52099)), refs [#297](https://github.com/jejjohnson/sesmax/issues/297)
* **ocean:** record the Jacobian scheme and test its long-run statistics ([#362](https://github.com/jejjohnson/sesmax/issues/362)) ([764d911](https://github.com/jejjohnson/sesmax/commit/764d911b12f541a9e0abd3095b5543321ea62703)), refs [#109](https://github.com/jejjohnson/sesmax/issues/109)
* **ocean:** register ocean_observables, sea-surface height and surface velocity as located fields ([#360](https://github.com/jejjohnson/sesmax/issues/360)) ([c5d84ab](https://github.com/jejjohnson/sesmax/commit/c5d84abf6515f2170da4d07cacf487ddb6b9d977)), refs [#296](https://github.com/jejjohnson/sesmax/issues/296)
* **ocean:** register ocean_priors on the ocean Component ([#359](https://github.com/jejjohnson/sesmax/issues/359)) ([71ef59a](https://github.com/jejjohnson/sesmax/commit/71ef59a760e92dd7ad3745470e119620bb1ab665)), refs [#295](https://github.com/jejjohnson/sesmax/issues/295)
* **ocean:** sesmax-ocean, with the resolution checks, the metrics and the forcing presets ([#164](https://github.com/jejjohnson/sesmax/issues/164)) ([2bf6494](https://github.com/jejjohnson/sesmax/commit/2bf6494436e2daa6b23e16ee6e8f428a2bc190eb)), refs [#154](https://github.com/jejjohnson/sesmax/issues/154)
* **ocean:** the barotropic and baroclinic QG models ([#165](https://github.com/jejjohnson/sesmax/issues/165)) ([5d99797](https://github.com/jejjohnson/sesmax/commit/5d997977839b53838fc22ee4465346a3647bc00b)), refs [#155](https://github.com/jejjohnson/sesmax/issues/155)
* **ocean:** the bundles of the basins, and the commands that fetch and build them ([#211](https://github.com/jejjohnson/sesmax/issues/211)) ([3f133df](https://github.com/jejjohnson/sesmax/commit/3f133dfeb2af5b8887a2dbfa704498cb6ec80d82))
* **ocean:** the scenarios, the model registry and the configs, registered as a component ([#210](https://github.com/jejjohnson/sesmax/issues/210)) ([b44fad1](https://github.com/jejjohnson/sesmax/commit/b44fad1e4434736902ba43dc1f6d6aa3557dc9ad))
* **ocean:** the shallow-water models and reparameterized QG ([#168](https://github.com/jejjohnson/sesmax/issues/168)) ([d34edd1](https://github.com/jejjohnson/sesmax/commit/d34edd10911c208f3c03cbb85fc333890f59d139))
* **ocean:** the spherical shallow-water and QG models ([#170](https://github.com/jejjohnson/sesmax/issues/170)) ([2e5ad7f](https://github.com/jejjohnson/sesmax/commit/2e5ad7f99603aff90cca85fc6e5cf576c4362985))
* **param:** add the sesmax-param package with the bases, forcing terms and presets ([#337](https://github.com/jejjohnson/sesmax/issues/337)) ([a2a9d9a](https://github.com/jejjohnson/sesmax/commit/a2a9d9a188a0c60b8ce8a79643e09098f450904b)), refs [#261](https://github.com/jejjohnson/sesmax/issues/261)
* **testing:** add Case, Report and the checks conservation, translation, boundary, contract and reference ([#345](https://github.com/jejjohnson/sesmax/issues/345)) ([2b96f0e](https://github.com/jejjohnson/sesmax/commit/2b96f0e53016154978e162bcd318a9b4d8aff9fe)), refs [#258](https://github.com/jejjohnson/sesmax/issues/258)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#431](https://github.com/jejjohnson/sesmax/issues/431)) ([848c660](https://github.com/jejjohnson/sesmax/commit/848c6608cfc174c0ed83c9d6e7b58ee9761b4281)), refs [#412](https://github.com/jejjohnson/sesmax/issues/412)
* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **deps:** pipekit at pipekit-array-v0.3.0, gridax v0.3.4 and geophysix v0.0.10 ([#242](https://github.com/jejjohnson/sesmax/issues/242)) ([4420115](https://github.com/jejjohnson/sesmax/commit/44201150bb439442c9edc092aa6bdbdefc5c62d6))
* **deps:** pipekit-array 0.1.6, and DiffraxForwardModel from integrix ([#181](https://github.com/jejjohnson/sesmax/issues/181)) ([5c998e6](https://github.com/jejjohnson/sesmax/commit/5c998e6f8a3188875822ee95a32aa540f5411c5f))
* **deps:** pipekit-array 0.2.0 ([#204](https://github.com/jejjohnson/sesmax/issues/204)) ([1d41f4b](https://github.com/jejjohnson/sesmax/commit/1d41f4bf3aea9a60a7b954de2ac37673ecfb5110))
* **model:** the states a run returns have their boundary conditions ([#201](https://github.com/jejjohnson/sesmax/issues/201)) ([91de391](https://github.com/jejjohnson/sesmax/commit/91de391485df8a67648669134c16c9955ad1d459))
* **ocean:** free slip on walls and coasts ([#182](https://github.com/jejjohnson/sesmax/issues/182)) ([9e353cf](https://github.com/jejjohnson/sesmax/commit/9e353cfe7a5460d9163c8b2859499042d7b2b621))
* **ocean:** hold q at zero on all four walls of the quasi-geostrophic models ([#213](https://github.com/jejjohnson/sesmax/issues/213)) ([a34e46c](https://github.com/jejjohnson/sesmax/commit/a34e46cbe597164ad37109472428366483c21e70))
* **ocean:** layered pressure from the interface heights, and energies weighted by thickness ([#469](https://github.com/jejjohnson/sesmax/issues/469)) ([80131a8](https://github.com/jejjohnson/sesmax/commit/80131a890e7f98a5aeae5d849dc466562b473081)), refs [#442](https://github.com/jejjohnson/sesmax/issues/442) [#443](https://github.com/jejjohnson/sesmax/issues/443)
* **ocean:** no tendency on the walls of the shallow-water models ([#184](https://github.com/jejjohnson/sesmax/issues/184)) ([b2b3259](https://github.com/jejjohnson/sesmax/commit/b2b32599bfc66ec9389dc0ecc1b29ad92c7353c6))
* **ocean:** the Coriolis parameter of `SphericalSWM` is at T ([#176](https://github.com/jejjohnson/sesmax/issues/176)) ([a677479](https://github.com/jejjohnson/sesmax/commit/a677479ae84043c06f979a4b43d2125b8a17eaa3))
* **ocean:** the momentum tendency at a periodic edge ([#174](https://github.com/jejjohnson/sesmax/issues/174)) ([f86087d](https://github.com/jejjohnson/sesmax/commit/f86087d8dab433f2ec1e5da219a6371032aabee8))
* **ocean:** the shallow-water models conserve mass ([#171](https://github.com/jejjohnson/sesmax/issues/171)) ([3ad89ac](https://github.com/jejjohnson/sesmax/commit/3ad89ac7064c87bc6d5e3d4267072aca5e543aa6))
* **ocean:** the velocity and the fluxes of `SphericalQG` at the edges of its band ([#177](https://github.com/jejjohnson/sesmax/issues/177)) ([aefe52f](https://github.com/jejjohnson/sesmax/commit/aefe52f7bb8f3ce332680e7b8879d4d5906f19d7))
* **ocean:** the viscous term along the edge of the box ([#175](https://github.com/jejjohnson/sesmax/issues/175)) ([b7e6ecc](https://github.com/jejjohnson/sesmax/commit/b7e6ecc735ccd766598d5bec2e9064c2caff7c20))


### Code Refactoring

* **ocean:** descriptive names for the public physics fields ([#420](https://github.com/jejjohnson/sesmax/issues/420)) ([658d09a](https://github.com/jejjohnson/sesmax/commit/658d09ae6b36f4e1c50d728cf99f5ca97b9a84e6))
* **sesmax-core:** positive and interval from gauss-flows-maps ([#357](https://github.com/jejjohnson/sesmax/issues/357)) ([cc6ef88](https://github.com/jejjohnson/sesmax/commit/cc6ef881764892370da235c271feb0138f9eb18f))
