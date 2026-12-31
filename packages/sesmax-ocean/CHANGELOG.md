# Changelog

## [0.2.0](https://github.com/jejjohnson/sesmax/compare/sesmax-ocean-v0.1.0...sesmax-ocean-v0.2.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **ocean:** SphericalSWM.viscosity is replaced by the method SphericalSWM.friction, and TimeDomain has a fourth field, nt.
* **ocean:** runs of layered QG give other numbers. keep_volume=False, or keep_volume: false in the model.params of a run spec, has ψ = 0 on the walls as before.
* **ocean:** a layered QG run that names no scheme uses WENO-Z 9, not 5. Set `scheme: wenoz5`, or `scheme: arakawa`, for the earlier behaviour.
* **ocean:** a layered QG run that names no scheme gives different numbers. Use `scheme=None`, or `scheme: arakawa` in a run spec, for the previous behaviour, also when continuing an older run.
* **ocean:** Basin no longer has Lx and Ly, which follow from its bounds, and bundles of layout 0.1.0 have to be built again.

### Features

* covariances that change by region, equatorial waves and a deep current in SeaLevelQG ([#565](https://github.com/jejjohnson/sesmax/issues/565)) ([f926758](https://github.com/jejjohnson/sesmax/commit/f92675881d9dd48aec6ee5152fbe967f06a5709f))
* error bars, parts and currents in optimal interpolation, and faster fits ([#556](https://github.com/jejjohnson/sesmax/issues/556)) ([d87b5db](https://github.com/jejjohnson/sesmax/commit/d87b5db2678dd6b2ba0b68fbd209dc6eaa61708a))
* **experiment:** map tracks by optimal interpolation, miost and nudging ([#501](https://github.com/jejjohnson/sesmax/issues/501)) ([1ab888d](https://github.com/jejjohnson/sesmax/commit/1ab888db0349b6c1e3f206de9d68ae7145969b02))
* **experiment:** store runs with coordinates, units and no ghost cells ([#530](https://github.com/jejjohnson/sesmax/issues/530)) ([f23c2fd](https://github.com/jejjohnson/sesmax/commit/f23c2fd1621118dec3b474a2869ca7b364bb4766))
* faster sea level maps, by reading grids along their axes and QG without reruns ([#576](https://github.com/jejjohnson/sesmax/issues/576)) ([22c158d](https://github.com/jejjohnson/sesmax/commit/22c158d49f823d561437077ef90364a136f2412d))
* give a run spec a discretization, apart from its scenario and model ([#482](https://github.com/jejjohnson/sesmax/issues/482)) ([cff576a](https://github.com/jejjohnson/sesmax/commit/cff576a4b959b97da82fdbeeb1b46a603e25cdf6))
* hold SeaLevelQG to maps, nudge both ways, compile an estimate once ([#554](https://github.com/jejjohnson/sesmax/issues/554)) ([7731507](https://github.com/jejjohnson/sesmax/commit/773150746497108ca0d78249f7d4d1b3acf3a631))
* **ocean:** a layered QG model in a box that wraps around, on a sheared current ([#578](https://github.com/jejjohnson/sesmax/issues/578)) ([b4245bc](https://github.com/jejjohnson/sesmax/commit/b4245bc91af518354988cb041079fe84dcd3219f)), refs [#570](https://github.com/jejjohnson/sesmax/issues/570)
* **ocean:** a seabed under the shallow-water models ([#474](https://github.com/jejjohnson/sesmax/issues/474)) ([5b8dd7e](https://github.com/jejjohnson/sesmax/commit/5b8dd7e9bef71f274c34ee955a7ca9423194110d)), refs [#465](https://github.com/jejjohnson/sesmax/issues/465)
* **ocean:** advect the PV of layered QG with a WENO scheme ([#489](https://github.com/jejjohnson/sesmax/issues/489)) ([a9766a2](https://github.com/jejjohnson/sesmax/commit/a9766a2097af38c696f2f02be8332f226236b9e1))
* **ocean:** advect the PV of layered QG with WENO by default ([#491](https://github.com/jejjohnson/sesmax/issues/491)) ([112e2f6](https://github.com/jejjohnson/sesmax/commit/112e2f6bb91265dd78399a6ba67c63ef2fa35622))
* **ocean:** fit the start of the gulf stream hindcast to the sea level before it ([#499](https://github.com/jejjohnson/sesmax/issues/499)) ([65783e2](https://github.com/jejjohnson/sesmax/commit/65783e282446f6940a067459c6b67a1ddc05c8df))
* **ocean:** friction along the coast and a sea floor in the layered QG model ([#589](https://github.com/jejjohnson/sesmax/issues/589)) ([992a9db](https://github.com/jejjohnson/sesmax/commit/992a9dbfff72cbf54cb740f597a2cefa8adf3df2))
* **ocean:** keep the basins, runs and spinups on Azure through DVC ([#488](https://github.com/jejjohnson/sesmax/issues/488)) ([720c86b](https://github.com/jejjohnson/sesmax/commit/720c86bdda5eab3c7856bc8a693e2d35a91933e5))
* **ocean:** keep the volume of each layer in layered QG ([#495](https://github.com/jejjohnson/sesmax/issues/495)) ([e91bbd0](https://github.com/jejjohnson/sesmax/commit/e91bbd0632d91792c3976dcde2a718a5e024d7ba))
* **ocean:** layered QG that gives the eddies back the energy its numerics take ([#591](https://github.com/jejjohnson/sesmax/issues/591)) ([717748f](https://github.com/jejjohnson/sesmax/commit/717748fe38192f1b0f51805205d7868cae0ac59f)), refs [#536](https://github.com/jejjohnson/sesmax/issues/536)
* **ocean:** layered qg under a mixed layer driven by a reanalysis ([#594](https://github.com/jejjohnson/sesmax/issues/594)) ([b65b814](https://github.com/jejjohnson/sesmax/commit/b65b8141f003e6eda92e59ae41d5c0a67721baba))
* **ocean:** let f and the deformation radius of SeaLevelQG vary over the box ([#592](https://github.com/jejjohnson/sesmax/issues/592)) ([4bccfe0](https://github.com/jejjohnson/sesmax/commit/4bccfe0845677299e35f4952b50548c28902770c)), refs [#512](https://github.com/jejjohnson/sesmax/issues/512)
* **ocean:** let the layered qg take maps of f and the wave speed ([#593](https://github.com/jejjohnson/sesmax/issues/593)) ([8328d5e](https://github.com/jejjohnson/sesmax/commit/8328d5e143a8e13d924ab97badbd0c0eb890e974))
* **ocean:** let the layers of the shallow-water model thin out over a shelf ([#485](https://github.com/jejjohnson/sesmax/issues/485)) ([8ad347a](https://github.com/jejjohnson/sesmax/commit/8ad347a99d873a55a4f15ff51c48db31ee06d840))
* **ocean:** let the temperature of SeaLevelQG act on the flow (thermal qg) ([#595](https://github.com/jejjohnson/sesmax/issues/595)) ([dfa1d13](https://github.com/jejjohnson/sesmax/commit/dfa1d13fe1c21b083c3da8b6f0556787feecfcea))
* **ocean:** make WENO-Z 9 the default scheme of layered QG ([#493](https://github.com/jejjohnson/sesmax/issues/493)) ([1becbb0](https://github.com/jejjohnson/sesmax/commit/1becbb0fe3cb048aa96dc480e348a4737636c672))
* **ocean:** open the edges of layered QG and hindcast the gulf stream from real sea level ([#494](https://github.com/jejjohnson/sesmax/issues/494)) ([49afd57](https://github.com/jejjohnson/sesmax/commit/49afd576696ce506c1e886ba443408c2d7dab285))
* **ocean:** run layered QG inside the real coast of the North Atlantic ([#490](https://github.com/jejjohnson/sesmax/issues/490)) ([a7c325c](https://github.com/jejjohnson/sesmax/commit/a7c325cff4d24ed72c5d343ba0328ee24eff1fdc))
* **ocean:** run layered QG on a triangle mesh of a real basin ([#492](https://github.com/jejjohnson/sesmax/issues/492)) ([371e66f](https://github.com/jejjohnson/sesmax/commit/371e66f9c13630b14e03eac4cfe340413dd88504))
* **ocean:** run one-layer QG on a triangle mesh ([#486](https://github.com/jejjohnson/sesmax/issues/486)) ([44d67d4](https://github.com/jejjohnson/sesmax/commit/44d67d48a470dc7fc1247ce82445894ec8b3dd28))
* **ocean:** run the Gulf Stream, the Mediterranean and the Southern Ocean on real data ([#533](https://github.com/jejjohnson/sesmax/issues/533)) ([a2c7648](https://github.com/jejjohnson/sesmax/commit/a2c7648cea007b2d617eff0353e836da1691cb9f))
* **ocean:** run the scenarios on real basins, from geotoolz bundles ([#472](https://github.com/jejjohnson/sesmax/issues/472)) ([1e16796](https://github.com/jejjohnson/sesmax/commit/1e16796b3ff66c8833c56390ec417130ef17a56d)), refs [#115](https://github.com/jejjohnson/sesmax/issues/115)
* **ocean:** sea-surface temperature that moves with the flow of SeaLevelQG ([#590](https://github.com/jejjohnson/sesmax/issues/590)) ([04323c5](https://github.com/jejjohnson/sesmax/commit/04323c5ca0a76300d4ceccc9d1584aefa3520316)), refs [#514](https://github.com/jejjohnson/sesmax/issues/514)
* **ocean:** step the sea level in blocks, with a flux on wave packets ([#500](https://github.com/jejjohnson/sesmax/issues/500)) ([906b6bc](https://github.com/jejjohnson/sesmax/commit/906b6bc602bc09b5fa33384b02d4a48913192821))
* **param:** close the eddies of a layered ocean with an energy budget ([#537](https://github.com/jejjohnson/sesmax/issues/537)) ([e0b4f0d](https://github.com/jejjohnson/sesmax/commit/e0b4f0df3780ddd47fcabc3042477ebbdad9a115)), refs [#445](https://github.com/jejjohnson/sesmax/issues/445) [#446](https://github.com/jejjohnson/sesmax/issues/446) [#447](https://github.com/jejjohnson/sesmax/issues/447)
* **param:** covariances of rossby waves and of internal tides ([#580](https://github.com/jejjohnson/sesmax/issues/580)) ([95aaf8b](https://github.com/jejjohnson/sesmax/commit/95aaf8bc9b88375c8a425aeef7b1fffca0f5e800))
* start a fine run from a spin-up on a coarse grid ([#487](https://github.com/jejjohnson/sesmax/issues/487)) ([4b642a6](https://github.com/jejjohnson/sesmax/commit/4b642a6f34f69423732d2ae81f5a5858e4d974b2))


### Bug Fixes

* **ocean:** continue the PV through coasts for the scheme of layered QG ([#496](https://github.com/jejjohnson/sesmax/issues/496)) ([3156519](https://github.com/jejjohnson/sesmax/commit/3156519070d90ff22b8cc56e79f6a9a52096c206))
* **ocean:** count the flow along every wall in the QG kinetic energy ([#481](https://github.com/jejjohnson/sesmax/issues/481)) ([43a1652](https://github.com/jejjohnson/sesmax/commit/43a165245d67f12e3633ca8c4176bd24a8605e69))
* **ocean:** invert the vorticity on the sphere directly, and raise when it fails ([#588](https://github.com/jejjohnson/sesmax/issues/588)) ([2721b50](https://github.com/jejjohnson/sesmax/commit/2721b501238dcacfb19807c2d317048f1f103db1))
* **ocean:** put the PV of the reparameterized QG model on the corners ([#484](https://github.com/jejjohnson/sesmax/issues/484)) ([e0ef21a](https://github.com/jejjohnson/sesmax/commit/e0ef21a42361cfa42507109046b88a9dc6cf339a)), refs [#479](https://github.com/jejjohnson/sesmax/issues/479)
* **ocean:** read coriolis and wind at the cell centres, and eight smaller numerical bugs ([#583](https://github.com/jejjohnson/sesmax/issues/583)) ([bda1d70](https://github.com/jejjohnson/sesmax/commit/bda1d70c30f9004b7140fa7a0cd868b56c025586))
* **ocean:** stop the one-layer and reparameterized qg models at the coast ([#527](https://github.com/jejjohnson/sesmax/issues/527)) ([fd015ed](https://github.com/jejjohnson/sesmax/commit/fd015ed35601ffbc181af63a9d5472699e8bc180))


### Performance Improvements

* **param:** compute the wave-packet flux of every block in one matrix product ([#518](https://github.com/jejjohnson/sesmax/issues/518)) ([3669a9b](https://github.com/jejjohnson/sesmax/commit/3669a9b9cc531169fc65104e37d84d9811341211))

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
