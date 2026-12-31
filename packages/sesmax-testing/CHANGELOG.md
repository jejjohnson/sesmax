# Changelog

## [0.2.0](https://github.com/jejjohnson/sesmax/compare/sesmax-testing-v0.1.0...sesmax-testing-v0.2.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **ocean:** SphericalSWM.viscosity is replaced by the method SphericalSWM.friction, and TimeDomain has a fourth field, nt.
* **core:** a whole number given to as_parameter becomes a float, and the private names of sesmax_core._src.terms and sesmax_core._src.model are gone.

### Features

* give a run spec a discretization, apart from its scenario and model ([#482](https://github.com/jejjohnson/sesmax/issues/482)) ([cff576a](https://github.com/jejjohnson/sesmax/commit/cff576a4b959b97da82fdbeeb1b46a603e25cdf6))
* **ocean:** let f and the deformation radius of SeaLevelQG vary over the box ([#592](https://github.com/jejjohnson/sesmax/issues/592)) ([4bccfe0](https://github.com/jejjohnson/sesmax/commit/4bccfe0845677299e35f4952b50548c28902770c)), refs [#512](https://github.com/jejjohnson/sesmax/issues/512)
* **ocean:** run one-layer QG on a triangle mesh ([#486](https://github.com/jejjohnson/sesmax/issues/486)) ([44d67d4](https://github.com/jejjohnson/sesmax/commit/44d67d48a470dc7fc1247ce82445894ec8b3dd28))
* **param:** close the eddies of a layered ocean with an energy budget ([#537](https://github.com/jejjohnson/sesmax/issues/537)) ([e0b4f0d](https://github.com/jejjohnson/sesmax/commit/e0b4f0df3780ddd47fcabc3042477ebbdad9a115)), refs [#445](https://github.com/jejjohnson/sesmax/issues/445) [#446](https://github.com/jejjohnson/sesmax/issues/446) [#447](https://github.com/jejjohnson/sesmax/issues/447)


### Bug Fixes

* **core:** store states with two sizes, and step batches of lorenz-96 ([#586](https://github.com/jejjohnson/sesmax/issues/586)) ([f859117](https://github.com/jejjohnson/sesmax/commit/f8591172e1a6109591ba34b8611e003918998989))
* **ocean:** read coriolis and wind at the cell centres, and eight smaller numerical bugs ([#583](https://github.com/jejjohnson/sesmax/issues/583)) ([bda1d70](https://github.com/jejjohnson/sesmax/commit/bda1d70c30f9004b7140fa7a0cd868b56c025586))
* **testing:** carry linear convection across the periodic edge, and prove the toy models in lean ([#478](https://github.com/jejjohnson/sesmax/issues/478)) ([749197a](https://github.com/jejjohnson/sesmax/commit/749197a59f7cdae857d3f8cde70d584693a4d06e))


### Code Refactoring

* **core:** import the shared core from systemax ([#582](https://github.com/jejjohnson/sesmax/issues/582)) ([c898a5a](https://github.com/jejjohnson/sesmax/commit/c898a5aa691a067dc823d496442134d796e4c869))

## 0.1.0 (2026-12-22)


### Features

* **experiment:** end runs with pipekit's Stop, opened and run guards ([#422](https://github.com/jejjohnson/sesmax/issues/422)) ([9b0f3c9](https://github.com/jejjohnson/sesmax/commit/9b0f3c9361840a3b7df245910cc9ec9c7ad62bdb)), refs [#421](https://github.com/jejjohnson/sesmax/issues/421)
* **experiment:** observables and observations at places and times ([#346](https://github.com/jejjohnson/sesmax/issues/346)) ([2a6be2c](https://github.com/jejjohnson/sesmax/commit/2a6be2cb6d4a85e29b0286446d39e7ad699ed5a6)), refs [#271](https://github.com/jejjohnson/sesmax/issues/271)
* **models:** physical constants as differentiable leaves in the monolithic models ([#358](https://github.com/jejjohnson/sesmax/issues/358)) ([f03339e](https://github.com/jejjohnson/sesmax/commit/f03339ebf5cd1c9656833894c0a90f25d265b138)), refs [#231](https://github.com/jejjohnson/sesmax/issues/231)
* **testing:** add a chaotic two-tier Lorenz-96 case with its growth rate recorded ([#354](https://github.com/jejjohnson/sesmax/issues/354)) ([8d8e4fd](https://github.com/jejjohnson/sesmax/commit/8d8e4fd6923f61bbbc76ea065fb6f98a46127423)), refs [#260](https://github.com/jejjohnson/sesmax/issues/260)
* **testing:** add Case, Report and the checks conservation, translation, boundary, contract and reference ([#345](https://github.com/jejjohnson/sesmax/issues/345)) ([2b96f0e](https://github.com/jejjohnson/sesmax/commit/2b96f0e53016154978e162bcd318a9b4d8aff9fe)), refs [#258](https://github.com/jejjohnson/sesmax/issues/258)


### Bug Fixes

* **deps:** move gridax to 0.4.3, geophysix to 0.0.12, diagnostix to 0.0.12 and functax to 0.0.16 ([#367](https://github.com/jejjohnson/sesmax/issues/367)) ([d3310bd](https://github.com/jejjohnson/sesmax/commit/d3310bdeef36dca2c38a185043bf90e6cf702616))
* **deps:** sesmax-experiment and sesmax-testing declare what they import ([#363](https://github.com/jejjohnson/sesmax/issues/363)) ([dda38e4](https://github.com/jejjohnson/sesmax/commit/dda38e4270fb0d4de2235fe7caf5c2d8d5b22261))
* **testing:** no flow through the walls of the linear shallow-water toys ([#328](https://github.com/jejjohnson/sesmax/issues/328)) ([ed32f48](https://github.com/jejjohnson/sesmax/commit/ed32f48148db257092f1cd481ad04b921f885693)), refs [#202](https://github.com/jejjohnson/sesmax/issues/202)
* **testing:** the fast equation of the two-tier Lorenz-96 toy follows Lorenz (1996) ([#369](https://github.com/jejjohnson/sesmax/issues/369)) ([8f65e18](https://github.com/jejjohnson/sesmax/commit/8f65e180d4bf48314d0c567020d75e36ef7b89e8))
