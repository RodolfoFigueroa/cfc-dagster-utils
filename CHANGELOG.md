# Changelog

<!-- version list -->

## v2.0.0 (2026-12-31)

### Features

- Redesign storage API
  ([`200fe9d`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/200fe9dce2ca24e9c70e87471c472ca9befc316d))


## v1.8.0 (2026-12-17)

### Features

- Simplify Azure Blob component
  ([`313eb8a`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/313eb8a4e246c4f51c016e8a99dfe3701579d93f))


## v1.7.0 (2026-12-16)

### Features

- Add Postgres table streaming
  ([`77141ed`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/77141ed81113291e0d428efe4d2aedb8498403a1))


## v1.6.0 (2026-12-14)

### Features

- Add Azure blob storage component
  ([`2e95f1d`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/2e95f1d8af3d90262c50bf78e25c4425dd6e5cac))


## v1.5.5 (2026-12-11)

### Performance Improvements

- Improve performance for Arrow-backed numeric types
  ([`e9b4cf8`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/e9b4cf8d87a4369698f25be2bae20a79ce36eded))


## v1.5.4 (2026-12-11)

### Performance Improvements

- Improve database writing
  ([`4fdbd1a`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/4fdbd1a65b9a90248d5f96055e494812cadbe346))


## v1.5.3 (2026-11-27)

### Bug Fixes

- Improve automatic date parsing
  ([`6e13ef1`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/6e13ef11524bc3a047ceacf3ae0e3910394ebfea))


## v1.5.2 (2026-10-27)

### Bug Fixes

- Fix race condition in schema creation
  ([`c658708`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/c658708deeaf50e6f007986b930cb351e7871d1b))

### Chores

- Remove tests that ran against a live database
  ([`6c2338e`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/6c2338ed5caccb7c6d08b9df38a132f5a704633d))

- Simplify README
  ([`b2c6ad3`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/b2c6ad30f4d65ab4ab6272083fef0bf4bc8f9b85))


## v1.5.1 (2026-10-19)

### Bug Fixes

- Narrow type inference
  ([`621b052`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/621b05272e9c1827da1a30906ead605f9946193b))


## v1.5.0 (2026-10-19)

### Features

- Improve database writing
  ([`1601573`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/16015734b2a0edb3c51f7940e308d1bfcff120f2))


## v1.4.3 (2026-10-13)

### Bug Fixes

- Make DVC component validate file extension
  ([`03639d2`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/03639d2d6a99f6061b53e3f5a465d4dc22c12a9f))


## v1.4.2 (2026-10-07)

### Bug Fixes

- Change default integer cast type
  ([`2c8c612`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/2c8c612f6f84cad194aea3d260a5c4c306a4dc31))


## v1.4.1 (2026-10-07)

### Bug Fixes

- Improve numerical column casting
  ([`ba1c608`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/ba1c608f2a596a381d5368a04d8cb06cb67169ae))


## v1.4.0 (2026-09-07)

### Features

- Simplify Postgres API
  ([`e3006bf`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/e3006bf2ec8d8e74eca509503a2afa25e57b6ca7))


## v1.3.5 (2026-08-20)

### Bug Fixes

- Fix null whole check
  ([`debe1f2`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/debe1f2637d515d38e6e3f04931ad806146b267d))


## v1.3.4 (2026-08-20)

### Bug Fixes

- Allow nullable int cols
  ([`c42a9c3`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/c42a9c3ac99d0a7f9eef786584b8e3e4bce62da2))


## v1.3.3 (2026-08-20)

### Bug Fixes

- Fix missing cast check
  ([`7f0ec61`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/7f0ec615506b66ca9d2d8041b76dc667a727e466))


## v1.3.2 (2026-08-20)

### Bug Fixes

- Add args for choosing dtypes
  ([`30ff96d`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/30ff96d88db0832a054e62fafa4cfa1f2a543e6b))

- Fix args
  ([`c4614b9`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/c4614b96594e3b880f48938fdfd2dccdee53624b))

### Chores

- Update pre-commit config
  ([`99dc936`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/99dc936065c92e02959d072ce60c29ba69c89b99))


## v1.3.1 (2026-08-14)

### Bug Fixes

- Remove hardcoded group name
  ([`2ad8128`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/2ad81284dec8affebb115ff833656ce2e3775a19))


## v1.3.0 (2026-08-11)

### Features

- Use Dagster's preview Postgres component
  ([`b645709`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/b645709efcfc7f4d6b179ea34facd4e02599b447))


## v1.2.2 (2026-08-11)

### Bug Fixes

- Make spatial indices implicit
  ([`65f0191`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/65f019123838c58c6cf1f2633a62004ad1cd8749))


## v1.2.1 (2026-08-10)

### Bug Fixes

- Fix wrong typing in util func.
  ([`aa5471c`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/aa5471c8b64b3f6dbda51dee777562849e7a2fce))


## v1.2.0 (2026-08-10)

### Features

- Refactor Postgres/PostGIS functionality
  ([`5a039d9`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/5a039d96cb6f999c9021b5b45fbe7e1d0cf1c03f))


## v1.1.1 (2026-08-06)

### Bug Fixes

- Fix file read with custom engine
  ([`26e3025`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/26e3025c6577788ff5a3ba8d242e504f8fba5be9))


## v1.1.0 (2026-08-06)

### Features

- Add raw path return functionality
  ([`d8c1dd5`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/d8c1dd5767594ad6487c27151f14b3a47425a16b))


## v1.0.2 (2026-08-06)

### Bug Fixes

- Fix unsupported dagster type
  ([`8bcd3cc`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/8bcd3ccc91b34654fa2730ae1aa657e099d2817a))


## v1.0.1 (2026-08-06)

### Bug Fixes

- Add custom engine to DataFrame writer
  ([`7ad0c20`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/7ad0c202a3ccb993a98c8fb1282f219604927604))

- Fix stale lockfile
  ([`a7059a8`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/a7059a87b2eaede13d33ca577c1fdcab9bd6c98f))


## v1.0.0 (2026-08-06)

### Chores

- Setup Semantic Release
  ([`bb7c2cd`](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/bb7c2cd913f586413d8ffd46b499247749c565f9))


## [0.4.2](https://github.com/RodolfoFigueroa/cfc-dagster-utils/compare/v0.4.1...v0.4.2) (2026-08-06)


### Bug Fixes

* Add GeoJSON format to gdf writer ([63191ee](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/63191ee8fcc23be87ced1531dddf43ef833bf182))

## [0.4.1](https://github.com/RodolfoFigueroa/cfc-dagster-utils/compare/v0.4.0...v0.4.1) (2026-07-27)


### Bug Fixes

* Fix stale import in tests ([6f49a28](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/6f49a280ad7313032901f550b607c7c6038c8b74))
* Move component path ([7ed4231](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/7ed42316422ea4aeb00ddab8062c6cd52ca8b089))

## [0.4.0](https://github.com/RodolfoFigueroa/cfc-dagster-utils/compare/v0.3.0...v0.4.0) (2026-07-27)


### Features

* Add DVC asset ([988d0c8](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/988d0c86f873006280f03c4161c4f6ab867dadbb))

## [0.3.0](https://github.com/RodolfoFigueroa/cfc-dagster-utils/compare/v0.2.1...v0.3.0) (2026-07-11)


### Features

* Add optional dep testing ([ce5ecb3](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/ce5ecb3a9c21ac9de0823405cfed5b724a8d7043))

## [0.2.1](https://github.com/RodolfoFigueroa/cfc-dagster-utils/compare/v0.2.0...v0.2.1) (2026-07-10)


### Bug Fixes

* Improve transaction handling ([acdabfb](https://github.com/RodolfoFigueroa/cfc-dagster-utils/commit/acdabfb0bba60a470e27294673ea67a13bce10c8))

## [0.2.0](https://github.com/RodolfoFigueroa/dagster-components/compare/v0.1.0...v0.2.0) (2026-07-10)


### Features

* Improve table delete ([4e1f12f](https://github.com/RodolfoFigueroa/dagster-components/commit/4e1f12f3e14638bcb6831f0fb5418a0fb5a6d639))
* Setup release please ([b2f9a75](https://github.com/RodolfoFigueroa/dagster-components/commit/b2f9a7576a0229a7404a72f559d741051556da96))


### Bug Fixes

* Widen accepted types for earthengine ([705e500](https://github.com/RodolfoFigueroa/dagster-components/commit/705e500a5b27db7bc7ca0c7817d40a79668acbf6))
