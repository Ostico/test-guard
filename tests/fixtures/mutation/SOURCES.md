# Mutation report fixtures: where each one comes from

Third-party reports are data only: tests read them as JSON or XML and never run anything from them.

## Copied from upstream, unchanged

- `stryker_net.json`: Stryker.NET example report from mutation-testing-elements,
  `packages/elements/testResources/csharp-example/mutation-report.json`, commit
  `c49d9a5e5e71d67972747cf07edd27fae110b86d`
  (https://github.com/stryker-mutator/mutation-testing-elements/blob/c49d9a5e5e71d67972747cf07edd27fae110b86d/packages/elements/testResources/csharp-example/mutation-report.json).
  License: Apache-2.0. Git blob `56400800dbf2c640638a9bc8bd0ad7bf5d54be60` (same as upstream).
  Shape: `schemaVersion` `"1"`, integer ids, Windows `projectRoot` with a lowercase drive, one
  relative backslash key and absolute backslash keys, statuses Survived 11, Killed 2, Timeout 1,
  Pending 1, BuildError 2, Skipped 1.
- `stryker4s.json`: Stryker4s example report from mutation-testing-elements,
  `packages/elements/testResources/scala-example/mutation-report.json`, commit
  `63340d68d327987b3cdc392669d1369220e6a50d`
  (https://github.com/stryker-mutator/mutation-testing-elements/blob/63340d68d327987b3cdc392669d1369220e6a50d/packages/elements/testResources/scala-example/mutation-report.json).
  License: Apache-2.0. Git blob `90f911c5d23ccd6a1e56a0a5910f806a7955d20e` (same as upstream).
  Shape: `schemaVersion` `"1"`, string ids, relative `projectRoot` `src/main/scala/stryker4s` while
  every key already starts with it, Killed 162, Survived 69.
- `pit/mutations.xml`: PIT report from hcoles/pitest,
  `pitest-aggregator/src/test/resources/full-data/mutations.xml`, master as of 2026-12-05 (last
  commit touching the file: `a6179d781848b21af4c50e861dd34d25f129b7ca`)
  (https://github.com/hcoles/pitest/blob/a6179d781848b21af4c50e861dd34d25f129b7ca/pitest-aggregator/src/test/resources/full-data/mutations.xml).
  License: Apache-2.0. Git blob `fac559e5e6de073f4874cf1e9fa1d3e938c9f5d2` (same as upstream).
  Shape: `<mutations>` root without the `partial` attribute, double-quoted attributes, the
  `<indexes>` and `<blocks>` form, two mutants of `com.mycompany.OrderedWeightedValueSampler`
  (`OrderedWeightedValueSampler.java`): line 77 KILLED `MathMutator` in `<init>` (escaped as
  `&lt;init&gt;`), line 202 NO_COVERAGE `ReturnValsMutator` in `close`.

## Built by hand from the engine's report writer

Each file follows the writer's field names, `schemaVersion` form, key form and id form. The
source code, paths and outcomes inside are made up.

- `strykerjs_project_root.json`: StrykerJS 10.1.1, built from
  `packages/core/src/reporters/mutation-test-report-helper.ts` of stryker-mutator/stryker-js at tag
  `v10.1.1` (commit `959127763e5bbe2eb65f5341a8161780d6d8a476`). License: Apache-2.0.
  Shape: `schemaVersion` `"1.0"`, `projectRoot` is `process.cwd()` (absolute, here a monorepo
  package `packages/web`), keys relative to it with `/`, string ids.
- `mull.json`: Mull 0.39.1, built from `rust/mull-reporters/src/elements_reporter.rs` of
  mull-project/mull at commit `9a18fa9f68ceaf9f4340bebcb50c0781a321743b`. License: Apache-2.0.
  Shape: `schemaVersion` `"1.7"`, absolute keys (the paths of the compilation database), no
  `projectRoot`, string ids `<mutator>:<file>:<line>:<column>`, `config` and `mutationScore`.
- `muter.json`: Muter (master, after release 17), built from
  `Sources/muterCore/TestReporting/Stryker/StrykerReporter.swift` of
  muter-mutation-testing/muter at commit `4b81d78a0d10adff1e1b9ac88a52b6055c2e500e`.
  License: MIT. Shape: `schemaVersion` `"2"`, sorted keys, absolute `projectRoot` (a macOS
  runner, here a package in the `Calculator` directory), keys relative to it, string ids that
  number the mutants, `statusReason` from Muter's outcome text.
- `butcher.json`: butcher 0.3.0 (pub.dev), built from
  `packages/butcher/lib/src/report/stryker_json_sink.dart`,
  `packages/butcher/lib/src/engine/mutant_generator.dart` and
  `packages/butcher_report/lib/src/` of memento-engineering/butcher at tag `butcher-v0.3.0`
  (commit `d4e24876ac99db1a97e49da5a878d02d321e9ebf`). License: MIT.
  Shape: `schemaVersion` `"1"`, keys relative to the project root with `/`, no `projectRoot`,
  string ids `<file>:<offset>:<mutator>:<replacement>`.
- `lmut.json`: lmut (lua-mutation-test) 0.0.7, built from `src/report.rs` and `src/mutant.rs` of
  lua-mutation-test/lua-mutation-test at tag `v0.0.7` (commit
  `2a1ac9a3ed67f138220c1bdca0050ff022723386`). License: Apache-2.0.
  Shape: `schemaVersion` `"2.0"`, `projectRoot` set (the path given on the command line,
  absolute here), keys relative to it, string ids of 16 hex digits.
- `pit/multi_module.xml`: PIT, built from
  `pitest-entry/src/main/java/org/pitest/mutationtest/report/xml/XMLReportListener.java` of
  hcoles/pitest in two versions: tag `1.9.0` and later (master commit
  `6c95a223357eb276a305d50705c04e08da7a29c5`: `<mutations partial="...">` root, single-quoted
  attributes, `<indexes><index>` and `<blocks><block>`) for the six `com.acme.billing` mutants,
  and tag `1.8.0` and earlier (a bare `<index>` and `<block>`, the first index only) for the four
  `com.acme.shipping` mutants. Statuses and `detected` values from
  `pitest/src/main/java/org/pitest/mutationtest/DetectionStatus.java`. License: Apache-2.0.
  Shape: one file with both forms (a real report has one), each of the ten PIT statuses once,
  two packages that each hold an `Order` class in `Order.java` (two Maven modules `billing` and
  `shipping`), an inner class `Order$Line`, a mutant with two indexes, an escaped `&lt;init&gt;`.

## Written by a real engine run

- `mutmut/mutants/src/calc.py.meta`: mutmut 3.10.0 (PyPI, https://pypi.org/project/mutmut/3.10.0/, license BSD-3-Clause), Python 3.12.13,
  pytest 9.2.0, libcst 1.9.0, run on 2026-12-05 over a sample project made for this fixture.
  The file is copied byte for byte from the run's `mutants/` directory (sha256
  `e019f3e0aa3e1e2e6e7c8fafb200cce7b7ba8f9690cbc15946f79282e2708f9a`).
  Project: `pyproject.toml` with `[tool.mutmut] source_paths = ["src/"]` and pytest
  `pythonpath = ["src"]`; `src/calc.py`:

  ```python
  def clamp(value, low, high):
      if value < low:
          return low
      if value > high:
          return high
      return value


  def discount(price, percent):
      if percent <= 0:
          return price
      return price - price * percent / 100
  ```

  `tests/test_calc.py` checks `clamp(-5, 0, 10) == 0`, `clamp(5, 0, 10) == 5` and
  `discount(200, 10) == 180`. Commands: `mutmut run`, then `mutmut results --all true`, which
  printed:

  ```
  calc.x_clamp__mutmut_1: survived
  calc.x_clamp__mutmut_2: survived
  calc.x_discount__mutmut_1: survived
  calc.x_discount__mutmut_2: survived
  calc.x_discount__mutmut_3: killed
  calc.x_discount__mutmut_4: killed
  calc.x_discount__mutmut_5: killed
  calc.x_discount__mutmut_6: killed
  ```

  Shape: one `.meta` for one source file, keys `calc.x_<function>__mutmut_<n>` (the `src.`
  prefix dropped), exit codes 0 and 1 only, `source_span_by_key` values
  `[start_line, start_col, end_line, end_col]` with 1-based lines (clamp mutants on lines 2 and
  4, discount mutants on lines 10 and 12, as `mutmut show <key>` confirms), empty
  `type_check_error_by_key` and `removed_span_by_key`.

## Older fixtures

- `stryker.json` and `infection.json`: added in part 2 (Layer 0), commit `b09885c`; see that
  commit for their origin.
