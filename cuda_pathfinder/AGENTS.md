This file describes `cuda_pathfinder`, a Python sub-package of
[cuda-python](https://github.com/NVIDIA/cuda-python). It locates and loads
NVIDIA dynamic libraries (CTK, third-party, and driver) across Linux and
Windows.

## Scope and principles

- **Language**: all implementation code in this package is pure Python.
- **Public API**: keep user-facing imports stable via `cuda.pathfinder`.
  Internal modules should stay under `cuda.pathfinder._*`.
- **Behavior**: loader behavior must remain deterministic and explicit. Avoid
  "best effort" silent fallbacks that mask why discovery/loading failed.
- **Cross-platform**: preserve Linux and Windows behavior parity unless a change
  is explicitly platform-scoped.

## Package architecture

- **Descriptor source-of-truth**: `cuda/pathfinder/_dynamic_libs/descriptor_catalog.py`
  defines canonical metadata for known libraries.
- **Registry layers**:
  - `lib_descriptor.py` builds the name-keyed runtime registry from the catalog.
  - `supported_nvidia_libs.py` derives the library-name sets that the package
    itself reads from the catalog.
- **Search pipeline**:
  - `search_steps.py` implements composable find steps (`site-packages`,
    `CONDA_PREFIX`, `CUDA_HOME`/`CUDA_PATH`, canary-assisted CTK root flow).
  - `search_platform.py` resolves one library's catalog rules for a target
    `Platform`; `platform_loader.py` picks the loader for the running OS.
- **Load orchestration**:
  - `load_nvidia_dynamic_lib.py` coordinates find/load phases, dependency
    loading, driver-lib fast path, and cache semantics.
- **CTK-root canary probe**:
  - `canary_probe.py` finds the CUDA Toolkit root by loading a canary library
    in a fresh Python process. Library, header and binary discovery share it.
- **Static and bitcode libraries**:
  - `_static_libs/locate_file.py` holds the one search that
    `find_static_lib.py` and `find_bitcode_lib.py` share.
- **Process isolation helper**:
  - `cuda/pathfinder/_dynamic_libs/dynamic_lib_subprocess.py` runs in a fresh
    Python process: for the CTK-root canary probe, and for tests where process
    global dynamic loader state would otherwise leak.

## Editing guidance

- **Edit authored descriptors, not derived tables**: when adding/changing a
  library, update `descriptor_catalog.py`. The name sets in
  `supported_nvidia_libs.py` are computed from it, so there are no derived
  tables to edit by hand.
- **Respect cache semantics**: `load_nvidia_dynamic_lib` is cached. Never add
  behavior that closes returned handles or assumes repeated fresh loads.
- **Keep error contracts intact**:
  - unknown name -> `DynamicLibUnknownError`
  - known but unsupported on this OS -> `DynamicLibNotAvailableError`
  - known/supported but not found/loadable -> `DynamicLibNotFoundError`
- **One error tree**: a public error class that says what a lookup could not
  provide (unknown, not available, not found, unsupported architecture)
  derives from `PathfinderError` (`cuda/pathfinder/_utils/errors.py`); an
  unknown name raises `UnknownNameError` or a subclass. Keep the built-in
  bases the existing classes already have.
- **Spell `found_via` labels once**: package code uses the constants in
  `cuda/pathfinder/_utils/found_via.py` and never types the label strings.
  The labels are public and the Linux loader branches on them. Tests type
  the strings on purpose: that pins the public values.
- **Do not hardcode host assumptions**: avoid baking in machine-local paths,
  shell-specific quoting, or environment assumptions.
- **Prefer focused abstractions**: if a change is platform-specific, route it
  through existing platform abstraction points instead of branching in many call
  sites.
- **Search code takes a `Platform`**: code that decides where to look gets a
  `Platform` (`cuda/pathfinder/_utils/platform_aware.py`) as an argument and
  does not read `sys.platform`. Public functions pass `current_platform()`.
  Tests of search rules pass `LINUX`, `WINDOWS_X64` or `WINDOWS_ARM64`
  instead of patching a flag.
- **A rule that differs between platforms is data, not an `if`**: do not add
  an OS check to search code. Put the rule in one of these places:
  - a field on `Platform`, when the rule is the same for every library,
    header or utility (for example the conda root);
  - the entry's per-OS rules in the library or header catalog, read with
    `DescriptorSpec.on(platform)` or `HeaderDescriptorSpec.on(platform)`;
  - a table next to the search that uses it, keyed by `Platform`
    (`_CUDADEVRT_INFO` for static libraries) or, when the architecture does
    not matter, by `Platform.os` (`_UTILITY_RULES` for binary utilities).
- **Some code follows the running machine, by design**: code that calls the
  operating system (the `load_dl_*` loaders, `platform_loader.py`,
  `driver_info.py`, `windows_nsight.py`, `_utils/windows_arch.py`), the
  CTK-root canary probe, the site-packages scan, the Program Files lookup
  for libraries (`SearchContext.program_files_root_globs`), and
  `system_install_dir_patterns` for headers (it reads the machine's
  multiarch setting and expands environment variables). The public names
  chosen at import describe the running platform too: `SUPPORTED_LIBNAMES`,
  `ALL_AVAILABLE_LIBNAMES`, `SUPPORTED_HEADERS_CTK` and
  `SUPPORTED_BITCODE_LIBS` (filtered by each entry's `available_on`).

## Testing expectations

- **Primary command**: run `pytest tests/` from `cuda_pathfinder/`.
- **Real-loading tests**: prefer spawned child-process tests for actual dynamic
  loading behavior; avoid in-process cross-test interference.
- **Cache-aware tests**: if a test patches internals used by
  `load_nvidia_dynamic_lib`, call `load_nvidia_dynamic_lib.cache_clear()`.
- **Negative-case names**: use obviously fake names (for example
  `"not_a_real_lib"`) in unknown/invalid-lib tests.
- **INFO summary in CI logs**: use `info_summary_append` for useful
  test-context lines visible in terminal summaries.
- **Strictness toggle**:
  `CUDA_PATHFINDER_TEST_LOAD_NVIDIA_DYNAMIC_LIB_STRICTNESS` controls whether
  missing libraries are tolerated (`see_what_works`) or treated as failures
  (`all_must_work`).

## Useful commands

- Run package tests: `pytest tests/`
- Build package docs: `cd docs && ./build_docs.sh`
