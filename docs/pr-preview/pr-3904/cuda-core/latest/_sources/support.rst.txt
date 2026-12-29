.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

.. _cuda-core-support:

``cuda.core`` Support Policy
============================

Versioning Scheme
-----------------

``cuda.core`` follows `Semantic Versioning (SemVer) <https://semver.org/>`_ with the version
format ``major.minor.patch``:

- **Major**: Bumped when a new CUDA major release is out and support for the oldest CUDA major
  version is dropped. Breaking API changes only happen at major-version boundaries.
- **Minor**: Bumped when new, backward-compatible features are added, or when a new Python feature
  release is out and the oldest supported Python version reaches EOL.
- **Patch**: Bumped for bug fixes and backward-compatible maintenance updates.

Unlike ``cuda.bindings``, the ``cuda.core`` version is *not* aligned with the CUDA Toolkit version.
Consult the table below or the :doc:`release notes <release>` to determine which CUDA versions are
supported by a given ``cuda.core`` release.

Project Lifecycle & Release Cadence
***********************************

- ``cuda.core`` follows its own release cadence, independent of CUDA Toolkit releases, as long as
  SemVer guarantees are maintained.

   - We currently aim for bimonthly releases, though this is subject to change.

- Major version releases are aligned to CUDA major version releases.
- New features may be delivered in minor releases at any time — not gated by the CUDA Toolkit
  release schedule.
- Patch releases can be made on an as-needed basis, subject to urgency and the team's bandwidth.
- We currently do not plan to maintain multiple releases, nor have any backport policy for new features or bug fixes.
- Deprecation notices will be issued at least for one (1) minor release, before the actual removal
  happens.

CUDA Version Support
--------------------

``cuda.core`` is actively maintained to support the two (2) most recent CUDA major versions. For
example, ``cuda.core`` 1.x supports CUDA 12 and 13.

In particular, what this entails is that all CUDA minor versions within the two major releases
(12.x, 13.x) are supported by the same ``cuda-core`` package at run time. Any CUDA driver and any
CUDA Toolkit libraries of a supported major work with the same ``cuda-core`` wheel. The exception
is ``cuda-bindings``, which has a minimum version per release. See
:ref:`cuda-core-bindings-floor` below.

When a new CUDA major version is released and support for the oldest major version is dropped,
``cuda.core`` will release a new major version (e.g., 1.x → 2.0.0).

.. list-table:: CUDA Version Support Matrix
   :header-rows: 1

   * - ``cuda.core`` version
     - Supported CUDA versions
   * - 1.x
     - 12, 13

As with any CUDA library, certain features may impose additional requirements on the minimum
CUDA library or CUDA driver versions. Refer to the individual module documentation for details.

.. _cuda-core-bindings-floor:

``cuda-bindings`` Version Requirements
**************************************

For each supported CUDA major version, each ``cuda-core`` release declares a minimum
``cuda-bindings`` version, its *floor*. The floor is the oldest ``cuda-bindings`` release that
meets two conditions. It was generated from the ``cuda.h`` major.minor that the published
``cuda-core`` wheels are built against. It provides every ``cuda-bindings`` API and fix that
``cuda-core`` needs. The ``minimal-sysctk12`` and ``minimal-sysctk13`` extras of ``cuda-core``
in ``pyproject.toml`` declare the floors of the current release, and the ``cu12`` and ``cu13``
extras include them. The build, the import-time check, this page, and CI all read them from
there. pip and uv see a floor only when ``cuda-core`` is installed with one of these extras.

.. list-table:: ``cuda-bindings`` floors
   :header-rows: 1

   * - ``cuda-core`` version
     - CUDA 12
     - CUDA 13
   * - |release|
     - ``cuda-bindings`` >= |cuda-bindings-floor-cu12|
     - ``cuda-bindings`` >= |cuda-bindings-floor-cu13|

- **At run time**, ``import cuda.core`` requires an installed ``cuda-bindings`` that meets three
  conditions. It has the same major as the ``cuda-core`` build in use and is at least as new as
  that build's floor. It was generated from a ``cuda.h`` at least as new, by major.minor, as the
  one the build compiled against. The published wheels are built against the floor's header, so
  the floor alone satisfies them. An older ``cuda-bindings`` fails at import with a message that
  names the version found, the version required, and the ``pip`` command that fixes it.
  ``cuda.core`` supports a newer ``cuda-bindings`` of the same major.
- **At build time**, a source build requires ``cuda-bindings`` at or above the floor. It also
  requires a ``cuda.h``, located through ``CUDA_PATH`` or ``CUDA_HOME``, of the same major.minor
  as the header that ``cuda-bindings`` was generated from. Any other configuration fails the
  build with a message that names what was found and what is required. ``cuda.core`` does not
  support a build against a CUDA Toolkit older than the floor's minor.
- **The CUDA driver.** The floor does not change the driver requirement. A ``cuda-core`` build
  works with every driver of its CUDA major. An older driver can lack some of the build's
  features. In that case ``cuda-core`` never crashes or returns a wrong result; depending on the
  feature, it may raise an error or emulate the feature.

A floor moves only for one of two reasons. A ``cuda-core`` release needs a newer
``cuda-bindings`` API or fix, or its wheels are built against a newer CUDA minor version. A new
``cuda-bindings`` release alone does not move a floor, and a ``cuda-core`` release alone does
not. The :doc:`release notes <release>` list every move.

.. _cuda-core-mvc-best-practices:

Minor Version Compatibility Best Practices
******************************************

CUDA Minor Version Compatibility (MVC) allows a newer CUDA Toolkit to run on an older CUDA driver
within the same major version (for example, CUDA Toolkit 12.8 with a CUDA 12.4 driver). See the
`CUDA Compatibility Guide <https://docs.nvidia.com/deploy/cuda-compatibility/>`_ for background.

**Compile and link to CUBIN, not PTX, for execution.** An older driver cannot load PTX generated by
a newer toolchain and raises ``CUDA_ERROR_UNSUPPORTED_PTX_VERSION``, whereas it can load a CUBIN
built by a newer toolchain of the same CUDA major version. Only emit ``"ptx"`` when you need to
inspect or debug the intermediate output:

.. code-block:: python

   from cuda.core import Program, ProgramOptions

   opts = ProgramOptions(arch="sm_80")

   # Avoid: loading newer PTX on an older driver fails with CUDA_ERROR_UNSUPPORTED_PTX_VERSION
   ptx = Program(src, "c++", opts).compile("ptx")
   # ptx.get_kernel("my_kernel")

   # Recommended: produce a CUBIN for execution
   cubin = Program(src, "c++", opts).compile("cubin")
   kernel = cubin.get_kernel("my_kernel")

**Use Program and Linker with nvJitLink for PTX and LTO-IR inputs.** When you already have PTX or
LTO-IR modules, compile or link them to a CUBIN through ``cuda.core`` rather than passing PTX
directly to the driver. Under the hood, :class:`Program` and :class:`Linker` use ``nvJitLink`` to
produce a driver-loadable CUBIN:

.. code-block:: python

   from cuda.core import Linker, LinkerOptions, ObjectCode, Program, ProgramOptions

   # Compile a single PTX module (str) to CUBIN via nvJitLink
   cubin = Program(ptx_str, "ptx", ProgramOptions(arch="sm_80")).compile("cubin")

   # Link multiple PTX modules (bytes or file paths) to CUBIN via nvJitLink
   objs = (ObjectCode.from_ptx(ptx1_bytes), ObjectCode.from_ptx(ptx2_bytes))
   cubin = Linker(*objs, options=LinkerOptions(arch="sm_80")).link("cubin")

   # Link multiple LTO-IR modules (bytes or file paths) to CUBIN via nvJitLink
   lto_objs = (ObjectCode.from_ltoir(lto1_bytes), ObjectCode.from_ltoir(lto2_bytes))
   cubin = Linker(
       *lto_objs, options=LinkerOptions(arch="sm_80", link_time_optimization=True)
   ).link("cubin")

**Ensure nvJitLink (>= 12.3) is installed.** If ``nvJitLink`` is missing or older than 12.3,
``cuda.core`` falls back to the driver's ``cuLink*`` APIs, which cannot compile PTX newer than the
installed driver. You can verify the active backend with :meth:`Linker.which_backend`:

.. code-block:: python

   from cuda.core import Linker

   # "nvJitLink" enables MVC for PTX/LTO-IR; "driver" means nvJitLink is missing or < 12.3
   assert Linker.which_backend() == "nvJitLink"

Python Version Support
----------------------

``cuda.core`` supports all Python versions following the `CPython EOL schedule
<https://devguide.python.org/versions/>`_. As of writing, Python 3.11 – 3.15 are supported.

When a new Python feature version is released and the oldest supported version reaches EOL,
``cuda.core`` will bump its minor version accordingly.

Free-threading Build Support
----------------------------

Starting ``cuda-core`` 0.4.0, packages for the `free-threaded interpreter
<https://docs.python.org/3/howto/free-threading-python.html>`_ are shipped to PyPI and conda-forge.
This support is currently *experimental*.

For now, you are responsible for making sure that calls into the underlying CUDA libraries
are thread-safe. This is subject to change.

----

The NVIDIA CUDA Python team reserves the right to amend the above support policy. Any major changes,
however, will be announced to users in advance.
