# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numbers
import sys
from collections.abc import Callable
from typing import Any

from ._envvar import envvar_bool
from ._nvvm_utils import check_nvvm_compiler_options
from ._ptx_utils import get_minimal_required_cuda_ver_from_ptx_ver, get_ptx_ver
from ._version_check import warn_if_cuda_major_version_mismatch

if sys.platform != "win32":
    # TODO(#1571): build _cufilt on Windows and export demangle there too.
    from ._cufilt import demangle

_handle_getters: dict[type, Callable[[Any], int]] = {}


def _add_cuda_native_handle_getter(t: type, getter: Callable[[Any], int]) -> None:
    _handle_getters[t] = getter


def get_cuda_native_handle(obj: Any) -> int:
    """Returns the address of the provided CUDA Python object as a Python int.

    Parameters
    ----------
    obj : Any
        CUDA Python object. A plain :class:`int`, such as a handle returned by
        :mod:`cuda.bindings._v2.driver` or :mod:`cuda.bindings._v2.runtime`, is
        already a native handle and is returned unchanged. Other integer
        scalars, such as the NumPy integers that index the arrays returned by
        the ``_v2`` bindings, are converted to a plain :class:`int`.

    Returns
    -------
    int : The object address.
    """
    obj_type = type(obj)
    # The _v2 bindings represent handles as plain ints.
    if obj_type is int:
        return obj
    try:
        getter = _handle_getters[obj_type]
    except KeyError:
        # Integer scalars that are not an exact ``int``, such as the NumPy integers that index the arrays
        # returned by the _v2 bindings. ``bool`` is not a handle.
        if isinstance(obj, numbers.Integral) and not isinstance(obj, bool):
            return int(obj)
        raise TypeError("Unknown type: " + str(obj_type)) from None
    # Deliberately outside the try: a KeyError raised by the getter itself is a
    # bug in that getter, not an unregistered type.
    return getter(obj)
