# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import atexit

from cuda.bindings cimport cydriver

from cuda.core._rt cimport (
    driver_log_get_error_note_buffer_size,
    driver_log_is_registered,
    driver_log_register_callback,
    driver_log_set_error_note_buffer_size,
    driver_log_unregister_callback,
)
from cuda.core._utils.cuda_utils cimport HANDLE_RETURN
from cuda.core._utils.version cimport cy_driver_version


cdef int _MAX_ERROR_NOTE_BUFFER_SIZE = 1000


class DriverLog:
    """The CUDA driver's log.

    With error notes enabled, a :class:`~cuda.core.CUDAError` raised for a
    failed driver call carries the driver's log messages as notes
    (``__notes__``), one note per log line, under the title
    ``"CUDA driver log"``. Each thread keeps its newest
    :attr:`error_note_buffer_size` log lines since its last failed
    ``cuda.core`` driver call. They may include other libraries' driver calls
    on the same thread. A successful call does nothing.

    The notes are best-effort: they assume the driver calls its log callback
    on the failing call's thread before the call returns, which CUDA does not
    guarantee. If the callback thread differs, notes are missing.

    Error notes are off by default and require CUDA driver 12.9 or newer.

    .. versionadded:: 1.4.0
    """

    # DriverLog has no state of its own: every instance controls the same
    # process-wide settings, which cover every thread.
    __slots__ = ()

    @property
    def error_note_enabled(self) -> bool:
        """Whether error notes are enabled (read-only).

        .. versionadded:: 1.4.0
        """
        return driver_log_is_registered()

    @property
    def error_note_buffer_size(self) -> int:
        """The most log lines each thread keeps (default 10, max 1000).

        A failed driver call may log several lines. When the buffer is full,
        a new line drops the oldest one.

        .. versionadded:: 1.4.0
        """
        return driver_log_get_error_note_buffer_size()

    @error_note_buffer_size.setter
    def error_note_buffer_size(self, int n) -> None:
        if not 1 <= n <= _MAX_ERROR_NOTE_BUFFER_SIZE:
            raise ValueError(
                f"error_note_buffer_size must be between 1 and {_MAX_ERROR_NOTE_BUFFER_SIZE} (got {n})"
            )
        driver_log_set_error_note_buffer_size(n)

    def enable_error_note(self) -> None:
        """Enable error notes for every thread. Calling it again has no effect.

        Raises
        ------
        NotImplementedError
            If the CUDA driver is older than 12.9.

        .. versionadded:: 1.4.0
        """
        cdef cydriver.CUresult st
        if cy_driver_version() < (12, 9, 0):
            raise NotImplementedError("DriverLog.enable_error_note() requires CUDA driver 12.9 or newer")
        with nogil:
            st = driver_log_register_callback()
        HANDLE_RETURN(st)

    def disable_error_note(self) -> None:
        """Disable error notes for every thread. Calling it again has no effect.

        .. versionadded:: 1.4.0
        """
        cdef cydriver.CUresult st
        with nogil:
            st = driver_log_unregister_callback()
        HANDLE_RETURN(st)


def _unregister_on_exit() -> None:
    with nogil:
        driver_log_unregister_callback()


atexit.register(_unregister_on_exit)
