# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import operator
import os
import stat
import sys
import threading
import warnings
from collections import OrderedDict
from collections.abc import Iterable
from types import ModuleType, TracebackType
from typing import TYPE_CHECKING, TypeAlias

from cuda.core import CUDAWarning, Device, Stream
from cuda.core._context import Context
from cuda.core._memory._buffer import Buffer
from cuda.core._utils.pycompat import BufferProtocol

from ._transfer import (
    _call_in_context,
    _CountPool,
    _file_context,
    _HostBuffer,
    _Transfer,
    _validate_stream,
)

if TYPE_CHECKING:
    from ._iterator import _ReadIterator

# cuObject and other remote storage backends can reuse the GPU buffer and
# transfer lifetime machinery when they have compatible completion semantics.
_Path = str | bytes | os.PathLike[str] | os.PathLike[bytes]
_IOBuffer: TypeAlias = Buffer | BufferProtocol
_FileEntry = tuple[_IOBuffer, int, int | None]
_MAX_OFFSET = (1 << 63) - 1
_MODES = {
    "rb": os.O_RDONLY,
    "r+b": os.O_RDWR,
    "wb": os.O_WRONLY | os.O_CREAT,
    "w+b": os.O_RDWR | os.O_CREAT,
    "xb": os.O_WRONLY | os.O_CREAT | os.O_EXCL,
    "x+b": os.O_RDWR | os.O_CREAT | os.O_EXCL,
}


def open_file(path: _Path, mode: str = "rb", *, device: Device | int, direct: bool = False) -> _File:
    """Open a regular binary file for transfers to or from host or device memory.

    Parameters
    ----------
    path : str or bytes or os.PathLike
        Path to a local filesystem file.
    mode : str, optional
        Binary mode. Use ``"rb"`` to read, ``"wb"`` to create or truncate,
        or ``"xb"`` to create exclusively. Add ``+`` for read/write access.
    device : Device or int
        CUDA device or ordinal for transfers. The file retains the device's
        configured context, or its primary context if it has no configured context.
    direct : bool, optional
        Open with Linux ``O_DIRECT``. cuFile chooses the transfer path based
        on the filesystem, hardware, and its configuration. It can use host
        staging internally.

    Returns
    -------
    :class:`._File`
        An open file for positional synchronous, asynchronous, and batch I/O. Use as a
        context manager or call ``close()``.

    Notes
    -----
    Requires Linux and the cuFile runtime.
    """
    device = _resolve_device(device)
    return _open_file(
        path, mode, direct=direct, truncate=True, device_id=device.device_id, context=_file_context(device)
    )


def _resolve_device(device: Device | int) -> Device:
    return device if isinstance(device, Device) else Device(operator.index(device))


def _open_file(
    path: _Path,
    mode: str,
    *,
    direct: bool,
    truncate: bool,
    device_id: int | None = None,
    context: Context | None = None,
    count_pool: _CountPool | None = None,
) -> _File:
    if sys.platform != "linux":
        raise RuntimeError("cuFile storage is available only on Linux")
    if mode in ("rb+", "wb+", "xb+"):
        mode = mode[0] + "+b"
    if mode not in _MODES:
        raise ValueError("mode must be a binary mode: rb, r+b, wb, w+b, xb, or x+b")
    from cuda.bindings import cufile

    # Resolve the optional runtime before opening a path for writing.
    cufile.get_version()
    if count_pool is None and context is not None:
        count_pool = _CountPool()
    file = _File(cufile, mode, device_id, context, count_pool)
    fd = os.open(path, _MODES[mode] | (os.O_DIRECT if direct else 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("cuFile storage requires a regular file")
        desc = cufile.Descr()
        desc.type = cufile.FileHandleType.OPAQUE_FD
        desc.handle.fd = fd
        desc.fs_ops = 0
        file._handle = cufile.handle_register(desc.ptr)
        if truncate and mode.startswith("w"):
            os.ftruncate(fd, 0)
    except BaseException as error:
        if file._handle is not None:
            try:
                cufile.handle_deregister(file._handle)
            except Exception as exc:
                error.add_note(f"cuFile deregistration failed: {exc}")
        try:
            os.close(fd)
        except OSError as exc:
            error.add_note(f"closing the file descriptor failed: {exc}")
        raise
    file._fd = fd
    return file


class _Request:
    """Completion of one positional transfer submitted to a CUDA stream."""

    def __init__(self, cufile: ModuleType, writing: bool, *, empty: bool = False):
        self._cufile = cufile
        self._writing = writing
        self._native = None if empty else _Transfer()
        self._count = 0 if empty else None
        self._observed = False
        self._lock = threading.Lock()

    def _complete(self, *, wait: bool) -> int | None:
        # Keep a local reference to release CUDA owners after unlocking.
        if not self._lock.acquire(blocking=wait):
            return None
        try:
            native = self._native
            if native is not None:
                count = native.complete(wait)
                if count is not None:
                    self._count = count
                    self._native = None
            return self._count
        finally:
            self._lock.release()

    @property
    def is_done(self) -> bool:
        """Whether the transfer has finished. Use `result()` for its status."""
        return self._complete(wait=False) is not None

    def result(self) -> int:
        """Wait for this transfer and return the number of bytes transferred.

        A successful read may be short, including zero bytes at EOF. Raises
        on a transfer error. Repeated calls return the same outcome.
        """
        count: int = self._complete(wait=True)  # type: ignore[assignment]
        with self._lock:
            self._observed = True
        if count == -1:
            operation = "write" if self._writing else "read"
            raise OSError(f"cuFile asynchronous {operation} failed")
        if count < 0:
            try:
                error = self._cufile.cuFileError(-count)
            except ValueError:
                # The compatibility path can return a negative POSIX errno.
                error = OSError(-count, os.strerror(-count))
            raise error
        return count


class _File:
    """A binary file for positional host or device I/O, returned by `open_file()`.

    Blocking transfers use the file's CUDA context. Synchronize prior CUDA
    work on the affected buffers before calling a blocking method.
    """

    def __init__(
        self,
        cufile: ModuleType,
        mode: str,
        device_id: int | None,
        context: Context | None,
        count_pool: _CountPool | None,
    ):
        self._fd: int | None = None
        self._handle: int | None = None
        self._cufile = cufile
        self._device_id = device_id
        self._context = context
        self._readable = mode.startswith("r") or "+" in mode
        self._writable = not mode.startswith("r") or "+" in mode
        self._pending: OrderedDict[_Request, None] = OrderedDict()
        self._pending_lock = threading.Lock()
        self._count_pool = count_pool
        self._unresolved_batch = False

    @property
    def closed(self) -> bool:
        """Whether this file has been closed."""
        return self._fd is None

    @property
    def size(self) -> int:
        """Current file size in bytes. Wait for pending writes to observe their size."""
        fd = self._fd
        if fd is None:
            raise ValueError("I/O on a closed cuFile file")
        return os.fstat(fd).st_size

    def __enter__(self) -> _File:
        if self.closed:
            raise ValueError("I/O on a closed cuFile file")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            self.close()
        except Exception as cleanup:
            if exc is None:
                raise
            exc.add_note(f"closing the cuFile file failed: {cleanup}")

    def __del__(self):
        if self._fd is not None and not sys.is_finalizing():
            try:
                self.close()
            except Exception as exc:
                warnings.warn(f"closing the cuFile file failed: {exc}", CUDAWarning, stacklevel=2)

    def close(self) -> None:
        """Wait for outstanding I/O, deregister the file, and close its descriptor.

        Raises if an outstanding request failed and its error has not already
        been retrieved. When completion cannot be established, keeps the file
        open so the caller can retry.
        """
        fd = self._fd
        if fd is None:
            return
        if self._unresolved_batch:
            raise RuntimeError("cuFile batch completion could not be established; the file is still retained")
        for request in self._pending:
            request._complete(wait=True)
        self._cufile.handle_deregister(self._handle)
        self._fd = None
        self._handle = None
        error = None
        try:
            os.close(fd)
        except OSError as exc:
            error = exc
        for request in self._pending:
            if request._count < 0 and not request._observed:  # type: ignore[operator]
                try:
                    request.result()
                except Exception as exc:
                    if error is None:
                        error = exc
                    else:
                        error.add_note(str(exc))
        self._pending.clear()
        self._count_pool = None
        if error is not None:
            raise error

    def _check_access(self, writing: bool) -> None:
        if self.closed:
            raise ValueError("I/O on a closed cuFile file")
        if self._unresolved_batch:
            raise RuntimeError("cuFile batch completion could not be established")
        if not (self._writable if writing else self._readable):
            raise OSError("cuFile file is not writable" if writing else "cuFile file is not readable")

    @staticmethod
    def _prepare(
        buffer: Buffer | _HostBuffer, offset: int, size: int | None, *, buffer_offset: int = 0
    ) -> tuple[int, int]:
        offset = operator.index(offset)
        capacity = buffer.size - buffer_offset
        size = capacity if size is None else operator.index(size)
        if not 0 <= size <= capacity:
            raise ValueError("size must be between zero and the available buffer size")
        if offset < 0 or offset + size > _MAX_OFFSET:
            raise ValueError("the file byte range must fit in a nonnegative signed 64-bit offset")
        return offset, size

    def _transfer(
        self, buffer: Buffer, offset: int, size: int | None, *, writing: bool, stream: Stream, buffer_offset: int = 0
    ) -> _Request:
        if not isinstance(buffer, Buffer):
            raise TypeError("asynchronous cuFile I/O requires a cuda.core.Buffer")
        self._check_access(writing)
        _validate_stream(stream, -1 if self._device_id is None else self._device_id)
        context = self._require_context()
        if stream.context != context:
            raise ValueError("cuFile file and stream must use the same CUDA context")
        _call_in_context(context, _validate_buffer, buffer, self._device_id, True)
        offset, size = self._prepare(buffer, offset, size, buffer_offset=buffer_offset)
        if size == 0:
            _validate_stream(stream, check_capture=True)
        request = _Request(self._cufile, writing, empty=size == 0)
        native = request._native
        if native is not None:
            # Check one prior request per submission to bound the polling
            # cost and give older requests a chance to retire.
            with self._pending_lock:
                previous = next(iter(self._pending), None)
                if previous is not None:
                    self._pending.move_to_end(previous)
            if previous is not None:
                count = previous._complete(wait=False)
                if count is not None and (count >= 0 or previous._observed):
                    with self._pending_lock:
                        self._pending.pop(previous, None)
            # Publish before submission in case the CUDA event or context
            # restoration fails after cuFile has accepted the operation.
            with request._lock:
                with self._pending_lock:
                    self._pending[request] = None
                native.submit(
                    self._cufile,
                    self._handle,  # type: ignore[arg-type]
                    buffer,
                    size,
                    offset,
                    stream,
                    writing,
                    self._count_pool,  # type: ignore[arg-type]
                    buffer_offset,
                )
        return request

    def _check_buffer(self, buffer: Buffer | _HostBuffer) -> None:
        if not isinstance(buffer, Buffer):
            return
        _validate_buffer(buffer, self._device_id, False)

    def _require_context(self) -> Context:
        context = self._context
        if context is None:
            raise RuntimeError("cuFile file has no CUDA context")
        return context

    @staticmethod
    def _export_buffer(buffer: _IOBuffer, *, writing: bool) -> Buffer | _HostBuffer:
        return buffer if isinstance(buffer, Buffer) else _HostBuffer(buffer, writable=not writing)

    def _transfer_sync(self, buffer: _IOBuffer, offset: int, size: int | None, *, writing: bool) -> int:
        self._check_access(writing)
        target = self._export_buffer(buffer, writing=writing)
        return _call_in_context(self._require_context(), self._transfer_sync_in_context, target, offset, size, writing)

    def _transfer_sync_in_context(
        self, buffer: Buffer | _HostBuffer, offset: int, size: int | None, writing: bool
    ) -> int:
        self._check_buffer(buffer)
        offset, size = self._prepare(buffer, offset, size)
        if size == 0:
            return 0
        io = self._cufile.write if writing else self._cufile.read
        count: int = io(self._handle, buffer.handle, size, offset, 0)
        if count < 0:
            raise self._cufile.cuFileError(-count)
        return count

    def readinto(self, buffer: _IOBuffer, *, offset: int = 0, size: int | None = None) -> int:
        """Read into a writable host or device buffer at `offset` and return the actual byte count.

        `size` defaults to the buffer's byte size. The read may be short at EOF.
        """
        return self._transfer_sync(buffer, offset, size, writing=False)

    def write(self, buffer: _IOBuffer, *, offset: int = 0, size: int | None = None) -> int:
        """Write from a host or device buffer at `offset` and return the actual byte count.

        `size` defaults to the buffer's byte size.
        """
        return self._transfer_sync(buffer, offset, size, writing=True)

    def readinto_async(self, buffer: Buffer, *, offset: int = 0, stream: Stream, size: int | None = None) -> _Request:
        """Queue a read into a device or pinned host buffer on `stream` and return its request.

        `size` defaults to the buffer's byte size. Subsequent CUDA work in
        this stream runs after the transfer. Use the request's `result()`
        to check for errors and get the number of valid bytes.
        """
        return self._transfer(buffer, offset, size, writing=False, stream=stream)

    def write_async(self, buffer: Buffer, *, offset: int = 0, stream: Stream, size: int | None = None) -> _Request:
        """Queue a write from a device or pinned host buffer on `stream` and return its request.

        `size` defaults to the buffer's byte size. Use the request's
        `result()` to check for errors and get the number of bytes written.
        """
        return self._transfer(buffer, offset, size, writing=True, stream=stream)

    def read_batch(self, entries: Iterable[_FileEntry]) -> list[int]:
        """Read a batch of `(buffer, offset, size)` entries from this file.

        Pass ``None`` for size to use the buffer's full size.
        Waits for the batch and returns byte counts in input order. See
        :func:`cuda.core.storage.read_batch` for ordering and error semantics.
        """
        from ._batch import _batch

        self._check_access(writing=False)
        return _call_in_context(self._require_context(), _batch, ((self, *entry) for entry in entries), False)

    def write_batch(self, entries: Iterable[_FileEntry]) -> list[int]:
        """Write a batch of `(buffer, offset, size)` entries into this file.

        Pass ``None`` for size to use the buffer's full size.
        Waits for the batch and returns byte counts in input order. See
        :func:`cuda.core.storage.write_batch` for ordering and error semantics.
        """
        from ._batch import _batch

        self._check_access(writing=True)
        return _call_in_context(self._require_context(), _batch, ((self, *entry) for entry in entries), True)

    def iter_chunks(
        self,
        ring: Buffer,
        *,
        block_size: int,
        io_stream: Stream,
        consumer_stream: Stream,
        depth: int = 3,
        offset: int = 0,
        size: int | None = None,
    ) -> _ReadIterator[int]:
        """Read consecutive byte ranges through a caller-owned ring buffer.

        Use as a context manager. Yields `(offset, buffer, nbytes)` in order.
        The ring must hold at least `depth * block_size` bytes of device or
        pinned host memory. The default depth is three. Each yielded view
        is valid until the next advance or exit. Enqueue all uses of it on
        `consumer_stream` before advancing. Keep this file open throughout.

        The omitted size reads to the file size observed on entry. An explicit
        size selects an exact range. A short read inside that range raises.
        """
        from ._iterator import _ReadIterator

        return _ReadIterator.chunks(self, ring, block_size, depth, io_stream, consumer_stream, offset, size)


def _validate_buffer(buffer: Buffer, device_id: int | None, async_io: bool) -> None:
    if buffer.is_closed:
        raise RuntimeError("Buffer has been closed")
    if not (buffer.size or buffer.handle):
        return
    host = buffer.is_host_accessible
    device = buffer.is_device_accessible
    if host and device:
        resource = buffer.memory_resource
        managed = resource.is_managed if resource is not None else buffer.is_managed
        if managed:
            raise ValueError("cuFile I/O requires device or host memory")
    if not (host or device) or (async_io and not device):
        raise ValueError(
            "cuFile I/O requires device or pinned host memory"
            if async_io
            else "cuFile I/O requires device or host memory"
        )
    if not host and device_id is not None and buffer.device_id != device_id:
        raise ValueError("cuFile file and buffer must be on the same CUDA device")
