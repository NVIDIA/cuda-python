# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import operator
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from types import TracebackType
from typing import Generic, TypeVarTuple

from cuda.core import Device, Stream
from cuda.core._context import Context
from cuda.core._memory._buffer import Buffer

from ._file import _MAX_OFFSET, _File, _open_file, _Path, _Request, _resolve_device, _validate_buffer
from ._transfer import _call_in_context, _CountPool, _file_context, _RingOwner, _validate_stream

_Key = TypeVarTuple("_Key")
_ReadRanges = Iterator[tuple[tuple[*_Key], _File, int, int, bool]]


def iter_files(
    paths: Iterable[_Path],
    ring: Buffer,
    *,
    block_size: int,
    device: Device | int,
    io_stream: Stream,
    consumer_stream: Stream,
    depth: int = 3,
    direct: bool = False,
) -> _ReadIterator[_Path, int]:
    """Prefetch consecutive chunks from files through a caller-owned ring.

    Use as a context manager. Yields `(path, offset, buffer, nbytes)` in
    input-file and byte-offset order. Offsets start at zero for each file.
    Each chunk uses up to `block_size` bytes and empty files yield nothing.
    The ring must hold at least `depth * block_size` bytes of device or
    pinned host memory. The default depth is three. Enqueue all work using
    the borrowed view on `consumer_stream` before advancing. Keep the ring
    and both streams open until the iterator exits.
    """
    device = _resolve_device(device)
    context = _file_context(device)
    block_size = operator.index(block_size)
    pool = _CountPool()
    opened: set[_File] = set()

    def ranges() -> Iterator[tuple[tuple[_Path, int], _File, int, int, bool]]:
        for path in paths:
            file = _open_file(
                path, "rb", direct=direct, truncate=False, device_id=device.device_id, context=context, count_pool=pool
            )
            opened.add(file)
            file_size = file.size
            if not file_size:
                file.close()
                opened.remove(file)
            for offset, size in _blocks(0, file_size, block_size):
                yield (path, offset), file, offset, size, offset + size == file_size

    return _ReadIterator(
        ranges, ring, block_size, depth, io_stream, consumer_stream, context, device.device_id, opened=opened
    )


def _blocks(start: int, stop: int, block_size: int) -> Iterator[tuple[int, int]]:
    return ((offset, min(block_size, stop - offset)) for offset in range(start, stop, block_size))


@dataclass(slots=True)
class _PendingRead(Generic[*_Key]):
    key: tuple[*_Key]
    file_to_close: _File | None
    slot: int
    size: int
    request: _Request


class _ReadIterator(Iterator[tuple[*_Key, Buffer, int]]):
    """Context-managed stream-ordered iterator over a caller-owned ring."""

    def __init__(
        self,
        ranges: Callable[[], _ReadRanges[*_Key]],
        ring: Buffer,
        block_size: int,
        depth: int,
        io_stream: Stream,
        consumer_stream: Stream,
        context: Context,
        device_id: int | None,
        *,
        opened: set[_File] | None = None,
    ):
        if not isinstance(ring, Buffer):
            raise TypeError("the cuFile ring must be a cuda.core.Buffer")
        self._block_size = operator.index(block_size)
        self._depth = operator.index(depth)
        if self._block_size <= 0 or self._depth <= 0:
            raise ValueError("block_size and depth must be positive")
        if ring.size < self._block_size * self._depth:
            raise ValueError("the ring must hold at least depth * block_size bytes")
        self._make_ranges = ranges
        self._ring = ring
        self._io = io_stream
        self._consumer = consumer_stream
        self._context = context
        self._device_id = device_id
        self._opened = set() if opened is None else opened
        self._pending: deque[_PendingRead[*_Key]] = deque()
        self._owner: _RingOwner | None = None
        self._items: Iterator[tuple[*_Key, Buffer, int]] | None = None
        self._submitting = False
        self._yielded = False
        self._closed = False

    @staticmethod
    def chunks(
        file: _File,
        ring: Buffer,
        block_size: int,
        depth: int,
        io_stream: Stream,
        consumer_stream: Stream,
        offset: int,
        size: int | None,
    ) -> _ReadIterator[int]:
        file._check_access(writing=False)
        offset = operator.index(offset)
        if not 0 <= offset <= _MAX_OFFSET:
            raise ValueError("invalid file offset")
        if size is not None:
            size = operator.index(size)
            if not 0 <= size <= _MAX_OFFSET - offset:
                raise ValueError("invalid read size for the file offset")

        step = operator.index(block_size)

        def ranges() -> Iterator[tuple[tuple[int], _File, int, int, bool]]:
            available = max(0, file.size - offset)
            length = available if size is None else size
            if length > available:
                raise ValueError("the requested range extends past the file size")
            return (((start,), file, start, count, False) for start, count in _blocks(offset, offset + length, step))

        return _ReadIterator(
            ranges, ring, step, depth, io_stream, consumer_stream, file._require_context(), file._device_id
        )

    def __enter__(self) -> _ReadIterator[*_Key]:
        if self._closed or self._items is not None:
            raise ValueError("this cuFile iterator can only be entered once")
        for stream in (self._io, self._consumer):
            _validate_stream(stream, -1 if self._device_id is None else self._device_id, check_capture=True)
            if stream.context != self._context:
                raise ValueError("cuFile files and streams must use the same CUDA context")
        _call_in_context(self._context, _validate_buffer, self._ring, self._device_id, True)
        ranges = self._make_ranges()
        self._owner = _RingOwner(self._ring)
        self._items = self._iterate(ranges, self._owner)
        return self

    def __next__(self) -> tuple[*_Key, Buffer, int]:
        if self._closed:
            raise StopIteration
        if self._items is None:
            raise ValueError("use the cuFile iterator as a context manager")
        return next(self._items)

    def _schedule(self, ranges: _ReadRanges[*_Key], slot: int, *, reuse: bool = False) -> bool:
        try:
            key, file, offset, size, close_file = next(ranges)
        except StopIteration:
            return False
        if reuse:
            with closing(self._consumer.record()) as consumed:
                self._io.wait(consumed)
        self._submitting = True
        request = file._transfer(
            self._ring, offset, size, writing=False, stream=self._io, buffer_offset=slot * self._block_size
        )
        self._pending.append(_PendingRead(key, file if close_file else None, slot, size, request))
        self._submitting = False
        return True

    def _iterate(self, ranges: _ReadRanges[*_Key], owner: _RingOwner) -> Iterator[tuple[*_Key, Buffer, int]]:
        exhausted = False
        for slot in range(self._depth):
            if not self._schedule(ranges, slot):
                exhausted = True
                break
        while self._pending:
            pending = self._pending[0]
            count = pending.request.result()
            if count != pending.size:
                raise EOFError(f"short cuFile read for {pending.key!r}: expected {pending.size} bytes, got {count}")
            if pending.file_to_close is not None:
                pending.file_to_close.close()
                self._opened.remove(pending.file_to_close)
            self._pending.popleft()
            view = owner.view(pending.slot * self._block_size, count)
            self._yielded = True
            yield (*pending.key, view, count)
            if not exhausted:
                exhausted = not self._schedule(ranges, pending.slot, reuse=True)

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            self.close()
        except Exception as cleanup:
            if exc is None:
                raise
            exc.add_note(f"closing the cuFile iterator failed: {cleanup}")

    def close(self) -> None:
        """Drain outstanding reads, wait for consumer work, and release borrowed resources."""
        if self._closed:
            return
        self._closed = True
        failures = []

        def finish(operation):
            try:
                operation()
            except BaseException as error:
                # Drain the rest even if a wait is interrupted. Re-raise below.
                failures.append(error)
                return False
            return True

        owner = self._owner
        consumer_finished = not self._yielded or finish(self._consumer.sync)
        # A submission may have queued work before raising or entering the deque.
        submission_finished = not self._submitting or finish(self._io.sync)
        if owner is not None and not (consumer_finished and submission_finished):
            owner.abandon()
        while self._pending:
            finish(self._pending.popleft().request.result)
        while self._opened:
            finish(self._opened.pop().close)
        self._items = None
        self._owner = None
        del self._make_ranges
        if failures:
            error, *others = failures
            for other in others:
                error.add_note(str(other))
            raise error
