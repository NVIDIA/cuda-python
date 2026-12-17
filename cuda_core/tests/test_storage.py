# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import sys
from contextlib import ExitStack, closing
from types import SimpleNamespace

import pytest
from helpers.contexts import current_context_handle, no_current_context

from cuda import bindings
from cuda.bindings import driver
from cuda.core import Buffer, Device, LegacyPinnedMemoryResource, storage
from cuda.core.storage import _file, _iterator, open_file

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason="cuFile requires Linux"),
    pytest.mark.thread_unsafe(reason="mock storage tests patch module-level CUDA bindings"),
]


@pytest.fixture
def file_device():
    device = object.__new__(Device)
    device._device_id = 0
    return device


@pytest.fixture
def fake_cufile(monkeypatch):
    """Use ordinary file descriptors to exercise the positional file contract."""

    class FakeBuffer:
        is_closed = False
        is_device_accessible = True
        is_host_accessible = False
        memory_resource = None
        is_managed = False
        device_id = 0

        def __init__(self, size):
            self.size = size
            self.handle = bytearray(size)

    def read(fd, dst, size, offset, _):
        data = os.pread(fd, size, offset)
        if isinstance(dst, int):
            ctypes.memmove(dst, data, len(data))
        else:
            dst[: len(data)] = data
        return len(data)

    def write(fd, src, size, offset, _):
        data = ctypes.string_at(src, size) if isinstance(src, int) else src[:size]
        return os.pwrite(fd, data, offset)

    class Transfer:
        def submit(self, cufile, fd, buffer, size, offset, stream, writing, count_pool, buffer_offset=0):
            io = cufile.write if writing else cufile.read
            if hasattr(stream, "sync"):
                stream.sync()
            self.count = io(fd, memoryview(buffer.handle)[buffer_offset:], size, offset, 0)

        def complete(self, wait):
            return getattr(self, "count", 0) if wait else None

    def descriptor():
        desc = SimpleNamespace(handle=SimpleNamespace())
        desc.ptr = desc
        return desc

    backend = SimpleNamespace(
        get_version=lambda: 1090,
        Descr=descriptor,
        FileHandleType=SimpleNamespace(OPAQUE_FD=1),
        handle_register=lambda desc: desc.handle.fd,
        handle_deregister=lambda _handle: None,
        read=read,
        write=write,
    )
    monkeypatch.setattr(bindings, "cufile", backend, raising=False)
    monkeypatch.setattr(_file, "Buffer", FakeBuffer)
    monkeypatch.setattr(_file, "_Transfer", Transfer)

    def validate_stream(stream, expected_device=-1, **kwargs):
        if expected_device >= 0 and stream.device_id != expected_device:
            raise ValueError("cuFile file and stream must be on the same CUDA device")

    monkeypatch.setattr(_file, "_validate_stream", validate_stream)
    monkeypatch.setattr(_file, "_file_context", lambda device: device)
    monkeypatch.setattr(_file, "_call_in_context", lambda _context, call, *args: call(*args))
    return backend, FakeBuffer


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_positional_operations_and_close(fake_cufile, file_device, tmp_path):
    _, Buffer = fake_cufile
    path = tmp_path / "data.bin"
    src = Buffer(4)
    src.handle[:] = b"cuda"
    stream = SimpleNamespace(device_id=0, context=file_device)
    with open_file(path, "w+b", device=file_device) as file:
        assert file.write_async(src, stream=stream).result() == 4
        request = file.write_async(src, offset=4, stream=stream, size=2)
        assert not request.is_done
        assert file.size == 6
        dst = Buffer(4)
        assert file.readinto_async(dst, offset=3, stream=stream).result() == 3
        assert dst.handle[:3] == b"acu"
        assert file.readinto_async(dst, offset=9, stream=stream).result() == 0
        with pytest.raises(ValueError, match="buffer size"):
            file.readinto_async(dst, stream=stream, size=5)
        with pytest.raises(TypeError, match="cuda.core.Buffer"):
            file.readinto_async(bytearray(4), stream=stream)
        dst.is_host_accessible = True
        assert file.readinto_async(dst, stream=stream).result() == 4
        dst.is_device_accessible = False
        with pytest.raises(ValueError, match="pinned host memory"):
            file.readinto_async(dst, stream=stream)
    assert request.is_done
    assert request.result() == 2
    assert path.read_bytes() == b"cudacu"


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_positional_sync_io(fake_cufile, file_device, tmp_path):
    _, Buffer = fake_cufile
    path = tmp_path / "data.bin"
    with file_device.open_file(path, "w+b") as file:
        assert file.write(b"cuda") == 4
        assert file.write(memoryview(b"cuda"), offset=4, size=2) == 2
        dst = Buffer(4)
        assert file.readinto(dst, offset=3) == 3
        assert dst.handle[:3] == b"acu"
        host = bytearray(b"----")
        assert file.readinto(memoryview(host), offset=4) == 2
        assert host == b"cu--"
        assert file.readinto(host, offset=9) == 0
        with pytest.raises(BufferError):
            file.readinto(b"immutable")
        with pytest.raises(BufferError):
            file.readinto(memoryview(host)[::2])
    assert path.read_bytes() == b"cudacu"


def test_registration_failure_preserves_existing_file(fake_cufile, file_device, monkeypatch, tmp_path):
    backend, _ = fake_cufile
    path = tmp_path / "data.bin"
    path.write_bytes(b"keep")
    seen = []

    def fail_registration(desc):
        seen.append(desc.handle.fd)
        raise OSError("registration failed")

    monkeypatch.setattr(backend, "handle_register", fail_registration)
    with pytest.raises(OSError, match="registration failed"):
        open_file(path, "wb", device=file_device)
    assert path.read_bytes() == b"keep"
    with pytest.raises(OSError):
        os.fstat(seen[0])


def test_binary_modes(fake_cufile, file_device, tmp_path):
    with pytest.raises(ValueError, match="binary mode"):
        open_file(tmp_path / "data", "r", device=file_device)


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_positional_stream_validation(fake_cufile, file_device, tmp_path):
    _, Buffer = fake_cufile
    path = tmp_path / "data"
    src = Buffer(4)
    with file_device.open_file(path, "w+b") as file:
        with pytest.raises(TypeError, match="stream"):
            file.write_async(src)
        with pytest.raises(ValueError, match="same CUDA device"):
            file.write_async(src, stream=SimpleNamespace(device_id=1))
        with pytest.raises(ValueError, match="same CUDA context"):
            file.write_async(src, stream=SimpleNamespace(device_id=0, context=object()))
        src.device_id = 1
        with pytest.raises(ValueError, match="same CUDA device"):
            file.write(src)


def test_close_waits_after_submission_error(fake_cufile, file_device, monkeypatch, tmp_path):
    backend, Buffer = fake_cufile
    steps = []

    class Transfer:
        def submit(self, *args):
            steps.append("submitted")
            raise RuntimeError("event record failed")

        def complete(self, wait):
            assert wait
            steps.append("completed")
            return 4

    monkeypatch.setattr(_file, "_Transfer", Transfer)
    monkeypatch.setattr(backend, "handle_deregister", lambda _handle: steps.append("deregistered"))
    with (
        open_file(tmp_path / "data", "wb", device=file_device) as file,
        pytest.raises(RuntimeError, match="event record failed"),
    ):
        file.write_async(Buffer(4), offset=0, stream=SimpleNamespace(device_id=0, context=file_device))
    assert steps == ["submitted", "completed", "deregistered"]


@pytest.fixture
def cufile_device(tmp_path):
    from cuda.pathfinder import DynamicLibNotFoundError

    try:
        if driver.cuInit(0)[0] != driver.CUresult.CUDA_SUCCESS:
            pytest.skip("CUDA driver is unavailable")
    except DynamicLibNotFoundError as exc:
        pytest.skip(str(exc))
    cufile = pytest.importorskip("cuda.bindings.cufile")
    try:
        cufile.get_version()
    except DynamicLibNotFoundError as exc:
        pytest.skip(str(exc))

    device = Device()
    device.set_current()
    try:
        with device.open_file(tmp_path / "probe.bin", "w+b"):
            pass
    except cufile.cuFileError as exc:
        if exc.status in (
            cufile.OpError.IO_NOT_SUPPORTED,
            cufile.OpError.PLATFORM_NOT_SUPPORTED,
            cufile.OpError.DRIVER_NOT_INITIALIZED,
        ):
            pytest.skip(str(exc))
        raise
    return device


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_stream_ordered_cufile(tmp_path, cufile_device, init_cuda):
    device = cufile_device
    path = tmp_path / "data.bin"
    other = tmp_path / "other.bin"
    with (
        closing(device.create_stream()) as stream,
        device.open_file(path, "w+b") as file,
        device.allocate(4096, stream=stream) as src,
    ):
        src.fill(ord("a"), stream=stream)
        first = file.write_async(src, stream=stream)
        src.fill(ord("b"), stream=stream)
        second = file.write_async(src, offset=4096, stream=stream)
        assert first.result() == second.result() == 4096

    with closing(device.create_stream()) as stream, device.allocate(8192, stream=stream) as data:
        stream.sync()
        with (
            no_current_context(),
            storage.open_file(path, device=device.device_id) as reader,
            device.open_file(other, "wb") as writer,
        ):
            assert reader.readinto(data) == 8192
            assert writer.write(data) == 8192
            assert reader.readinto(data, offset=8192) == 0
            assert current_context_handle() == 0
    assert other.read_bytes() == b"a" * 4096 + b"b" * 4096


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_cufile_batch_across_files(tmp_path, cufile_device, init_cuda):
    device = cufile_device
    stream = device.create_stream()
    first_path = tmp_path / "first.bin"
    second_path = tmp_path / "second.bin"
    with ExitStack() as stack:
        first = stack.enter_context(device.open_file(first_path, "w+b"))
        second = stack.enter_context(device.open_file(second_path, "w+b"))
        src = stack.enter_context(device.allocate(4096, stream=stream))
        a = stack.enter_context(device.allocate(4096, stream=stream))
        b = stack.enter_context(device.allocate(4096, stream=stream))
        src.fill(ord("x"), stream=stream)
        stream.sync()
        assert storage.write_batch([(first, src, 0, None), (second, src, 4096, None)]) == [4096, 4096]
        assert storage.read_batch([(second, b, 4096, None), (first, a, 0, 0), (first, a, 0, None)]) == [4096, 0, 4096]
        assert first.write_batch([(b, 4096, None), (a, 8192, None)]) == [4096, 4096]
        host = bytearray(4096)
        assert first.read_batch([(a, 8192, None), (host, 4096, None)]) == [4096, 4096]
        assert host == b"x" * 4096
    assert first_path.read_bytes() == b"x" * 12288
    assert second_path.read_bytes() == b"\0" * 4096 + b"x" * 4096


def test_transfer_count_slots_reuse_and_overflow(cufile_device, monkeypatch):
    from cuda.core.storage._transfer import _CountPool, _Transfer

    count_type = ctypes.c_ssize_t
    slot_size = ctypes.sizeof(count_type)
    monkeypatch.setenv("CUDA_PYTHON_CUFILE_PINNED_SLAB_SIZE", str(2 * slot_size))
    pool = _CountPool()
    addresses = []

    def submit_read(_file, _buffer, _size, _offset, _buffer_offset, count, _stream):
        assert count_type.from_address(count).value == 0
        addresses.append(count)
        count_type.from_address(count).value = len(addresses)

    fake = SimpleNamespace(read_async=submit_read, cuFileError=OSError)
    device = cufile_device
    stream = device.create_stream()
    try:
        with device.allocate(4096, stream=stream) as buffer:
            first, second, overflow, reused = (_Transfer() for _ in range(4))
            for transfer in (first, second, overflow):
                transfer.submit(fake, 0, buffer, 4096, 0, stream, False, pool)
            assert addresses[1] == addresses[0] + slot_size
            assert len(set(addresses)) == 3
            assert first.complete(True) == 1
            reused.submit(fake, 0, buffer, 4096, 0, stream, False, pool)
            assert addresses[3] == addresses[0]
            assert second.complete(True) == 2
            assert overflow.complete(True) == 3
            assert reused.complete(True) == 4
    finally:
        stream.close()


@pytest.mark.parametrize("accepted", [False, True])
def test_transfer_count_slot_after_submission_error(cufile_device, monkeypatch, accepted):
    from cuda.core.storage._transfer import _CountPool, _Transfer

    count_type = ctypes.c_ssize_t
    monkeypatch.setenv("CUDA_PYTHON_CUFILE_PINNED_SLAB_SIZE", str(ctypes.sizeof(count_type)))
    pool = _CountPool()
    addresses = []
    error_type = RuntimeError if accepted else OSError

    def submit_read(_file, _buffer, _size, _offset, _buffer_offset, count, _stream):
        addresses.append(count)
        if len(addresses) == 1:
            if accepted:
                count_type.from_address(count).value = 1
            raise error_type("submission failed")
        count_type.from_address(count).value = 2

    fake = SimpleNamespace(read_async=submit_read, cuFileError=OSError)
    device = cufile_device
    stream = device.create_stream()
    try:
        with device.allocate(4096, stream=stream) as buffer:
            first, second = _Transfer(), _Transfer()
            with pytest.raises(error_type, match="submission failed"):
                first.submit(fake, 0, buffer, 4096, 0, stream, False, pool)
            second.submit(fake, 0, buffer, 4096, 0, stream, False, pool)
            assert first.complete(True) == int(accepted)
            assert second.complete(True) == 2
            assert (addresses[0] != addresses[1]) == accepted
    finally:
        stream.close()


def test_batch_path_handles_close_on_validation_error(fake_cufile, file_device, monkeypatch, tmp_path):
    backend, Buffer = fake_cufile
    opened, closed = [], []
    first_path = tmp_path / "first.bin"
    first_path.touch()
    path = tmp_path / "owned.bin"
    path.touch()

    def register(desc):
        opened.append(desc.handle.fd)
        return desc.handle.fd

    monkeypatch.setattr(backend, "handle_register", register)
    monkeypatch.setattr(backend, "handle_deregister", closed.append)
    with file_device.open_file(first_path) as file:
        with pytest.raises(ValueError, match="file byte range"):
            storage.read_batch(
                [(file, Buffer(0), 0, None), (path, Buffer(0), 0, None), (os.fsencode(path), Buffer(0), -1, None)]
            )
        assert len(opened) == 2
        assert closed == opened[1:]
        assert not file.closed
    assert closed == opened[::-1]


def test_cufile_batch_paths_preserve_existing_data(tmp_path, cufile_device):
    device = cufile_device
    stream = device.create_stream()
    existing = tmp_path / "existing.bin"
    missing = tmp_path / "new.bin"
    existing.write_bytes(b"a" * 12288)
    with device.open_file(existing, "rb") as file, device.allocate(4096, stream=stream) as data:
        data.fill(ord("b"), stream=stream)
        stream.sync()
        assert storage.write_batch([(existing, data, 4096, None), (str(missing), data, 0, None)]) == [4096, 4096]
        assert storage.read_batch([(os.fsencode(missing), data, 0, None), (file, data, 0, 0)]) == [4096, 0]
        assert not file.closed
    assert existing.read_bytes() == b"a" * 4096 + b"b" * 4096 + b"a" * 4096
    assert missing.read_bytes() == b"b" * 4096


@pytest.fixture
def ring_streams(fake_cufile, file_device, monkeypatch):
    """Model event dependencies without CUDA or timing assumptions."""
    from collections import deque

    _, Buffer = fake_cufile

    class Stream:
        device_id = 0
        context = file_device

        def __init__(self):
            self.commands = deque()

        def sync(self):
            while self.commands:
                self.commands.popleft()()

        def record(self):
            def done():
                pass

            self.commands.append(done)

            def wait():
                while (command := self.commands.popleft()) is not done:
                    command()

            return SimpleNamespace(wait=wait, close=lambda: None)

        def wait(self, event):
            self.commands.append(event.wait)

    class Owner:
        def __init__(self, buffer):
            self.buffer = buffer

        def view(self, offset, size):
            buffer = Buffer(size)
            buffer.handle = memoryview(self.buffer.handle)[offset : offset + size]
            return buffer

    monkeypatch.setattr(_iterator, "Buffer", Buffer)
    monkeypatch.setattr(_iterator, "_RingOwner", Owner)
    monkeypatch.setattr(_iterator, "_validate_stream", _file._validate_stream)
    monkeypatch.setattr(_iterator, "_file_context", _file._file_context)
    monkeypatch.setattr(_iterator, "_call_in_context", _file._call_in_context)
    return Buffer, Stream(), Stream()


@pytest.mark.agent_authored(model="gpt-6.2-sol")
@pytest.mark.parametrize("depth", [None, 1, 2])
def test_iter_chunks_wraps_and_drains(ring_streams, file_device, tmp_path, depth):
    Buffer, io, consumer = ring_streams
    block_size = 4
    ring = Buffer((3 if depth is None else depth) * block_size)
    path = tmp_path / "data"
    path.write_bytes(b"ignoredabcdefghijklmno")
    options = {} if depth is None else {"depth": depth}
    chunks = []
    with (
        file_device.open_file(path) as file,
        file.iter_chunks(
            ring, block_size=block_size, io_stream=io, consumer_stream=consumer, offset=7, size=15, **options
        ) as iterator,
    ):
        for offset, block, count in iterator:
            if offset == 7 and depth is None:
                assert ring.handle == b"abcdefghijkl"
            assert block.size == count
            consumer.commands.append(lambda offset=offset, block=block: chunks.append((offset, bytes(block.handle))))
    assert chunks == [(7, b"abcd"), (11, b"efgh"), (15, b"ijkl"), (19, b"mno")]


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_iter_files_prefetches_and_drains_on_break(ring_streams, file_device, monkeypatch, tmp_path):
    Buffer, io, consumer = ring_streams
    ring = Buffer(12)
    contents = [b"abcdefghij", b"", b"klmnop", b"q"]
    paths = [tmp_path / str(i) for i in range(len(contents))]
    for path, data in zip(paths, contents):
        path.write_bytes(data)

    opened = {}
    open_file = _iterator._open_file

    def track_open(path, *args, **kwargs):
        file = open_file(path, *args, **kwargs)
        opened[path] = file
        return file

    monkeypatch.setattr(_iterator, "_open_file", track_open)
    consumed = []
    with storage.iter_files(
        iter(paths), ring, block_size=4, device=file_device, io_stream=io, consumer_stream=consumer
    ) as iterator:
        for path, offset, block, count in iterator:
            assert block.size == count
            consumer.commands.append(
                lambda path=path, offset=offset, block=block: consumed.append((path, offset, bytes(block.handle)))
            )
            if path == paths[2]:
                assert opened[paths[0]].closed
                assert opened[paths[1]].closed
                assert not opened[paths[3]].closed
                break
    assert consumed == [
        (paths[0], 0, b"abcd"),
        (paths[0], 4, b"efgh"),
        (paths[0], 8, b"ij"),
        (paths[2], 0, b"klmn"),
    ]
    assert all(file.closed for file in opened.values())

    with storage.iter_files(
        [paths[1]], ring, block_size=4, device=file_device, io_stream=io, consumer_stream=consumer
    ) as iterator:
        assert list(iterator) == []


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_ring_rejects_undersized_inputs_and_short_reads(ring_streams, fake_cufile, file_device, monkeypatch, tmp_path):
    Buffer, io, consumer = ring_streams
    backend, _ = fake_cufile
    path = tmp_path / "data"
    path.write_bytes(b"abcdef")
    streams = {"io_stream": io, "consumer_stream": consumer}
    with file_device.open_file(path) as file:
        with pytest.raises(ValueError, match="depth"):
            file.iter_chunks(Buffer(4), block_size=4, **streams)
        with (
            pytest.raises(ValueError, match="extends past"),
            file.iter_chunks(Buffer(12), block_size=4, size=7, **streams),
        ):
            pass
        with file.iter_chunks(Buffer(12), block_size=4, offset=7, **streams) as chunks:
            assert list(chunks) == []
        read = backend.read
        monkeypatch.setattr(
            backend, "read", lambda fd, dst, size, offset, buf_offset: read(fd, dst, size - 1, offset, buf_offset)
        )
        with (
            pytest.raises(EOFError, match="short cuFile read"),
            file.iter_chunks(Buffer(12), block_size=4, **streams) as chunks,
        ):
            next(chunks)
    with (
        pytest.raises(EOFError, match="short cuFile read"),
        storage.iter_files([path], Buffer(12), block_size=4, device=file_device, **streams) as files,
    ):
        next(files)


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_compat_mode_configuration(fake_cufile, monkeypatch):
    backend, _ = fake_cufile
    settings = {}
    monkeypatch.setattr(backend, "BoolConfigParameter", SimpleNamespace(PROPERTIES_ALLOW_COMPAT_MODE=1), raising=False)
    monkeypatch.setattr(backend, "set_parameter_bool", settings.__setitem__, raising=False)
    storage.configure(allow_compat_mode=False)
    assert settings == {1: False}


@pytest.mark.agent_authored(model="gpt-6.2-sol")
@pytest.mark.parametrize("multiple_files", [False, True], ids=["device-chunks", "pinned-files"])
def test_cufile_ring_reuses_slots_on_gpu(tmp_path, cufile_device, init_cuda, multiple_files):
    device = cufile_device
    block_size = 4096
    pieces = [bytes([i]) * block_size for i in range(1, 6)] + [b"tail"]
    expected = b"".join(pieces)
    pinned = LegacyPinnedMemoryResource()
    with ExitStack() as stack:
        io = stack.enter_context(closing(device.create_stream()))
        consumer = stack.enter_context(closing(device.create_stream()))
        output = stack.enter_context(device.allocate(len(expected), stream=consumer))
        host_output = stack.enter_context(pinned.allocate(len(expected)))
        streams = {"io_stream": io, "consumer_stream": consumer}
        if multiple_files:
            groups = [b"".join(pieces[:4]), b"", b"".join(pieces[4:])]
            paths = [tmp_path / str(i) for i in range(len(groups))]
            for path, data in zip(paths, groups):
                path.write_bytes(data)
            ring = stack.enter_context(pinned.allocate(3 * block_size))
            iterator = storage.iter_files(paths, ring, block_size=block_size, device=device, **streams)
        else:
            path = tmp_path / "chunks.bin"
            path.write_bytes(expected)
            ring = stack.enter_context(device.allocate(3 * block_size, stream=io))
            file = stack.enter_context(device.open_file(path))
            iterator = file.iter_chunks(ring, block_size=block_size, **streams)
        offset = 0
        observed = []
        with iterator as blocks:
            for *key, block, count in blocks:
                observed.append((*key, count))
                destination = Buffer.from_handle(output.handle + offset, count, owner=output)
                block.copy_to(destination, stream=consumer)
                offset += count
        if multiple_files:
            assert observed == [
                (paths[0], 0, block_size),
                (paths[0], block_size, block_size),
                (paths[0], 2 * block_size, block_size),
                (paths[0], 3 * block_size, block_size),
                (paths[2], 0, block_size),
                (paths[2], block_size, len(pieces[-1])),
            ]
        assert offset == len(expected)
        output.copy_to(host_output, stream=consumer)
        consumer.sync()
        assert ctypes.string_at(host_output.handle, host_output.size) == expected


@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_batch_holds_host_buffer_exports(fake_cufile, file_device, monkeypatch, tmp_path):
    from importlib import import_module

    backend, _ = fake_cufile
    cufile = import_module("cuda.bindings.cufile")
    batch = SimpleNamespace()
    source = b"abcd"
    target = bytearray(len(source))
    path = tmp_path / "data"

    def make_params(count):
        batch.params = cufile.IOParams(count)
        return batch.params

    def make_events(count):
        batch.events = cufile.IOEvents(count)
        return batch.events

    def scalar(value):
        return int(value.item()) if hasattr(value, "item") else int(value)

    def submit(_handle, count, _params, _flags):
        for index in range(count):
            request = batch.params[index]
            args = request.u.batch
            if request.opcode == cufile.Opcode.READ:
                with pytest.raises(BufferError):
                    target.extend(b"x")
                operation = backend.read
            else:
                operation = backend.write
            event = batch.events[index]
            event.status = cufile.Status.COMPLETE
            event.cookie = request.cookie
            event.ret = operation(
                request.fh,
                scalar(args.dev_ptr_base),
                scalar(args.size_),
                scalar(args.file_offset),
                scalar(args.dev_ptr_offset),
            )

    monkeypatch.setattr(backend, "IOParams", make_params, raising=False)
    monkeypatch.setattr(backend, "IOEvents", make_events, raising=False)
    for name in ("Opcode", "BatchMode", "Status"):
        monkeypatch.setattr(backend, name, getattr(cufile, name), raising=False)
    monkeypatch.setattr(backend, "batch_io_set_up", lambda _count: 1, raising=False)
    monkeypatch.setattr(backend, "batch_io_submit", submit, raising=False)
    monkeypatch.setattr(backend, "batch_io_get_status", lambda *_args: None, raising=False)
    monkeypatch.setattr(backend, "batch_io_destroy", lambda _handle: None, raising=False)

    with file_device.open_file(path, "w+b") as file:
        assert file.write_batch([(source, 0, None)]) == [4]
        assert file.read_batch([(target, 0, None)]) == [4]
    assert target == source
    target.extend(b"x")
    assert target == b"abcdx"
