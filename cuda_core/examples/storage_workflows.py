# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run three cuFile workflows on Linux with a CUDA device and the cuFile runtime."""

import argparse
from contextlib import closing
from ctypes import string_at
from pathlib import Path
from tempfile import TemporaryDirectory

from cuda.core import Buffer, Device, LegacyPinnedMemoryResource, storage

BLOCK_SIZE = 1 << 20
DEPTH = 3


def host_io(device: Device, path: Path) -> None:
    header = b"example header".ljust(4096, b"\0")
    payload = b"example payload".ljust(4096, b"\0")
    with device.open_file(path, "w+b") as file:
        header_written = file.write(header)
        payload_written = file.write(payload, offset=len(header))
        assert header_written == len(header)
        assert payload_written == len(payload)
        metadata = bytearray(len(header))
        header_read = file.readinto(metadata)
        assert header_read == len(header)
        first, second = bytearray(4096), bytearray(4096)
        counts = file.read_batch([(first, 0, None), (second, len(header), None)])
    assert metadata == first == header
    assert second == payload
    assert counts == [len(header), len(payload)]
    print("Read a header and batched two ranges into pageable host memory.")


def read_chunks(device: Device, path: Path) -> None:
    # More than three blocks exercises slot reuse. The last block is partial.
    expected = b"".join(bytes([value]) * BLOCK_SIZE for value in range(5)) + b"tail"
    path.write_bytes(expected)
    with (
        closing(device.create_stream()) as io,
        closing(device.create_stream()) as consumer,
        device.allocate(DEPTH * BLOCK_SIZE, stream=io) as ring,
        LegacyPinnedMemoryResource().allocate(len(expected)) as output,
        device.open_file(path) as file,
    ):
        with file.iter_chunks(ring, block_size=BLOCK_SIZE, io_stream=io, consumer_stream=consumer) as chunks:
            for offset, block, count in chunks:
                # This copy stands in for downstream GPU work on the consumer stream.
                destination = Buffer.from_handle(output.handle + offset, count, owner=output)
                block.copy_to(destination, stream=consumer)
        # Exiting the iterator waits for the copies before CPU access.
        assert string_at(output.handle, output.size) == expected
    print("Read five GPU blocks and a partial block through the three-slot ring.")


def read_files(device: Device, directory: Path) -> None:
    # Some files span slots, and the final chunk of each file can be shorter.
    payloads = [
        b"a" * (2 * BLOCK_SIZE) + b"tail",
        b"",
        b"b" * BLOCK_SIZE + b"c" * 4096,
        b"d" * 8192,
    ]
    paths = [directory / f"shard-{index}.bin" for index in range(len(payloads))]
    for path, payload in zip(paths, payloads):
        path.write_bytes(payload)

    total = sum(map(len, payloads))
    pinned = LegacyPinnedMemoryResource()
    with (
        closing(device.create_stream()) as io,
        closing(device.create_stream()) as consumer,
        pinned.allocate(DEPTH * BLOCK_SIZE) as ring,
        device.allocate(total, stream=consumer) as device_output,
        pinned.allocate(total) as host_output,
    ):
        with storage.iter_files(
            paths, ring, block_size=BLOCK_SIZE, device=device, io_stream=io, consumer_stream=consumer
        ) as shards:
            offset = 0
            for path, file_offset, block, count in shards:
                destination = Buffer.from_handle(device_output.handle + offset, count, owner=device_output)
                block.copy_to(destination, stream=consumer)
                offset += count
                print(f"Queued {path.name} at byte {file_offset} ({count} bytes).")
        device_output.copy_to(host_output, stream=consumer)
        consumer.sync()
        assert string_at(host_output.handle, host_output.size) == b"".join(payloads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--directory", type=Path, help="Parent directory for temporary files on the target filesystem")
    args = parser.parse_args()

    device = Device(args.device)
    device.set_current()
    with TemporaryDirectory(dir=args.directory) as temporary:
        directory = Path(temporary)
        host_io(device, directory / "host.bin")
        read_chunks(device, directory / "chunks.bin")
        read_files(device, directory)


if __name__ == "__main__":
    main()
