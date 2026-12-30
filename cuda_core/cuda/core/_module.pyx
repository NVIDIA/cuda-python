# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

cimport cython
from libc.stddef cimport size_t
from libcpp.mutex cimport py_safe_call_once
from libcpp.vector cimport vector

from collections import namedtuple
from os import fsencode, fspath, PathLike
import warnings

from cuda.core._device import Device
from cuda.core._launch_config cimport LaunchConfig
from cuda.core._launch_config import LaunchConfig
from cuda.core._stream cimport Stream, Stream_accept
from cuda.core._program import ObjectCodeFormatType
from cuda.core._rt cimport (
    LibraryHandle,
    KernelHandle,
    create_library_handle_from_file,
    create_library_handle_from_data,
    create_kernel_handle,
    create_kernel_handle_ref,
    get_kernel_library,
    get_last_error,
    as_cu,
    as_py,
    as_intptr,
)
from cuda.core._stream import Stream
from cuda.core._utils.clear_error_support import (
    assert_type_str_or_bytes_like,
    raise_code_path_meant_to_be_unreachable,
)
from cuda.core._utils.cuda_utils cimport HANDLE_RETURN
from cuda.core._utils.version cimport cy_driver_version
from cuda.core._utils.cuda_utils import driver
from cuda.bindings cimport cydriver

__all__ = ["Kernel", "ObjectCode"]


cdef class KernelAttributes:
    """Read-only view of a kernel's per-device attributes.

    The default view returned by :attr:`Kernel.attributes` is bound to
    the current device, resolved at attribute-access time. Use
    ``kernel.attributes[device]`` to obtain a view bound to a specific
    device (an :class:`int` device ordinal or :class:`Device`). Per-device
    views share the underlying cache so a value queried through one view
    is visible through the others.
    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("KernelAttributes cannot be instantiated directly. Please use Kernel APIs.")

    @staticmethod
    cdef KernelAttributes _init(KernelHandle h_kernel):
        cdef KernelAttributes self = KernelAttributes.__new__(KernelAttributes)
        self._h_kernel = h_kernel
        self._device_id = -1
        self._cache = {}
        return self

    cdef KernelAttributes _view_for_device(self, int device_id):
        cdef KernelAttributes view = KernelAttributes.__new__(KernelAttributes)
        view._h_kernel = self._h_kernel
        view._device_id = device_id
        view._cache = self._cache
        return view

    cdef inline int _effective_device_id(self) except? -1:
        if self._device_id >= 0:
            return self._device_id
        return Device().device_id

    cdef int _get_cached_attribute(self, int device_id, cydriver.CUfunction_attribute attribute) except? -1:
        """Helper function to get a cached attribute or fetch and cache it if not present."""
        cdef tuple cache_key = (device_id, <int>attribute)
        cached = self._cache.get(cache_key, cache_key)
        if cached is not cache_key:
            return cached
        cdef int result
        with nogil:
            HANDLE_RETURN(cydriver.cuKernelGetAttribute(&result, attribute, as_cu(self._h_kernel), device_id))
        self._cache[cache_key] = result  # setdefault not needed for ints
        return result

    def __getitem__(self, device: Device | int) -> KernelAttributes:
        """Return a view of these attributes bound to a specific device.

        Parameters
        ----------
        device : Device or int
            The device whose attributes to query. Accepts a :class:`Device`
            or a device ordinal (:class:`int`).

        Returns
        -------
        KernelAttributes
            A view bound to ``device`` that shares the underlying cache
            with this view.
        """
        return self._view_for_device(Device(device).device_id)

    @property
    def max_threads_per_block(self) -> int:
        """int : The maximum number of threads per block.
        This attribute is read-only."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        )

    @property
    def shared_size_bytes(self) -> int:
        """int : The size in bytes of statically-allocated shared memory required by this function.
        This attribute is read-only."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
        )

    @property
    def const_size_bytes(self) -> int:
        """int : The size in bytes of user-allocated constant memory required by this function.
        This attribute is read-only."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES
        )

    @property
    def local_size_bytes(self) -> int:
        """int : The size in bytes of local memory used by each thread of this function.
        This attribute is read-only."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        )

    @property
    def num_regs(self) -> int:
        """int : The number of registers used by each thread of this function.
        This attribute is read-only."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_NUM_REGS
        )

    @property
    def virtual_arch(self) -> int:
        """int : The virtual architecture the function's PTX was generated for.

        This is the compute capability ``10 * major + minor`` of the
        ``.target`` directive in the PTX, that is, the ``compute_XX`` of
        ``-arch=compute_XX`` (for example, ``86`` for ``.target sm_86``).
        It is *not* the PTX ISA version given by the ``.version`` directive,
        which the CUDA driver does not expose.
        This attribute is read-only.

        .. versionadded:: 1.4.0
        """
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_PTX_VERSION
        )

    @property
    def binary_arch(self) -> int:
        """int : The architecture of the binary code (SASS) loaded for the function.

        This is the compute capability ``10 * major + minor`` of the SASS that
        the driver loaded for the queried device, for example ``89`` when PTX is
        JIT-compiled for an ``sm_89`` device.
        This attribute is read-only.

        .. versionadded:: 1.4.0
        """
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_BINARY_VERSION
        )

    @property
    def ptx_version(self) -> int:
        """int : Deprecated alias of :attr:`virtual_arch`.

        Despite its name, this is not the PTX ISA version (``.version``)
        but the virtual architecture (``.target``) of the PTX.
        This attribute is read-only.

        .. deprecated:: 1.4.0
            Use :attr:`virtual_arch` instead. ``ptx_version`` will be removed
            in ``cuda.core`` 2.0.0.
        """
        warnings.warn(
            "KernelAttributes.ptx_version is deprecated and will be removed in "
            "cuda.core 2.0.0; use KernelAttributes.virtual_arch instead.",
            DeprecationWarning,
            # A Cython property getter has no Python frame of its own, so
            # stacklevel=1 already points at the caller's line.
            stacklevel=1,
        )
        return self.virtual_arch

    @property
    def binary_version(self) -> int:
        """int : Deprecated alias of :attr:`binary_arch`.

        This attribute is read-only.

        .. deprecated:: 1.4.0
            Use :attr:`binary_arch` instead. ``binary_version`` will be removed
            in ``cuda.core`` 2.0.0.
        """
        warnings.warn(
            "KernelAttributes.binary_version is deprecated and will be removed in "
            "cuda.core 2.0.0; use KernelAttributes.binary_arch instead.",
            DeprecationWarning,
            stacklevel=1,
        )
        return self.binary_arch

    @property
    def cache_mode_ca(self) -> bool:
        """bool : Whether the function has been compiled with user specified option "-Xptxas --dlcm=ca" set.
        This attribute is read-only."""
        return bool(
            self._get_cached_attribute(
                self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_CACHE_MODE_CA
            )
        )

    @property
    def max_dynamic_shared_size_bytes(self) -> int:
        """int : The maximum size in bytes of dynamically-allocated shared memory that can be used
        by this function."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        )

    @property
    def preferred_shared_memory_carveout(self) -> int:
        """int : The shared memory carveout preference, in percent of the total shared memory."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
        )

    @property
    def cluster_size_must_be_set(self) -> bool:
        """bool : The kernel must launch with a valid cluster size specified.
        This attribute is read-only."""
        return bool(
            self._get_cached_attribute(
                self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET
            )
        )

    @property
    def required_cluster_width(self) -> int:
        """int : The required cluster width in blocks."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
        )

    @property
    def required_cluster_height(self) -> int:
        """int : The required cluster height in blocks."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
        )

    @property
    def required_cluster_depth(self) -> int:
        """int : The required cluster depth in blocks."""
        return self._get_cached_attribute(
            self._effective_device_id(), cydriver.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
        )

    @property
    def non_portable_cluster_size_allowed(self) -> bool:
        """bool : Whether the function can be launched with non-portable cluster size."""
        return bool(
            self._get_cached_attribute(
                self._effective_device_id(),
                cydriver.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            )
        )

    @property
    def cluster_scheduling_policy_preference(self) -> int:
        """int : The block scheduling policy of a function."""
        return self._get_cached_attribute(
            self._effective_device_id(),
            cydriver.CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
        )

    @property
    def device_node_update_supported(self) -> bool:
        """bool : Whether this kernel can be the target of device-side graph node updates.

        Requires CUDA 13 build and CUDA driver 13.3+.
        This attribute is read-only.
        """
        IF CUDA_CORE_BUILD_MAJOR >= 13:
            if cy_driver_version() < (13, 3, 0):
                raise NotImplementedError("Device node update queries require CUDA driver 13.3 or newer")
            return bool(self._get_cached_attribute(
                self._effective_device_id(),
                cydriver.CU_FUNC_ATTRIBUTE_DEVICE_NODE_UPDATE_SUPPORTED,
            ))
        ELSE:
            raise NotImplementedError("Device node update queries require CUDA driver 13.3 or newer")


MaxPotentialBlockSizeOccupancyResult = namedtuple(
    "MaxPotentialBlockSizeOccupancyResult", ("min_grid_size", "max_block_size")
)


cdef class KernelOccupancy:
    """This class offers methods to query occupancy metrics that help determine optimal
    launch parameters such as block size, grid size, and shared memory usage.
    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("KernelOccupancy cannot be instantiated directly. Please use Kernel APIs.")

    @staticmethod
    cdef KernelOccupancy _init(KernelHandle h_kernel):
        cdef KernelOccupancy self = KernelOccupancy.__new__(KernelOccupancy)
        self._h_kernel = h_kernel
        return self

    def max_active_blocks_per_multiprocessor(self, block_size: int, dynamic_shared_memory_size: int) -> int:
        """Occupancy of the kernel.

        Returns the maximum number of active blocks per multiprocessor for this kernel.

        Parameters
        ----------
            block_size: int
                Block size parameter used to launch this kernel.
            dynamic_shared_memory_size: int
                The amount of dynamic shared memory in bytes needed by block.
                Use `0` if block does not need shared memory.

        Returns
        -------
        int
            The maximum number of active blocks per multiprocessor.

        Note
        ----
            The fraction of the product of maximum number of active blocks per multiprocessor
            and the block size to the maximum number of threads per multiprocessor is known as
            theoretical multiprocessor utilization (occupancy).

        """
        cdef int num_blocks
        cdef int c_block_size = block_size
        cdef size_t c_shmem_size = dynamic_shared_memory_size
        cdef cydriver.CUfunction func = <cydriver.CUfunction>as_cu(self._h_kernel)
        with nogil:
            HANDLE_RETURN(cydriver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &num_blocks, func, c_block_size, c_shmem_size
            ))
        return num_blocks

    def max_potential_block_size(
        self, dynamic_shared_memory_needed: int | driver.CUoccupancyB2DSize, block_size_limit: int
    ) -> MaxPotentialBlockSizeOccupancyResult:
        """MaxPotentialBlockSizeOccupancyResult: Suggested launch configuration for reasonable occupancy.

        Returns the minimum grid size needed to achieve the maximum occupancy and
        the maximum block size that can achieve the maximum occupancy.

        Parameters
        ----------
            dynamic_shared_memory_needed: int | driver.CUoccupancyB2DSize
                The amount of dynamic shared memory in bytes needed by block.
                Use `0` if block does not need shared memory. Use C-callable
                represented by :obj:`~driver.CUoccupancyB2DSize` to encode
                amount of needed dynamic shared memory which varies depending
                on tne block size.
            block_size_limit: int
                Known upper limit on the kernel block size. Use `0` to indicate
                the maximum block size permitted by the device / kernel instead

        Returns
        -------
        :obj:`~MaxPotentialBlockSizeOccupancyResult`
            An object with `min_grid_size` and `max_block_size` attributes encoding
            the suggested launch configuration.

        Note
        ----
            Please be advised that use of C-callable that requires Python Global
            Interpreter Lock may lead to deadlocks.

        """
        cdef int min_grid_size, max_block_size
        cdef cydriver.CUfunction func = <cydriver.CUfunction>as_cu(self._h_kernel)
        cdef cydriver.CUoccupancyB2DSize callback
        cdef size_t c_shmem_size
        cdef int c_block_size_limit = block_size_limit
        if isinstance(dynamic_shared_memory_needed, int):
            c_shmem_size = dynamic_shared_memory_needed
            with nogil:
                HANDLE_RETURN(cydriver.cuOccupancyMaxPotentialBlockSize(
                    &min_grid_size, &max_block_size, func, NULL, c_shmem_size, c_block_size_limit
                ))
        elif isinstance(dynamic_shared_memory_needed, driver.CUoccupancyB2DSize):
            # Callback may require GIL, so don't use nogil here
            callback = <cydriver.CUoccupancyB2DSize><size_t>dynamic_shared_memory_needed.getPtr()
            HANDLE_RETURN(cydriver.cuOccupancyMaxPotentialBlockSize(
                &min_grid_size, &max_block_size, func, callback, 0, c_block_size_limit
            ))
        else:
            raise TypeError(
                "dynamic_shared_memory_needed expected to have type int, or CUoccupancyB2DSize, "
                f"got {type(dynamic_shared_memory_needed)}"
            )
        return MaxPotentialBlockSizeOccupancyResult(min_grid_size=min_grid_size, max_block_size=max_block_size)

    def available_dynamic_shared_memory_per_block(self, num_blocks_per_multiprocessor: int, block_size: int) -> int:
        """Dynamic shared memory available per block for given launch configuration.

        The amount of dynamic shared memory per block, in bytes, for given kernel launch configuration.

        Parameters
        ----------
            num_blocks_per_multiprocessor: int
                Number of blocks to be concurrently executing on a multiprocessor.
            block_size: int
                Block size parameter used to launch this kernel.

        Returns
        -------
        int
            Dynamic shared memory available per block for given launch configuration.
        """
        cdef size_t dynamic_smem_size
        cdef int c_num_blocks = num_blocks_per_multiprocessor
        cdef int c_block_size = block_size
        cdef cydriver.CUfunction func = <cydriver.CUfunction>as_cu(self._h_kernel)
        with nogil:
            HANDLE_RETURN(cydriver.cuOccupancyAvailableDynamicSMemPerBlock(
                &dynamic_smem_size, func, c_num_blocks, c_block_size
            ))
        return dynamic_smem_size

    def max_potential_cluster_size(self, LaunchConfig config not None: LaunchConfig, *, Stream stream not None: Stream) -> int:
        """Maximum potential cluster size.

        The maximum potential cluster size for this kernel and given launch configuration.

        Parameters
        ----------
            config: :obj:`~_launch_config.LaunchConfig`
                Kernel launch configuration. Cluster dimensions in the configuration are ignored.
            stream: :obj:`~Stream`
                Keyword-only. The stream on which this kernel is to be launched.
                Must be passed explicitly; pass ``device.default_stream`` to
                use the default stream.

        Returns
        -------
        int
            The maximum cluster size that can be launched for this kernel and launch configuration.
        """
        cdef vector[cydriver.CUlaunchAttribute] attrs
        cdef cydriver.CUlaunchConfig drv_cfg = config._to_native_launch_config(attrs)
        cdef Stream s = Stream_accept(stream)
        drv_cfg.hStream = as_cu(s._h_stream)
        cdef int cluster_size
        cdef cydriver.CUfunction func = <cydriver.CUfunction>as_cu(self._h_kernel)
        with nogil:
            HANDLE_RETURN(cydriver.cuOccupancyMaxPotentialClusterSize(&cluster_size, func, &drv_cfg))
        return cluster_size

    def max_active_clusters(self, LaunchConfig config not None: LaunchConfig, *, Stream stream not None: Stream) -> int:
        """Maximum number of active clusters on the target device.

        The maximum number of clusters that could concurrently execute on the target device.

        Parameters
        ----------
            config: :obj:`~_launch_config.LaunchConfig`
                Kernel launch configuration.
            stream: :obj:`~Stream`
                Keyword-only. The stream on which this kernel is to be launched.
                Must be passed explicitly; pass ``device.default_stream`` to
                use the default stream.

        Returns
        -------
        int
            The maximum number of clusters that could co-exist on the target device.
        """
        cdef vector[cydriver.CUlaunchAttribute] attrs
        cdef cydriver.CUlaunchConfig drv_cfg = config._to_native_launch_config(attrs)
        cdef Stream s = Stream_accept(stream)
        drv_cfg.hStream = as_cu(s._h_stream)
        cdef int num_clusters
        cdef cydriver.CUfunction func = <cydriver.CUfunction>as_cu(self._h_kernel)
        with nogil:
            HANDLE_RETURN(cydriver.cuOccupancyMaxActiveClusters(&num_clusters, func, &drv_cfg))
        return num_clusters


ParamInfo = namedtuple("ParamInfo", ["offset", "size"])


cdef class Kernel:
    """Represent a compiled kernel that had been loaded onto the device.

    Kernel instances can execution when passed directly into the
    :func:`~launch` function.

    Directly creating a :obj:`~_module.Kernel` is not supported, and they
    should instead be created through a :obj:`~_module.ObjectCode` object.

    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("Kernel objects cannot be instantiated directly. Please use ObjectCode APIs.")

    @staticmethod
    cdef Kernel _from_handle(KernelHandle h_kernel):
        cdef Kernel ker = Kernel.__new__(Kernel)
        ker._h_kernel = h_kernel
        ker._attributes = None
        ker._occupancy = None
        return ker

    @property
    @cython.critical_section
    def attributes(self) -> KernelAttributes:
        """Get the read-only attributes of this kernel."""
        cdef KernelAttributes attributes
        if self._attributes is None:
            attributes = KernelAttributes._init(self._h_kernel)
            if self._attributes is None:
                self._attributes = attributes
        return self._attributes

    cdef tuple _get_arguments_info(self, bint param_info=False):
        if cy_driver_version() < (12, 4, 0):
            raise NotImplementedError(
                "Driver version 12.4 or newer is required for this function. "
                f"Using driver version {'.'.join(map(str, cy_driver_version()))}"
            )
        cdef size_t arg_pos = 0
        cdef list param_info_data = []
        cdef cydriver.CUkernel cu_kernel = as_cu(self._h_kernel)
        cdef size_t param_offset, param_size
        cdef cydriver.CUresult err
        while True:
            with nogil:
                err = cydriver.cuKernelGetParamInfo(cu_kernel, arg_pos, &param_offset, &param_size)
            if err != cydriver.CUDA_SUCCESS:
                break
            if param_info:
                param_info_data.append(ParamInfo(offset=param_offset, size=param_size))
            arg_pos = arg_pos + 1
        if err != cydriver.CUDA_ERROR_INVALID_VALUE:
            HANDLE_RETURN(err)
        return arg_pos, param_info_data

    @property
    def num_arguments(self) -> int:
        """int : The number of arguments of this function"""
        num_args, _ = self._get_arguments_info()
        return num_args

    @property
    def arguments_info(self) -> list[ParamInfo]:
        """list[ParamInfo]: (offset, size) for each argument of this function"""
        _, param_info = self._get_arguments_info(param_info=True)
        return param_info

    @property
    @cython.critical_section
    def occupancy(self) -> KernelOccupancy:
        """Get the occupancy information for launching this kernel."""
        cdef KernelOccupancy occupancy
        if self._occupancy is None:
            occupancy = KernelOccupancy._init(self._h_kernel)
            if self._occupancy is None:
                self._occupancy = occupancy
        return self._occupancy

    @property
    def handle(self) -> object:
        """Return the underlying kernel handle object.

        .. caution::

            This handle is a Python object. To get the memory address of the underlying C
            handle, call ``int(Kernel.handle)``.
        """
        return as_py(self._h_kernel)

    @property
    def _handle(self) -> object:
        return self.handle

    @staticmethod
    def from_handle(handle, ObjectCode mod: ObjectCode | None = None) -> Kernel:
        """Creates a new :obj:`Kernel` object from a kernel handle.

        Parameters
        ----------
        handle : int
            Kernel handle representing the address of a foreign
            kernel object (CUkernel).
        mod : :obj:`ObjectCode`, optional
            The ObjectCode object associated with this kernel. Provides
            library lifetime for foreign kernels not created by
            cuda.core.
        """

        if not isinstance(handle, int):
            raise TypeError(f"handle must be an integer, got {type(handle).__name__}")

        cdef cydriver.CUkernel cu_kernel = <cydriver.CUkernel><void*><size_t>handle
        cdef KernelHandle h_kernel = create_kernel_handle_ref(cu_kernel)
        if not h_kernel:
            HANDLE_RETURN(get_last_error())

        cdef LibraryHandle h_existing_lib = get_kernel_library(h_kernel)
        cdef LibraryHandle h_caller_lib

        if mod is not None:
            h_caller_lib = mod._h_library
            if h_existing_lib and h_caller_lib:
                if as_cu(h_existing_lib) != as_cu(h_caller_lib):
                    warnings.warn(
                        "The library from the provided ObjectCode does not match "
                        "the library associated with this kernel.",
                        stacklevel=2,
                    )

        cdef Kernel k = Kernel._from_handle(h_kernel)
        if mod is not None and not h_existing_lib:
            k._keepalive = mod
        return k

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Kernel):
            return NotImplemented
        return as_intptr(self._h_kernel) == as_intptr((<Kernel>other)._h_kernel)

    def __hash__(self) -> int:
        return hash(as_intptr(self._h_kernel))

    def __repr__(self) -> str:
        return f"<Kernel handle={as_intptr(self._h_kernel):#x}>"


CodeTypeT = bytes | bytearray | str

cdef tuple _supported_code_type = tuple(ObjectCodeFormatType.__members__.values())


cdef void _lazy_load_module_once(void *self_v) except *:
    # Call-once helper for the lazy module loading, we want to avoid unloading
    # a module in case of threads racing, so use `call_once`.
    cdef ObjectCode self = <ObjectCode>self_v
    cdef LibraryHandle h_library
    cdef bytes path_bytes
    module = self._module
    if isinstance(module, str):
        path_bytes = module.encode()
        h_library = create_library_handle_from_file(<const char*>path_bytes)
    elif isinstance(module, (bytes, bytearray)):
        h_library = create_library_handle_from_data(<const void*><char*>module)
    elif isinstance(module, PathLike):
        path_bytes = fsencode(module)
        h_library = create_library_handle_from_file(<const char*>path_bytes)
    else:
        assert_type_str_or_bytes_like(module)
        raise_code_path_meant_to_be_unreachable()
        return
    if not h_library:
        HANDLE_RETURN(get_last_error())
    self._h_library = h_library


cdef class ObjectCode:
    """Represent a compiled program to be loaded onto the device.

    This object provides a unified interface for different types of
    compiled programs that will be loaded onto the device.

    Note
    ----
    This class has no default constructor. If you already have a cubin that you would
    like to load, use the :meth:`from_cubin` alternative constructor. Constructing directly
    from all other possible code types should be avoided in favor of compilation through
    :class:`~cuda.core.Program`
    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(
            "ObjectCode objects cannot be instantiated directly. "
            "Please use ObjectCode APIs (from_cubin, from_ptx) or Program APIs (compile)."
        )

    @classmethod
    def _init(cls, module, code_type, *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        if code_type not in _supported_code_type:
            raise ValueError(f"{code_type=} is not supported")
        cdef ObjectCode self = ObjectCode.__new__(ObjectCode)

        # _h_library is assigned during _lazy_load_module
        self._h_library = LibraryHandle()  # Empty handle

        self._code_type = str(code_type)

        if isinstance(module, (str, bytes, bytearray)):
            self._module = module
        elif isinstance(module, PathLike):
            self._module = fspath(module)
        else:
            self._module = module
        self._sym_map = {} if symbol_mapping is None else symbol_mapping
        self._name = name if name else ""

        return self

    @staticmethod
    def _reduce_helper(module, code_type, name, symbol_mapping):
        return ObjectCode._init(module, code_type, name=name if name else "", symbol_mapping=symbol_mapping)

    def __reduce__(self) -> tuple[object, ...]:
        return ObjectCode._reduce_helper, (self._module, self._code_type, self._name, self._sym_map)

    @staticmethod
    def from_cubin(module: bytes | str | PathLike[str], *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from an existing cubin.

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory cubin to load, or
            a file path object (or its string representation) pointing to the
            on-disk cubin to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.CUBIN, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_ptx(module: bytes | str | PathLike[str], *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from an existing PTX.

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory ptx code to load, or
            a file path object (or its string representation) pointing to the
            on-disk ptx file to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.PTX, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_ltoir(module: bytes | str | PathLike[str], *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from an existing LTOIR.

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory ltoir code to load,
            or a file path object (or its string representation) pointing to the
            on-disk ltoir file to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.LTOIR, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_fatbin(module: bytes | str | PathLike[str], *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from an existing fatbin.

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory fatbin to load, or
            or a file path object (or its string representation) pointing to the
            on-disk fatbin to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.FATBIN, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_object(module: bytes | str, *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from a host object containing device code.

        Parameters
        ----------
        module : bytes | str
            Either a bytes object containing the in-memory host object to load, or
            a file path string pointing to the on-disk host object to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.OBJECT, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_library(module: bytes | str, *, name: str = "", symbol_mapping: dict[str, str] | None = None) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from an existing library.

        Parameters
        ----------
        module : bytes | str
            Either a bytes object containing the in-memory library to load, or
            a file path string pointing to the on-disk library to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.LIBRARY, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_tileir(
        module: bytes | str | PathLike[str],
        *,
        name: str = "",
        symbol_mapping: dict[str, str] | None = None,
    ) -> ObjectCode:
        """Create an :class:`ObjectCode` instance from existing CUDA Tile IR bytecode.

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory Tile IR bytecode to
            load, or a file path object (or its string representation) pointing
            to the on-disk Tile IR file to load.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.TILEIR, name=name, symbol_mapping=symbol_mapping)

    @staticmethod
    def from_any(
        module: bytes | str | PathLike[str],
        *,
        name: str = "",
        symbol_mapping: dict[str, str] | None = None,
    ) -> ObjectCode:
        """Create an :class:`ObjectCode` instance whose format is auto-detected by :class:`~cuda.core.Linker`.

        Forwards the input to nvJitLink as ``NVJITLINK_INPUT_ANY`` (requires
        nvJitLink 12.4 or newer; not supported by the driver linker backend or
        direct kernel loading via :meth:`get_kernel`).

        Parameters
        ----------
        module : bytes | str | os.PathLike
            Either a bytes object containing the in-memory binary/PTX input, or
            a file path object (or its string representation) pointing to an
            on-disk input file.
        name : str | None
            A human-readable identifier representing this code object.
        symbol_mapping : dict | None
            A dictionary specifying how the unmangled symbol names (as keys)
            should be mapped to the mangled names before trying to retrieve
            them (default to no mappings).
        """
        return ObjectCode._init(module, ObjectCodeFormatType.ANY, name=name, symbol_mapping=symbol_mapping)

    # TODO: do we want to unload in a finalizer? Probably not..

    cdef int _lazy_load_module(self) except -1:
        py_safe_call_once(self._load_once, _lazy_load_module_once, <void *>self)
        return 0

    def get_kernel(self, name: str | bytes) -> Kernel:
        """Return the :obj:`~_module.Kernel` of a specified name from this object code.

        Parameters
        ----------
        name : str | bytes
            Name of the kernel to retrieve.

        Returns
        -------
        :obj:`~_module.Kernel`
            Newly created kernel object.

        """
        supported_code_types = (
            ObjectCodeFormatType.CUBIN,
            ObjectCodeFormatType.PTX,
            ObjectCodeFormatType.FATBIN,
            ObjectCodeFormatType.TILEIR,
        )
        if self._code_type not in supported_code_types:
            raise RuntimeError(f'Unsupported code type "{self._code_type}" ({supported_code_types=})')
        self._lazy_load_module()
        try:
            name = self._sym_map[name]
        except KeyError:
            if isinstance(name, str):
                name = name.encode()

        cdef KernelHandle h_kernel = create_kernel_handle(self._h_library, <const char*>name)
        if not h_kernel:
            HANDLE_RETURN(get_last_error())
        return Kernel._from_handle(h_kernel)

    def get_module(self) -> driver.CUmodule:
        """Return a context-dependent :obj:`~driver.CUmodule` for legacy interop.

        Bridges the native :obj:`~driver.CUlibrary` (see :attr:`handle`) to a
        ``CUmodule`` via ``cuLibraryGetModule``, for use with legacy driver APIs
        that only accept ``CUmodule``.

        Returns
        -------
        :obj:`~driver.CUmodule`
            Module handle for the current CUDA context, suitable for legacy
            driver APIs that accept ``CUmodule``.
        """
        self._lazy_load_module()
        cdef cydriver.CUmodule mod
        with nogil:
            HANDLE_RETURN(cydriver.cuLibraryGetModule(&mod, as_cu(self._h_library)))
        return as_py(mod)

    @property
    def code(self) -> CodeTypeT:
        """Return the underlying code object."""
        return self._module

    @property
    def name(self) -> str:
        """Return a human-readable name of this code object."""
        return self._name

    @property
    def code_type(self) -> str:
        """Return the type of the underlying code object."""
        return self._code_type

    @property
    def symbol_mapping(self) -> dict[str, str]:
        """Return a copy of the symbol mapping dictionary."""
        return dict(self._sym_map)

    @property
    def handle(self) -> object:
        """Return the native, context-independent :obj:`~driver.CUlibrary` handle.

        Used by ``cuda.core`` and newer driver library APIs. For legacy APIs
        that only accept a ``CUmodule``, use :meth:`get_module` instead.

        .. caution::

            This handle is a Python object. To get the memory address of the underlying C
            handle, call ``int(ObjectCode.handle)``.
        """
        self._lazy_load_module()
        return as_py(self._h_library)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ObjectCode):
            return NotImplemented
        # Trigger lazy load for both objects to compare handles
        self._lazy_load_module()
        (<ObjectCode>other)._lazy_load_module()
        return as_intptr(self._h_library) == as_intptr((<ObjectCode>other)._h_library)

    def __hash__(self) -> int:
        # Trigger lazy load to get the handle
        self._lazy_load_module()
        return hash(as_intptr(self._h_library))

    def __repr__(self) -> str:
        # Trigger lazy load to get the handle
        self._lazy_load_module()
        return f"<ObjectCode handle={as_intptr(self._h_library):#x} code_type='{self._code_type}'>"
