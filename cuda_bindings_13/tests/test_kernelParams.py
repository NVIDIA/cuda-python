# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes

import numpy as np
import pytest

import cuda.bindings._v2.nvrtc as nvrtc
from cuda.bindings._v2 import driver, runtime


def common_nvrtc(allKernelStrings, dev):
    major = driver.device_get_attribute(driver.DeviceAttribute.COMPUTE_CAPABILITY_MAJOR, dev)
    minor = driver.device_get_attribute(driver.DeviceAttribute.COMPUTE_CAPABILITY_MINOR, dev)
    _, nvrtc_minor = nvrtc.version()
    use_cubin = nvrtc_minor >= 1
    prefix = "sm" if use_cubin else "compute"
    arch_arg = bytes(f"--gpu-architecture={prefix}_{major}{minor}", "ascii")

    prog = nvrtc.create_program(str.encode(allKernelStrings), b"allKernelStrings.cu")
    opts = (b"--fmad=false", arch_arg)
    nvrtc.compile_program(prog, opts)

    log = nvrtc.get_program_log(prog)
    result = log.decode()
    if len(result) > 1:
        print(result)

    if use_cubin:
        data = nvrtc.get_cubin(prog)
    else:
        data = nvrtc.get_ptx(prog)

    module = driver.module_load_data(np.char.array(data))

    return module


def test_kernelParams_empty(device):
    kernelString = """\
    static __device__ bool isDone;
    extern "C" __global__
    void empty_kernel()
    {
        isDone = true;
        if (isDone) return;
    }
    """

    module = common_nvrtc(kernelString, device)

    # cudaStructs kernel
    kernel = driver.module_get_function(module, b"empty_kernel")

    stream = driver.stream_create(0)

    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        ((), ()),
        0,
    )  # arguments
    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        None,
        0,
    )  # arguments

    # Retrieve global and validate
    isDone_host = ctypes.c_bool()
    isDonePtr_device, isDonePtr_device_size = driver.module_get_global_v2(module, b"isDone")
    assert isDonePtr_device_size == ctypes.sizeof(ctypes.c_bool)
    driver.memcpy_dtoh_async_v2(ctypes.addressof(isDone_host), isDonePtr_device, ctypes.sizeof(ctypes.c_bool), stream)
    driver.stream_synchronize(stream)
    assert isDone_host.value is True

    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_module_get_function_errors(device):
    module = common_nvrtc('extern "C" __global__ void empty_kernel() {}', device)
    try:
        # Symbol names are `bytes`, as in the legacy API; a `str` is not encoded implicitly.
        with pytest.raises(driver.NotFoundError):
            driver.module_get_function(module, b"no_such_kernel")
        with pytest.raises(ValueError):
            driver.module_get_function(module, "empty_kernel")
    finally:
        driver.module_unload(module)


@pytest.mark.parametrize("use_ctypes_as_values", [False, True], ids=["no-ctypes", "ctypes"])
def test_kernelParams(use_ctypes_as_values, device):
    if use_ctypes_as_values:
        assertValues_host = (
            ctypes.c_bool(True),
            ctypes.c_char(b"Z"),
            ctypes.c_wchar("Ā"),
            ctypes.c_byte(-127),
            ctypes.c_ubyte(255),
            ctypes.c_short(1),
            ctypes.c_ushort(1),
            ctypes.c_int(2),
            ctypes.c_uint(2),
            ctypes.c_long(3),
            ctypes.c_ulong(3),
            ctypes.c_longlong(4),
            ctypes.c_ulonglong(4),
            ctypes.c_size_t(5),
            ctypes.c_float(123.456),
            ctypes.c_float(123.456),
            ctypes.c_void_p(0xDEADBEEF),
        )
    else:
        assertValues_host = (
            True,
            b"Z",
            "Ā",
            -127,
            255,
            90,
            72,
            85,
            82,
            66,
            65,
            86,
            90,
            33,
            123.456,
            123.456,
            0xDEADBEEF,
        )
    assertTypes_host = (
        ctypes.c_bool,
        ctypes.c_char,
        ctypes.c_wchar,
        ctypes.c_byte,
        ctypes.c_ubyte,
        ctypes.c_short,
        ctypes.c_ushort,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_long,
        ctypes.c_ulong,
        ctypes.c_longlong,
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_double,
        ctypes.c_void_p,
    )

    basicKernelString = """\
    extern "C" __global__
    void basic(bool b,
               char c, wchar_t wc,
               signed char byte, unsigned char ubyte,
               short s, unsigned short us,
               int i, unsigned int ui,
               long l, unsigned long ul,
               long long ll, unsigned long long ull,
               size_t size,
               float f, double d,
               void *p,
               bool *pb,
               char *pc, wchar_t *pwc,
               signed char *pbyte, unsigned char *pubyte,
               short *ps, unsigned short *pus,
               int *pi, unsigned int *pui,
               long *pl, unsigned long *pul,
               long long *pll, unsigned long long *pull,
               size_t *psize,
               float *pf, double *pd)
    {
        assert(b == {});
        assert(c == {});
        assert(wc == {});
        assert(byte == {});
        assert(ubyte == {});
        assert(s == {});
        assert(us == {});
        assert(i == {});
        assert(ui == {});
        assert(l == {});
        assert(ul == {});
        assert(ll == {});
        assert(ull == {});
        assert(size == {});
        assert(f == {});
        assert(d == {});
        assert(p == (void*){});
        *pb = b;
        *pc = c;
        *pwc = wc;
        *pbyte = byte;
        *pubyte = ubyte;
        *ps = s;
        *pus = us;
        *pi = i;
        *pui = ui;
        *pl = l;
        *pul = ul;
        *pll = ll;
        *pull = ull;
        *psize = size;
        *pf = f;
        *pd = d;
    }
    """
    idx = 0
    while "{}" in basicKernelString:
        val = assertValues_host[idx].value if use_ctypes_as_values else assertValues_host[idx]
        if assertTypes_host[idx] == ctypes.c_float:
            basicKernelString = basicKernelString.replace("{}", str(float(val)) + "f", 1)
        elif assertTypes_host[idx] == ctypes.c_double:
            basicKernelString = basicKernelString.replace("{}", str(float(val)), 1)
        elif assertTypes_host[idx] == ctypes.c_char:
            basicKernelString = basicKernelString.replace("{}", str(val)[1:], 1)
        elif assertTypes_host[idx] == ctypes.c_wchar:
            basicKernelString = basicKernelString.replace("{}", str(ord(val)), 1)
        else:
            basicKernelString = basicKernelString.replace("{}", str(int(val)), 1)
        idx += 1

    module = common_nvrtc(basicKernelString, device)

    kernel = driver.module_get_function(module, b"basic")

    stream = driver.stream_create(0)

    # Prepare kernel
    pb = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_bool))
    pc = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_char))
    pwc = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_wchar))
    pbyte = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_byte))
    pubyte = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_ubyte))
    ps = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_short))
    pus = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_ushort))
    pi = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_int))
    pui = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_uint))
    pl = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_long))
    pul = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_ulong))
    pll = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_longlong))
    pull = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_ulonglong))
    psize = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_size_t))
    pf = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_float))
    pd = driver.mem_alloc_v2(ctypes.sizeof(ctypes.c_double))

    assertValues_device = (pb, pc, pwc, pbyte, pubyte, ps, pus, pi, pui, pl, pul, pll, pull, psize, pf, pd)
    assertTypes_device = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )

    basicKernelValues = assertValues_host + assertValues_device
    basicKernelTypes = assertTypes_host + assertTypes_device
    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        (basicKernelValues, basicKernelTypes),
        0,
    )  # arguments

    # Retrieve each dptr
    host_params = tuple([valueType() for valueType in assertTypes_host[:-1]])
    for i in range(len(host_params)):
        driver.memcpy_dtoh_async_v2(
            ctypes.addressof(host_params[i]), assertValues_device[i], ctypes.sizeof(assertTypes_host[i]), stream
        )

    # Validate retrieved values
    driver.stream_synchronize(stream)
    for i in range(len(host_params)):
        val = basicKernelValues[i].value if use_ctypes_as_values else basicKernelValues[i]
        if basicKernelTypes[i] == ctypes.c_float:
            if use_ctypes_as_values:
                assert val == host_params[i].value
            else:
                assert val == (int(host_params[i].value * 1000) / 1000)
        else:
            assert val == host_params[i].value

    driver.mem_free_v2(pb)
    driver.mem_free_v2(pc)
    driver.mem_free_v2(pwc)
    driver.mem_free_v2(pbyte)
    driver.mem_free_v2(pubyte)
    driver.mem_free_v2(ps)
    driver.mem_free_v2(pus)
    driver.mem_free_v2(pi)
    driver.mem_free_v2(pui)
    driver.mem_free_v2(pl)
    driver.mem_free_v2(pul)
    driver.mem_free_v2(pll)
    driver.mem_free_v2(pull)
    driver.mem_free_v2(psize)
    driver.mem_free_v2(pf)
    driver.mem_free_v2(pd)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


def test_kernelParams_types_cuda(device):
    uvaSupported = driver.device_get_attribute(driver.DeviceAttribute.UNIFIED_ADDRESSING, device)

    perr = runtime.malloc(ctypes.sizeof(ctypes.c_int))
    pSurface_host = runtime.host_alloc(ctypes.sizeof(ctypes.c_ulonglong), runtime.HostAllocFlags.MAPPED)
    pDim3_host = runtime.host_alloc(ctypes.sizeof(ctypes.c_uint) * 3, runtime.HostAllocFlags.MAPPED)

    # Get device pointer if UVM is not enabled
    if uvaSupported:
        kernelValues = (
            runtime.Error.ERROR_UNKNOWN,
            perr,  # enums
            248,
            pSurface_host,
            runtime.Dim3(),
            pDim3_host,
        )  # struct
    else:
        pSurface_device = runtime.host_get_device_pointer(pSurface_host, 0)
        pDim3_device = runtime.host_get_device_pointer(pDim3_host, 0)
        kernelValues = (
            runtime.Error.ERROR_UNKNOWN,
            perr,  # enums
            248,
            pSurface_device,
            runtime.Dim3(),
            pDim3_device,
        )  # struct
    # cudaSurfaceObject_t is a plain integer handle, passed by value as an unsigned long long
    kernelTypes = (None, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p, None, ctypes.c_void_p)
    kernelValues[4].x = 1
    kernelValues[4].y = 2
    kernelValues[4].z = 3

    kernelString = """\
    extern "C" __global__
    void structsCuda(cudaError_t err, cudaError_t *perr,
                     cudaSurfaceObject_t surface, cudaSurfaceObject_t *pSurface,
                     dim3 dim, dim3* pdim)
    {
        *perr = err;
        *pSurface = surface;
        pdim->x = dim.x;
        pdim->y = dim.y;
        pdim->z = dim.z;
    }
    """

    module = common_nvrtc(kernelString, device)

    # cudaStructs kernel
    kernel = driver.module_get_function(module, b"structsCuda")

    stream = driver.stream_create(0)

    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        (kernelValues, kernelTypes),
        0,
    )  # arguments

    # Retrieve each dptr
    host_err = ctypes.c_int()
    runtime.memcpy_async(
        ctypes.addressof(host_err),
        perr,
        ctypes.sizeof(ctypes.c_int()),
        runtime.MemCpyKind.DEVICE_TO_HOST,
        stream,
    )

    # Validate kernel values
    driver.stream_synchronize(stream)
    cuda_err = runtime.Error(host_err.value)

    surface_host = ctypes.c_ulonglong.from_address(pSurface_host)
    dim3_host = runtime.Dim3.from_ptr(pDim3_host)
    assert kernelValues[0] == cuda_err
    assert kernelValues[2] == surface_host.value
    assert kernelValues[4].x == dim3_host.x
    assert kernelValues[4].y == dim3_host.y
    assert kernelValues[4].z == dim3_host.z

    runtime.free(perr)
    runtime.free_host(pSurface_host)
    runtime.free_host(pDim3_host)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


def test_kernelParams_struct_custom(device):
    uvaSupported = driver.device_get_attribute(driver.DeviceAttribute.UNIFIED_ADDRESSING, device)

    kernelString = """\
    struct testStruct {
        int value;
    };

    extern "C" __global__
    void structCustom(struct testStruct src, struct testStruct *dst)
    {
        dst->value = src.value;
    }
    """

    module = common_nvrtc(kernelString, device)

    kernel = driver.module_get_function(module, b"structCustom")

    stream = driver.stream_create(0)

    # structCustom kernel
    class testStruct(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int)]

    pStruct_host = runtime.host_alloc(ctypes.sizeof(testStruct), runtime.HostAllocFlags.MAPPED)

    # Get device pointer if UVM is not enabled
    if uvaSupported:
        kernelValues = (testStruct(5), pStruct_host)
    else:
        pStruct_device = runtime.host_get_device_pointer(pStruct_host, 0)
        kernelValues = (testStruct(5), pStruct_device)
    kernelTypes = (None, ctypes.c_void_p)

    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        (kernelValues, kernelTypes),
        0,
    )  # arguments

    # Validate kernel values
    driver.stream_synchronize(stream)
    struct_shared = testStruct.from_address(pStruct_host)
    assert kernelValues[0].value == struct_shared.value

    runtime.free_host(pStruct_host)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


@pytest.mark.parametrize("pass_by_address", [False, True], ids=["by-address", "not-by-address"])
def test_kernelParams_buffer_protocol(pass_by_address, device):
    uvaSupported = driver.device_get_attribute(driver.DeviceAttribute.UNIFIED_ADDRESSING, device)

    kernelString = """\
    struct testStruct {
        int value;
    };
    extern "C" __global__
    void testkernel(int i, int *pi,
                    float f, float *pf,
                    struct testStruct s, struct testStruct *ps)
    {
        *pi = i;
        *pf = f;
        ps->value = s.value;
    }
    """

    module = common_nvrtc(kernelString, device)

    kernel = driver.module_get_function(module, b"testkernel")

    stream = driver.stream_create(0)

    # testkernel kernel
    class testStruct(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int)]

    pInt_host = runtime.host_alloc(ctypes.sizeof(ctypes.c_int), runtime.HostAllocFlags.MAPPED)
    pFloat_host = runtime.host_alloc(ctypes.sizeof(ctypes.c_float), runtime.HostAllocFlags.MAPPED)
    pStruct_host = runtime.host_alloc(ctypes.sizeof(testStruct), runtime.HostAllocFlags.MAPPED)

    # Get device pointer if UVM is not enabled
    if uvaSupported:
        kernelValues = (
            ctypes.c_int(1),
            ctypes.c_void_p(pInt_host),
            ctypes.c_float(123.456),
            ctypes.c_void_p(pFloat_host),
            testStruct(5),
            ctypes.c_void_p(pStruct_host),
        )
    else:
        pInt_device = runtime.host_get_device_pointer(pInt_host, 0)
        pFloat_device = runtime.host_get_device_pointer(pFloat_host, 0)
        pStruct_device = runtime.host_get_device_pointer(pStruct_host, 0)
        kernelValues = (
            ctypes.c_int(1),
            ctypes.c_void_p(pInt_device),
            ctypes.c_float(123.456),
            ctypes.c_void_p(pFloat_device),
            testStruct(5),
            ctypes.c_void_p(pStruct_device),
        )

    packagedParams = (ctypes.c_void_p * len(kernelValues))()
    for idx in range(len(packagedParams)):
        packagedParams[idx] = ctypes.addressof(kernelValues[idx])
    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        ctypes.addressof(packagedParams) if pass_by_address else packagedParams,
        0,
    )  # arguments

    # Validate kernel values
    driver.stream_synchronize(stream)
    assert kernelValues[0].value == ctypes.c_int.from_address(pInt_host).value
    assert kernelValues[2].value == ctypes.c_float.from_address(pFloat_host).value
    assert kernelValues[4].value == testStruct.from_address(pStruct_host).value

    runtime.free_host(pStruct_host)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


def test_kernelParams_buffer_protocol_numpy(device):
    uvaSupported = driver.device_get_attribute(driver.DeviceAttribute.UNIFIED_ADDRESSING, device)

    kernelString = """\
    struct testStruct {
        int value;
    };
    extern "C" __global__
    void testkernel(int i, int *pi,
                    float f, float *pf,
                    struct testStruct s, struct testStruct *ps)
    {
        *pi = i;
        *pf = f;
        ps->value = s.value;
    }
    """

    module = common_nvrtc(kernelString, device)

    kernel = driver.module_get_function(module, b"testkernel")

    stream = driver.stream_create(0)

    # testkernel kernel
    testStruct = np.dtype([("value", np.int32)])

    pInt_host = runtime.host_alloc(np.dtype(np.int32).itemsize, runtime.HostAllocFlags.MAPPED)
    pFloat_host = runtime.host_alloc(np.dtype(np.float32).itemsize, runtime.HostAllocFlags.MAPPED)
    pStruct_host = runtime.host_alloc(testStruct.itemsize, runtime.HostAllocFlags.MAPPED)

    # Get device pointer if UVM is not enabled
    if uvaSupported:
        kernelValues = (
            np.array(1, dtype=np.uint32),
            np.array([pInt_host], dtype=np.uint64),
            np.array(123.456, dtype=np.float32),
            np.array([pFloat_host], dtype=np.uint64),
            np.array([5], testStruct),
            np.array([pStruct_host], dtype=np.uint64),
        )
    else:
        pInt_device = runtime.host_get_device_pointer(pInt_host, 0)
        pFloat_device = runtime.host_get_device_pointer(pFloat_host, 0)
        pStruct_device = runtime.host_get_device_pointer(pStruct_host, 0)
        kernelValues = (
            np.array(1, dtype=np.int32),
            np.array([pInt_device], dtype=np.uint64),
            np.array(123.456, dtype=np.float32),
            np.array([pFloat_device], dtype=np.uint64),
            np.array([5], testStruct),
            np.array([pStruct_device], dtype=np.uint64),
        )

    packagedParams = np.array([arg.ctypes.data for arg in kernelValues], dtype=np.uint64)
    driver.launch_kernel(
        kernel,
        1,
        1,
        1,  # grid dim
        1,
        1,
        1,  # block dim
        0,
        stream,  # shared mem and stream
        packagedParams,
        0,
    )  # arguments

    # Validate kernel values
    driver.stream_synchronize(stream)

    class numpy_address_wrapper:
        def __init__(self, address, typestr):
            self.__array_interface__ = {"data": (address, False), "typestr": typestr, "shape": (1,)}

    assert kernelValues[0] == np.array(numpy_address_wrapper(pInt_host, "<i4"))
    assert kernelValues[2] == np.array(numpy_address_wrapper(pFloat_host, "<f4"))
    assert kernelValues[4]["value"] == np.array(numpy_address_wrapper(pStruct_host, "<i4"), dtype=testStruct)["value"]

    runtime.free_host(pStruct_host)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)


def test_kernelParams_c_int_out_of_range_raises(device):
    # #363: an out-of-range Python int for a c_int / c_byte kernel argument must
    # raise instead of being silently truncated to fit the declared width.
    kernelString = """\
    extern "C" __global__ void take_int(int i) {}
    """
    module = common_nvrtc(kernelString, device)
    kernel = driver.module_get_function(module, b"take_int")
    stream = driver.stream_create(0)

    # An in-range value still packs and launches fine.
    driver.launch_kernel(kernel, 1, 1, 1, 1, 1, 1, 0, stream, ((5,), (ctypes.c_int,)), 0)

    # Out-of-range values now raise OverflowError during packing (previously the
    # high bits were silently dropped, so the kernel saw a different value).
    with pytest.raises(OverflowError):
        driver.launch_kernel(kernel, 1, 1, 1, 1, 1, 1, 0, stream, ((2**32 + 5,), (ctypes.c_int,)), 0)
    with pytest.raises(OverflowError):
        driver.launch_kernel(kernel, 1, 1, 1, 1, 1, 1, 0, stream, ((200,), (ctypes.c_byte,)), 0)

    driver.stream_synchronize(stream)
    driver.stream_destroy_v2(stream)
    driver.module_unload(module)
