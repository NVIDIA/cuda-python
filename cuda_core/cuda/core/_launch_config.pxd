# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.bindings cimport cydriver

# Maximum number of launch attributes LaunchConfig can emit:
# cluster, cooperative, PDL, cluster scheduling policy, priority.
cdef enum:
    _MAX_LAUNCH_ATTRS = 5


cdef class LaunchConfig:
    """Customizable launch options."""
    cdef:
        public tuple grid
        public tuple cluster
        public tuple block
        public int shmem_size
        public bint is_cooperative
        public bint programmatic_stream_serialization
        public str cluster_scheduling_policy_preference
        public int priority

        cydriver.CUlaunchConfig _drv_cfg
        cydriver.CUlaunchAttribute _attrs[_MAX_LAUNCH_ATTRS]
        object __weakref__

    cdef void _rebuild_native_config(self) except *
    cdef inline cydriver.CUlaunchConfig _to_native_launch_config(self) noexcept nogil:
        return self._drv_cfg


cpdef object _to_native_launch_config(LaunchConfig config)
