# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from libcpp.vector cimport vector

from cuda.bindings cimport cydriver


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
        public tuple preferred_cluster

        vector[cydriver.CUlaunchAttribute] _attrs
        object __weakref__

    cdef object _validate_preferred_cluster(self, value)
    cdef cydriver.CUlaunchConfig _to_native_launch_config(self)


cpdef object _to_native_launch_config(LaunchConfig config)
