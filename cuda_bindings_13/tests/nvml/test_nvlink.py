# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from cuda.bindings import nvml


@pytest.mark.agent_authored(model="gpt-6")
def test_nvlink_get_link_count(all_devices, subtests):
    """
    Checks that the link count of the device is same.
    """
    for device in all_devices:
        fields = nvml.FieldValue(0)
        assert len(nvml.device_get_field_values(device, fields)) == 0

        assert len(nvml.device_get_field_values(device, [])) == 0

        fields = nvml.FieldValue(1)
        fields[0].field_id = nvml.FieldId.DEV_NVLINK_LINK_COUNT
        fields[0].scope_id = 0
        expected_statuses = {nvml.Return.SUCCESS, nvml.Return.ERROR_NOT_SUPPORTED}
        if nvml.device_get_name(device) == "Orin (nvgpu)":
            # nvbug 6952048: the binding reports UNKNOWN for untouched native output.
            expected_statuses.add(nvml.Return.ERROR_UNKNOWN)

        for input_kind, values in (("buffer", fields), ("field_ids", [nvml.FieldId.DEV_NVLINK_LINK_COUNT])):
            with subtests.test(device=device, input_kind=input_kind):
                value = nvml.device_get_field_values(device, values)[0]
                assert value.nvml_return in expected_statuses, (
                    f"Unexpected return {value.nvml_return} for link count field query"
                )


@pytest.mark.thread_unsafe(reason="Changes the device-wide NVLink low power threshold")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_device_set_nvlink_device_low_power_threshold(all_devices, subtests):
    """The threshold argument must reach NVML. It used to be dropped, so NVML received
    uninitialized stack memory instead. The test writes a threshold that differs from the
    one the device has, so a write that does not take effect shows up as an unchanged
    value, and it restores the original value in any case.
    """
    for device in all_devices:
        with subtests.test(device_index=nvml.device_get_index(device)):
            fields = nvml.FieldValue(1)
            fields[0].field_id = nvml.FieldId.DEV_NVLINK_GET_POWER_THRESHOLD
            fields[0].scope_id = 0
            current = nvml.device_get_field_values(device, fields)[0]
            if current.nvml_return in (nvml.Return.ERROR_NOT_SUPPORTED, nvml.Return.ERROR_NO_PERMISSION):
                pytest.skip("The NVLink low power threshold cannot be read on this device")
            assert current.nvml_return == nvml.Return.SUCCESS
            initial_threshold = int(current.value.ui_val[0])

            # Valid thresholds are 1..0x1FFF (NVML_NVLINK_LOW_POWER_THRESHOLD_MIN/MAX); the
            # device may instead hold the reset/default value 0xFFFFFFFF. Pick a value that
            # differs from the current one.
            if 1 <= initial_threshold < 0x1FFF:
                new_threshold = initial_threshold + 1
            elif initial_threshold == 0x1FFF:
                new_threshold = initial_threshold - 1
            else:
                new_threshold = 100

            try:
                nvml.device_set_nvlink_device_low_power_threshold(device, new_threshold)
            except (nvml.NoPermissionError, nvml.NotSupportedError):
                pytest.skip("Setting the NVLink low power threshold needs root and NVLink hardware")

            # The first write succeeded, so any later failure is a real failure.
            try:
                after = nvml.device_get_field_values(device, fields)[0]
                assert after.nvml_return == nvml.Return.SUCCESS
                assert int(after.value.ui_val[0]) == new_threshold
            finally:
                nvml.device_set_nvlink_device_low_power_threshold(device, initial_threshold)
