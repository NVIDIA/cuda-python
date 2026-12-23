{# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0
#}
{% if is_enum(module, objname) %}
{% include "autosummary/enum.rst" %}
{% else %}
{% include "!autosummary/class.rst" %}
{% endif %}
