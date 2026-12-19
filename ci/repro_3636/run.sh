#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Throwaway investigation for NVIDIA/cuda-python#3636: stress libNVVM from C threads.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
lib="$(python -c 'from cuda.pathfinder import load_nvidia_dynamic_lib as l; print(l("nvvm").abs_path)')"
echo "libnvvm: $lib"
bin="$here/nvvm_mt"
gcc -O1 -g -pthread "$here/nvvm_mt.c" ${NVVM_INCLUDE:+-I"$NVVM_INCLUDE"} "$lib" -Wl,-rpath,"$(dirname "$lib")" -o "$bin" || exit 1
rc=0
for cfg in "16 2000 0 1" "48 1000 0 1" "8 3000 0 0" "16 2000 1 0"; do
  echo "::group::nvvm_mt $cfg"
  for round in 1 2 3; do
    timeout 600 "$bin" $cfg
    st=$?
    echo "round $round exit=$st"
    if [ $st -ne 0 ]; then
      rc=$st
      if command -v gdb >/dev/null; then
        gdb -batch -ex run -ex "thread apply all bt 25" --args "$bin" $cfg 2>&1 | tail -150
      fi
      break
    fi
  done
  echo "::endgroup::"
done
exit $rc
