#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -ex

if [[ "$#" == "0" ]]; then
    LATEST_ONLY="0"
elif [[ "$#" == "1" && "$1" == "latest-only" ]]; then
    LATEST_ONLY="1"
else
    echo "usage: ./build_docs.sh [latest-only]"
    exit 1
fi

# SPHINX_CUDA_BINDINGS_VER is used to create a subdir under build/html
# (the Makefile file for sphinx-build also honors it if defined).
# Post releases reuse their base release directory, while prerelease and
# development releases remain distinct so they cannot overwrite stable docs.
if [[ -z "${SPHINX_CUDA_BINDINGS_VER}" ]]; then
    export SPHINX_CUDA_BINDINGS_VER=$(python -c "from importlib.metadata import version; \
                                                 ver = str(version('cuda-bindings')).split('+', 1)[0]; \
                                                 print(ver if '.dev' in ver else ver.split('.post', 1)[0])")
fi

if [[ "${LATEST_ONLY}" == "1" && -z "${BUILD_PREVIEW:-}" && -z "${BUILD_LATEST:-}" ]]; then
    export BUILD_LATEST=1
fi

# BEGIN SYNCED bindings-docs-sphinx-options
# Build the docs in parallel and treat every warning as a failure.
if [[ -z "${SPHINXOPTS:-}" ]]; then
    HTML_SPHINXOPTS="-j 4 -d build/.doctrees"
else
    HTML_SPHINXOPTS="${SPHINXOPTS}"
fi
SPHINXOPTS="-W --keep-going ${HTML_SPHINXOPTS}" make html
# END SYNCED bindings-docs-sphinx-options

# for debugging/developing (conf.py), please comment out the above line and
# use the line below instead, as we must build in serial to avoid getting
# obsecure Sphinx errors
#SPHINXOPTS="-v" make html

# Keep the CUDA 12.9 release pages on the monorepo's canonical bindings
# selector so publishing this line cannot remove newer CUDA 13 entries.
cp ../../cuda_bindings_13/docs/nv-versions.json build/html/nv-versions.json

# to have a redirection page (to the latest docs)
cp source/_templates/main.html build/html/index.html

# ensure that the latest docs is the one we built
if [[ $LATEST_ONLY == "0" ]]; then
    cp -r build/html/${SPHINX_CUDA_BINDINGS_VER} build/html/latest
else
    mv build/html/${SPHINX_CUDA_BINDINGS_VER} build/html/latest
fi

python ../../cuda_python/docs/copy_rebased_sphinx_inventory_one_level_up.py build/html/latest/objects.inv
