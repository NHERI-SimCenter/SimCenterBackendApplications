#!/bin/bash
set -euo pipefail

# Usage: makeLinux.sh
#
# Builds the SimCenter backend applications on Linux and installs them into ./applications
# (the same layout makeMac.sh produces). Tested on Ubuntu 24.04.
#
# Needs Conan 2 on PATH plus these system packages
# (keep in sync with the quoFEM .github/workflows/build.yml):
#
#   sudo apt-get install -y build-essential cmake liblapack-dev libblas-dev libcurl4-openssl-dev
#
# Optional: libopenmpi-dev (nataf_gsa then builds with MPI instead of plain LAPACK).

CONAN_PROFILE="default"
BUILD_DIR="build"
OUTPUT_DIR="applications"
DAKOTA_VERSION="${DAKOTA_VERSION:-624}"

die() { echo ""; echo "$1"; echo ""; exit 1; }

command -v conan >/dev/null 2>&1 || die "ERROR: Conan is not installed"
CONAN_MAJOR=$(conan --version | awk '{split($3,v,"."); print v[1]}')
[ "$CONAN_MAJOR" -ge 2 ] || die "ERROR: Conan 2 or newer is required"
echo "Conan version OK: $(conan --version)"

export CMAKE_ARGS=-DCMAKE_POLICY_VERSION_MINIMUM=3.5

echo "Cleaning up old build directory..."
rm -rf "${BUILD_DIR}"

conan install . --output-folder="${BUILD_DIR}" --build missing -s build_type=Release -pr "${CONAN_PROFILE}" \
    || die "FAIL: Conan install failed."

cmake -B "${BUILD_DIR}" -S . \
    -DCMAKE_TOOLCHAIN_FILE="${BUILD_DIR}/conan_toolchain.cmake" \
    -DDAKOTA_VERSION="${DAKOTA_VERSION}" \
    -DCMAKE_BUILD_TYPE=Release || die "FAIL: CMake configure failed."

cmake --build "${BUILD_DIR}" --parallel "$(nproc)" || die "FAIL: CMake build failed."

cmake --install "${BUILD_DIR}" --prefix "${OUTPUT_DIR}" || die "FAIL: CMake install failed."

echo "Backend installed in ${PWD}/${OUTPUT_DIR}"
