cmake_minimum_required(VERSION 3.15)
project(SimCenterBackendApplications C CXX)

set(CMAKE_COLOR_MAKEFILE ON)
set(CMAKE_VERBOSE_MAKEFILE ON)

include(${CMAKE_BINARY_DIR}/conan_toolchain.cmake)

# Must be set after including conan_toolchain.cmake, which otherwise overrides
# CMAKE_CXX_STANDARD down to the conan profile's compiler.cppstd (14).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)



# On macOS, Apple Clang ships without OpenMP. Homebrew's libomp provides it but
# is keg-only, so we must hint CMake before find_package(OpenMP) is called anywhere.
if(APPLE)
    # When cross-compiling for x86_64 on Apple Silicon, brew always points to the
    # arm64 Homebrew (/opt/homebrew). The x86_64 Homebrew lives in /usr/local.
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_libomp_prefix "/usr/local/opt/libomp")
    elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        # brew on PATH may be the x86_64 one in /usr/local; use arm64 Homebrew explicitly
        set(_libomp_prefix "/opt/homebrew/opt/libomp")
    else()
        find_program(_brew brew)
        if(_brew)
            execute_process(COMMAND ${_brew} --prefix libomp
                            OUTPUT_VARIABLE _libomp_prefix
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_QUIET)
        endif()
    endif()

    if(_libomp_prefix AND EXISTS "${_libomp_prefix}")
        set(OpenMP_CXX_FLAGS     "-Xpreprocessor -fopenmp")
        set(OpenMP_C_FLAGS       "-Xpreprocessor -fopenmp")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_C_LIB_NAMES   "omp")
        set(OpenMP_omp_LIBRARY   "${_libomp_prefix}/lib/libomp.dylib")
        include_directories(SYSTEM "${_libomp_prefix}/include")
        link_directories("${_libomp_prefix}/lib")
        message(STATUS "macOS: using libomp at ${_libomp_prefix}")
    else()
        message(WARNING "macOS: libomp not found. Run: brew install libomp")
    endif()
endif()


find_package(jansson       REQUIRED)
find_package(ZLIB          REQUIRED)
find_package(CURL          REQUIRED)
find_package(Eigen3        REQUIRED)
find_package(clara         REQUIRED)
find_package(nanoflann     REQUIRED)
find_package(NLopt         REQUIRED)
find_package(kissfft       REQUIRED)
find_package(Boost         REQUIRED)
find_package(nlohmann_json REQUIRED)

# Dakota version the backend writes input for (e.g. 624 for 6.24). Default matches the
# Dakota shipped with the tools; override with -DDAKOTA_VERSION=<ver> for older Dakota.
if(NOT DAKOTA_VERSION)
    set(DAKOTA_VERSION 624)
endif()
message(STATUS "DAKOTA_VERSION: ${DAKOTA_VERSION}")
add_compile_definitions(DAKOTA_VERSION=${DAKOTA_VERSION})

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/modules)
add_subdirectory(modules)
