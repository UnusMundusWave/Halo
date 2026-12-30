# Build on Linux

`main` is only checked on Windows, so this build may stop working there. The work
on Linux takes place on [`vulkan-generic`](https://github.com/UnusMundusWave/Halo/tree/vulkan-generic),
through pull requests. In a fork, the "Linux" workflow runs this build on demand.

The core of the engine and its tests build on Linux with Clang. The interface
(WebFront, WebView2) is Windows-only for now, so `HALO_UI` stays `OFF`. This
build is meant for working on the engine and running the tests that need
neither the model nor the GPU. It does not claim the bit-for-bit parity of the
Windows/MSVC build: the libc and the compiler are not the same.

Tested on Linux Mint 22.3 (Ubuntu 24.04 base), x86-64, with Clang 18 and
libstdc++ 14.

## Packages

    sudo apt install clang-18 clang-tools-18 g++-14 libvulkan-dev glslc spirv-tools ninja-build python3-venv

`g++-14` provides the GCC 14 libstdc++ headers (`<print>` and the rest of C++23
used by the engine), which Clang 18 selects once installed;
`clang-tools-18` provides `clang-scan-deps`, which CMake uses to scan the
modules. WebFront's build files need CMake 3.31 or later; the package of
Ubuntu 24.04 is older, so install CMake in a virtual environment:

    python3 -m venv ~/.venvs/cmake
    ~/.venvs/cmake/bin/pip install 'cmake>=3.31,<4'
    export PATH="$HOME/.venvs/cmake/bin:$PATH"

## Build and test

    cmake -S . -B build/linux -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 -DHALO_UI=OFF -DHALO_TESTS=ON
    cmake --build build/linux
    python3 tools/check_shaders.py build/linux/spirv
    ctest --test-dir build/linux --output-on-failure

If CMake does not find `clang-scan-deps`, add
`-DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=/usr/bin/clang-scan-deps-18`.

WebFront and its dependencies (stdnet, stdexec) are downloaded during
configure for the test runner. A checkout of WebFront can be given with
`-DHALO_WEBFRONT_DIR=/path/to/WebFront`.

The program is `build/linux/halo-mistral`. Without the interface, `ui` only
prints that this build has no interface; the other commands are those of the
Windows build. The tests need neither the model nor a GPU.

## What is not ported yet

- The WebFront interface (`src/app/Window.cpp` uses WebView2); `HALO_UI=ON`
  is refused on Linux.
- The GPU path and the checks that need it (`check`, `truth`, `bench`) have
  not been run on Linux yet. The GPT-2 processor path and `halo-mistral match`
  against `tools/reference_gpt2.py` have been run on Linux and pass.
