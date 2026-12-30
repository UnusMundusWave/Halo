# Contributing

One person maintains Halo, in their free time. An answer can take a few days.

## Which branch

- `main`: Halo for Strix Halo, on Windows, the only system it is checked on. New models and new probes come here.
- [`vulkan-generic`](https://github.com/UnusMundusWave/Halo/tree/vulkan-generic): the general version, for other AMD GPUs and for the work on Linux. It is maintained through pull requests.

## What helps most

- A bug, with the shortest way to see it again.
- A build on another system, compiler or driver.
- Figures from another machine: [issue #4](https://github.com/UnusMundusWave/Halo/issues/4).
- A test, a correction in the guides, a view that is hard to read.

Please open an issue before a large change: a new model, a new view, another structure. For a new model, [docs/MODELS.md](docs/MODELS.md) says how it enters.

## Before a pull request

    build.bat
    ctest --test-dir build\win
    python tools/check_shaders.py build/win/spirv

These need neither the model nor a GPU. A change in the engine must also keep:

- **the answers**: `halo-mistral check` and `ref` compare them with the exact calculation, and the text is the same with and without drafts;
- **the probes**: `halo-mistral truth` still agrees with the engine.

You have no machine that can run the model? Say so in the pull request, and it will be tried here.

A change of speed is judged on the whole model, before and after, on the same machine: `halo-mistral bench`.

## Questions

Questions on building, running, measuring and reading the views are welcome. For how the engine works inside, the code is the reference.

## Licence

A contribution comes under the licence of the project, Apache-2.0 OR CECILL-B. If part of it comes from another project, say which one and under what licence: its notice must be kept.
