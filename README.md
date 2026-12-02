# rsinference

`rsinference` is a Rust API over a native inference bridge. The Rust crate
loads the bridge library at runtime, while the bridge connects to the backend
runtime. The repository implements the TensorRT and OpenVINO bridges.

```text
Rust application → rsinference → infertensorrt shared library  → TensorRT → GPU
                              └→ inferopenvino shared library → OpenVINO → CPU/GPU
```

## Project status

| Backend | Bridge | Status |
| --- | --- | --- |
| TensorRT | `infertensorrt` | Implemented: runner creation, tensor metadata, sync/async inference, result retrieval |
| ONNX Runtime | `inferonnx` | Not implemented |
| OpenVINO | `inferopenvino` | Implemented; built only when CMake finds OpenVINO |

`ONNX` models are currently supported through the TensorRT backend's ONNX
parser. The separate ONNX Runtime backend is not available yet.

## Requirements

Building the Rust crate requires:

- Rust and Cargo
- C++ bridge header at `cpp/include/public/rsinference.h` (included here)
- `libclang`/LLVM available to `bindgen`
- A previously built `infertensorrt` (and optionally `inferopenvino`) shared
  library for runtime use, or a prebuilt one from a [release](#releases)

Building the bridge requires CMake, a C++23 compiler, Ninja (for the presets),
vcpkg dependencies, CUDA Toolkit, and TensorRT. OpenVINO is optional: the
`inferopenvino` bridge is built only when CMake finds it (pass `OPENVINO_DIR`).
The CMake project also requires OpenCV, Eigen3, and GoogleTest. The vendor SDKs
and runtime libraries are not bundled with the Rust crate.

### Installing the native SDKs

`scripts/install-deps.sh` (Ubuntu 24.04) and `scripts/install-deps.ps1`
(Windows) download and install the SDKs the CI uses. Pass component names to
install a subset (`cuda`, `tensorrt`, `openvino`, `toolchain`; default: all):

```bash
bash scripts/install-deps.sh cuda tensorrt openvino
```

```powershell
./scripts/install-deps.ps1 cuda tensorrt openvino
```

They place TensorRT and OpenVINO under `DEPS_DIR` (default `$HOME/deps` on
Linux, `C:\deps` on Windows) and print `CUDA_TOOLKIT_ROOT_DIR`, `TENSORRT_DIR`,
`OPENVINO_DIR`, and `LIBCLANG_PATH` for the build. Versions can be overridden
through environment variables; run either script with `-h`/`Get-Help` for the
list. The Windows CUDA installer needs admin rights, and MSVC (Visual Studio
Build Tools) is not installed by the script.

## Build C++ and Rust (Windows)

The C++ bridge is built with CMake; Cargo builds the Rust crate and generates
its FFI bindings. `cargo build` by itself does not build the bridge. The
PowerShell helper `scripts/build.ps1` runs both steps and accepts local SDK and
toolchain paths, so consumers do not need to edit the shared CMake presets.

Prerequisites include a C++23 compiler, CMake, Ninja, Rust/Cargo, LLVM/libclang,
CUDA Toolkit, TensorRT, and the repository's vcpkg checkout. The vcpkg manifest
installs OpenCV, Eigen3, GoogleTest, and nlohmann-json. The script defaults
vcpkg to `cpp/thirdparty/vcpkg` and LLVM to `C:\Program Files\LLVM\bin`;
provide different locations as parameters when needed. CUDA and TensorRT paths
can also be supplied in `CUDA_TOOLKIT_ROOT_DIR` and `TENSORRT_DIR`.

Run from the repository root in a Developer PowerShell (so MSVC tools are on
`PATH`):

```powershell
./scripts/build.ps1 `
  -CudaRoot 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2' `
  -TensorRtRoot 'C:\TensorRT-11.0.0.114' `
  -VcpkgRoot 'C:\path\to\vcpkg' `
  -LlvmBin 'C:\Program Files\LLVM\bin'
```

If CMake should use a separately installed OpenCV package instead of the
manifest-provided one, pass its CMake config directory with `-OpenCvDir`. To
build the webcam example too, add `-BuildFaceDetection`. Use
`-Configuration Debug` for a debug build; Release is the default. The script
configures CMake with the supplied paths, builds the DLL, then builds the main
Rust crate. It sets `INFERTENSORRT_BIN_DIR` so `build.rs` can find the DLL and
copies it beside the Rust output. CUDA and TensorRT runtime DLLs still need to
be discoverable when running the application, typically through `PATH`.

You can still run the steps separately: configure/build the C++ bridge with
CMake, then run `cargo build` (or `cargo build --release`). Cargo expects the
bridge under `cpp/build/x64-release` by default; set `INFERTENSORRT_BIN_DIR`
when it lives elsewhere.

## Build on Ubuntu Linux

The PowerShell helper above is for Windows. On Ubuntu, install a C++23-capable
GCC, CMake, Ninja, Rust/Cargo, and LLVM/libclang, and install CUDA Toolkit and
TensorRT for your system. The vcpkg checkout and manifest are the same as on
Windows. From the repository root, use `scripts/build-linux.sh`, supplying
local SDK paths as needed:

```bash
bash scripts/build-linux.sh \
  --cuda-root /usr/local/cuda \
  --tensorrt-root /usr/local/TensorRT \
  --vcpkg-root "$PWD/cpp/thirdparty/vcpkg" \
  --llvm-lib-dir /usr/lib/llvm-18/lib \
  --clang /usr/bin/clang
```

The script defaults CUDA, TensorRT, and vcpkg to the paths shown above.
`--llvm-lib-dir` is required unless `LIBCLANG_PATH` is set, and must contain
`libclang.so`. Use `--config Debug` for a debug build or add
`--face-detection` to build the webcam example too. To use system OpenCV instead
of the vcpkg manifest, pass `--opencv-dir /path/to/opencv/cmake`. The script
bootstraps vcpkg, builds the bridge, then builds the main Rust crate. At
runtime, CUDA and TensorRT shared libraries must be discoverable through the
loader path, commonly `LD_LIBRARY_PATH`.

To run the equivalent CMake and Cargo commands manually:

```bash
export CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda
export TENSORRT_DIR=/usr/local/TensorRT
export VCPKG_ROOT="$PWD/cpp/thirdparty/vcpkg"
export LIBCLANG_PATH=/usr/lib/llvm-18/lib
export CLANG_PATH=/usr/bin/clang

"$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics
cmake -S cpp -B cpp/build/linux-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_TOOLKIT_ROOT_DIR" \
  -DCUDAToolkit_ROOT="$CUDA_TOOLKIT_ROOT_DIR" \
  -DTENSORRT_DIR="$TENSORRT_DIR"
cmake --build cpp/build/linux-release
INFERTENSORRT_BIN_DIR="$PWD/cpp/build/linux-release" cargo build --release
```

Adjust the CUDA, TensorRT, and LLVM paths to match the installed locations.
`LIBCLANG_PATH` must name the directory containing `libclang.so`. For debug builds, use
`-DCMAKE_BUILD_TYPE=Debug`, build in `cpp/build/linux-debug`, and run `cargo
build` without `--release`. To use a system OpenCV install, add
`-DOpenCV_DIR=/path/to/opencv/cmake` to the CMake configure command; otherwise
vcpkg resolves OpenCV from the project manifest. At runtime, ensure CUDA and
TensorRT shared libraries are discoverable through the loader path (commonly
`LD_LIBRARY_PATH`).

## Run the Rust CLI

```powershell
cargo build
cargo run
```

On Linux, run `cargo run --release` after building with the script. For
separate Cargo builds, set `INFERTENSORRT_BIN_DIR` to the directory containing
`libinfertensorrt.so`.

The current CLI loads the TensorRT bridge and prints the selected backend. It
does not accept a model path or run inference; use the library API or the
face-detection example to create a runner and perform inference.

## Library API

Load the implemented backend, then create an inference instance for a model:

```rust
use std::path::PathBuf;
use rsinference::{Engine, EngineType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::load(EngineType::TensorRT)?;
    let model = PathBuf::from("models/version-RFB-640.onnx");
    let runner = engine.create_infer_instance(&model, None)?;

    println!("backend: {}", runner.engine_type());
    println!("input: {} {:?}", runner.input_name(0)?, runner.input_shape(0)?);
    println!("output: {} {:?}", runner.output_name(0)?, runner.output_shape(0)?);
    Ok(())
}
```

`create_infer_instance` accepts an optional backend JSON configuration string;
see [docs/tensorrt-config.md](docs/tensorrt-config.md) and
[docs/openvino-config.md](docs/openvino-config.md) for the keys each backend
accepts.
`InferInstance` also provides `inputs_info` and `outputs_info` (name, shape
and dtype of every model input/output as `TensorInfo`), `tensor_dtype`,
`json_config` (the runner's effective configuration, reusable as
`create_infer_instance`'s config), synchronous `infer`, `infer_async`, and
`get_results`. Inputs and outputs use the public
`rsinference::types::Tensor` and `Dtype` types. For a complete working example
that preprocesses images and consumes inference results, see
[`examples/facedetection`](examples/facedetection/README.md).

`infer` and `infer_async` return a `RequestId`; pass it to `get_results` to get
that request's outputs:

```rust
let first = runner.infer_async(&inputs_a)?;
let second = runner.infer_async(&inputs_b)?;
let outputs_b = runner.get_results(second)?; // any order
let outputs_a = runner.get_results(first)?;
```

Each id returns its own request's outputs exactly once, so one `InferInstance`
can be shared between threads and every thread still gets its own results.
Results that are never fetched stay in memory until the instance is dropped.

An `InferInstance<'e>` (and every `DeviceBuffer<'e>` it allocates) borrows the
`Engine` that created it, so the compiler guarantees the bridge library stays
loaded while they live, and `Engine::unload` only compiles once they are gone.
Share an instance between threads by reference inside `std::thread::scope`:

```rust
let runner = &runner;
std::thread::scope(|s| {
    for inputs in &batches {
        s.spawn(move || -> rsinference::InferResult<_> {
            let id = runner.infer(inputs)?;
            runner.get_results(id)
        });
    }
});
```

`std::thread::spawn` and `tokio::spawn` need `'static` values, so they cannot
take an instance. For a long-running server, run the inference workers in a
scope that lasts for the whole program and hand requests to them over a channel;
the channel's sender is `'static` and can go anywhere, including async tasks.

Tensor shapes use signed `i64` dimensions so dynamic or unresolved dimensions
reported by a backend (such as `-1`) are preserved.

### Device buffers

`infer` copies inputs from host memory and outputs back to it. With device
buffers the data stays where the backend works on it, so one model's output can
feed the next without a round trip through the host. `memory_caps()` says which
kinds an instance can allocate and import:

| Backend | Allocate | Import |
| --- | --- | --- |
| TensorRT | `Host` (pinned), `Cuda` | `Cuda` |
| OpenVINO on CPU | `Host` | `Host` |
| OpenVINO on GPU | `Host`, `OpenCL` | `Host`, `OpenCL` |

OpenVINO binds `Host` buffers at any offset; an `OpenCL` buffer can be bound to
a model input or output only at offset 0, because a `cl_mem` has no offset of
its own (uploads, downloads and copies accept any offset).

```rust
use rsinference::types::Dtype;
use rsinference::{BufferTensor, MemoryKind};

let mut input = runner.alloc_buffer(MemoryKind::Cuda, 3 * 480 * 640 * 4)?;
input.upload(0, &image_bytes)?;
let scores = runner.alloc_buffer(MemoryKind::Cuda, 17640 * 2 * 4)?;
let boxes = runner.alloc_buffer(MemoryKind::Cuda, 17640 * 4 * 4)?;

runner.infer_buffers(
    &[BufferTensor::new("input", Dtype::F32, vec![1, 3, 480, 640], &input)],
    &[
        BufferTensor::new("scores", Dtype::F32, vec![1, 17640, 2], &scores),
        BufferTensor::new("boxes", Dtype::F32, vec![1, 17640, 4], &boxes),
    ],
)?;
let scores = scores.to_vec()?; // only when the host needs it
```

`resolve_output_shapes` tells you the output shapes for given input shapes, so
output buffers can be sized first. `infer_buffers_async` and `copy_buffer_async`
return a `RequestId` for `wait` (or `get_results`, for host copies). A
`DeviceBuffer` frees its memory when dropped; dropping one that a queued request
still uses is safe. `MemoryKind::Host` buffers are pinned host memory.
`import_cuda_buffer`, `import_opencl_buffer` and `import_host_buffer` wrap memory
you own; `cuda_ptr` and `opencl_handle` hand a buffer's memory to your own CUDA or
OpenCL code. `create_infer_instance_on_cuda` runs a TensorRT model on your CUDA
device and stream, and `create_infer_instance_on_opencl` an OpenVINO model on your
OpenCL context and queue.

## Native library lookup

The bridge is loaded at runtime. `Bridge::load_default_backend()` checks next
to the current executable, then asks the platform loader to resolve the bare
library name (typically through `PATH`). You can also load a library by path
with `Bridge::load(path)` or by name with `Bridge::load_backend(name)`.
The public header `cpp/include/public/rsinference.h` is C-compatible and exports
`rs_inference_abi_version()`. The Rust loader checks ABI version 5 before
resolving the remaining bridge functions. The device-buffer functions are
optional: a bridge without them still loads, and `supports_buffers()` returns
false.

TensorRT's and OpenVINO's own DLLs/shared libraries must also be discoverable
by the process.
Set `PATH` (Windows) or the platform's library search path before starting the
application. On Windows, TensorRT and CUDA runtime DLLs usually need to be on
`PATH` or beside the executable; placing them only beside the bridge DLL is
not sufficient. For OpenVINO, add `runtime\bin\intel64\Release` and
`runtime\3rdparty\tbb\bin` (Windows) or `runtime/lib/intel64` and
`runtime/3rdparty/tbb/lib` (Linux) to the search path. Match the bridge,
application, vendor runtime, and system architecture.

## Face detection example

[`examples/facedetection`](examples/facedetection/README.md) is a webcam demo
using OpenCV and the included UltraFace RFB 640 ONNX model. It demonstrates
preprocessing, TensorRT inference, result handling, and drawing detections.
See [`models/README.md`](models/README.md) for model details and the example
README for build and runtime setup.

## Errors

The public error types are `EngineError` (bridge loading and runner creation),
`InferError` (inference and tensor operations), and `DataError` (malformed
native tensor data). They are non-exhaustive; downstream matches should include
a catch-all arm. Requests for ONNX Runtime currently return
`EngineError::UnsupportedBackend`. OpenVINO is implemented, but on a machine
where its bridge was not built, `Engine::load` returns `EngineError::BridgeLoad`.

## Testing

```bash
cargo test
```

Tests that run real inference need working hardware and drivers (an NVIDIA GPU
for TensorRT, a healthy CPU runtime for OpenVINO). They are marked ignored
unless the `hardware-tests` feature is enabled:

```bash
cargo test --features hardware-tests
```

On Windows, run with `-- --test-threads=1` as CI does. Outside CI, a hardware
test whose bridge cannot be loaded prints a hint and is skipped; when the `CI`
environment variable is set, a bridge that fails to load is a hard failure.
The C++ bridge has its own GoogleTest suite, run with
`ctest --test-dir cpp/build/<preset> --output-on-failure`.

## Continuous integration

`.github/workflows/develop.yml` runs on pushes to `develop` and on pull requests
to `develop` and `master`. On Ubuntu 24.04 and Windows Server 2022 it installs
the SDKs with `scripts/install-deps.*`, builds the C++ bridge and runs `ctest`,
uploads the bridge libraries as the `bridge-linux` / `bridge-windows`
artifacts, then builds and tests the Rust crate against them. GitHub-hosted
runners have no GPU, so the hardware tests stay ignored there.

To reproduce the CI jobs locally in Docker (the working tree, including
uncommitted changes, is mounted read-only):

```bash
scripts/docker-ci.sh [all|cpp|rust] [--memory 6g] [--cpus N]
```

```powershell
./scripts/docker-ci.ps1 -Job all   # Docker Desktop in Windows-containers mode
```

Bridge libraries produced by the container land in `scripts/docker-ci/out/bridge`.

## Releases

Pushing a tag matching `v*` (for example `v0.1.0`) runs
`.github/workflows/release.yml`. It reuses the full `develop.yml` pipeline
(bridge build, `ctest`, Rust build and tests on Linux and Windows), then
attaches one archive per platform, plus a `SHA256SUMS` file, to a GitHub
Release. Tags with a suffix, such as `v0.1.0-rc1`, are published as
pre-releases, and the release notes list the PRs merged since the previous tag.

The tag must be `v` followed by the `version` in `Cargo.toml` (and in
`version.txt`), because `build.rs` builds the download URL from the crate
version. A mismatched tag fails the workflow before anything is built. For a
release candidate, set the version to `0.1.0-rc3` first, then tag `v0.1.0-rc3`.

| Target | Archive |
| --- | --- |
| `x86_64-unknown-linux-gnu` | `rsinference-<tag>-x86_64-unknown-linux-gnu.tar.gz` |
| `x86_64-pc-windows-msvc` | `rsinference-<tag>-x86_64-pc-windows-msvc.zip` |

Each archive contains the prebuilt bridge libraries, the public C header, and
this README:

```text
rsinference-<tag>-<target>/
├── include/rsinference.h
├── lib/                    libinfertensorrt.so, libinferopenvino.so  (Linux)
│                           infertensorrt.dll,  inferopenvino.dll     (Windows)
└── README.md
```

No Rust binaries are shipped. The Rust library is used from the same tag as a
git dependency:

```toml
[dependencies]
rsinference = { git = "https://github.com/Subalzero/rsinference", tag = "v0.1.0" }
```

### Using the crate: prebuilt bridge download

You don't need to build the C++ bridge. When `cargo build` compiles
`rsinference` and no bridge is available locally, `build.rs`:

1. downloads `SHA256SUMS` and the archive for your target from the release
   `v<crate version>`,
2. checks the archive's SHA-256 against `SHA256SUMS` and refuses it on a
   mismatch,
3. unpacks it into Cargo's build directory (cached; later builds don't
   download again), and
4. copies the bridge libraries next to your executable, so `Engine::load`
   finds them.

Prebuilt bridges exist for `x86_64-unknown-linux-gnu` and
`x86_64-pc-windows-msvc`. If the download fails, the build still succeeds
with a warning, and the next build retries.

| Environment variable | Effect |
| --- | --- |
| `INFERTENSORRT_BIN_DIR` | Use the bridge libraries in this directory; no download |
| `RSINFERENCE_NO_DOWNLOAD=1` | Never download (offline or vendored builds) |
| `RSINFERENCE_RELEASE_URL` | Download from this URL instead of the GitHub Release, e.g. a mirror with the same archives and `SHA256SUMS` |

A local bridge build under `cpp/build/` (when working in this repository)
also skips the download. To supply the bridge manually, extract a release
archive and point `INFERTENSORRT_BIN_DIR` at its `lib` directory:

```bash
INFERTENSORRT_BIN_DIR=/path/to/rsinference-v0.1.0-x86_64-unknown-linux-gnu/lib cargo build
```

```powershell
$env:INFERTENSORRT_BIN_DIR = 'C:\path\to\rsinference-v0.1.0-x86_64-pc-windows-msvc\lib'
cargo build
```

`SHA256SUMS` comes from the same release as the archive, so it catches
corrupted or swapped downloads, not a release whose files were all replaced.
Turning on GitHub's immutable releases for the repository stops published
assets from being changed afterwards.

### What consumers must install

- **CUDA, TensorRT, and OpenVINO runtimes:** not included in the archives.
  Install them yourself (for example with `scripts/install-deps.*`) and make
  them discoverable as described in
  [Native library lookup](#native-library-lookup). On Linux, put their library
  directories on `LD_LIBRARY_PATH`.
- **`libclang`:** `bindgen` needs it to build the crate.

## License

MIT
