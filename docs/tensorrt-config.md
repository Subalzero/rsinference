# TensorRT backend configuration

The TensorRT bridge (`infertensorrt`) takes an optional JSON object as the
`json_config` argument of `Engine::create_infer_instance` (or
`create_infer_instance_on_cuda`). Every key is optional; leave the config out,
or pass `None`, to use the defaults.

```rust
use rsinference::{Engine, EngineType};

let engine = Engine::load(EngineType::TensorRT)?;
let config = r#"{
    "n_contexts": 2,
    "device_id": 0,
    "timing_cache": "models/model.timing.cache"
}"#;
let instance = engine.create_infer_instance(&model_path, Some(config))?;
```

The model path must point to an ONNX file. The bridge parses it with the
TensorRT ONNX parser, builds an engine, and saves it next to the model (see
[Engine cache](#engine-cache)).

The source of truth is `load_config` in
[`cpp/src/tensorrt/tensorrtrunnerimpl.cpp`](../cpp/src/tensorrt/tensorrtrunnerimpl.cpp).

## Validation rules

- The config must be a JSON object. Anything else fails with
  `InvalidArguments`.
- A known key with the wrong type or an out-of-range value fails runner
  creation, and the error message names the key.
- Unknown keys are ignored. Check spelling: a misspelled key does nothing.
- Enum values are case-sensitive and use the TensorRT names without the `k`
  prefix (`"DETAILED"`, not `"kDETAILED"`). `builder_flags` is the one
  exception: it accepts both forms.

## Reading back the effective config

`InferInstance::json_config()` returns the configuration the runner actually
uses, with defaults filled in. It uses the same keys, so you can pass it back to
`create_infer_instance` to get an identical runner. Unset optional builder
settings are left out. `workspace_size` is reported as
`memory_pool_limits.WORKSPACE`.

## Runtime options

These options control how the runner executes. They do not change the built
engine, so they do not disable the engine cache.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `n_contexts` | integer ≥ 1 | `1` | Number of TensorRT execution contexts. Each context has its own CUDA stream and I/O buffers, so this is the number of requests that can run at the same time. Extra requests wait for a free context. |
| `device_id` | integer ≥ 0 | `0` | CUDA device for the engine, contexts, streams, and `Cuda` buffers. Creation fails if the device does not exist. With `create_infer_instance_on_cuda`, it must match the `device` argument (or be left out). |
| `cross_device_inputs` | `"reject"` \| `"copy"` | `"reject"` | What happens when an input `Cuda` buffer lives on a different device than `device_id`. `"reject"` fails the request. `"copy"` enables peer access and reads it across devices. |
| `cuda_graph` | bool | `true` | Capture each context's copy-in, execution, and copy-out as a CUDA graph and replay it while input shapes stay the same. A context whose engine cannot be captured falls back to plain `enqueueV3`. |
| `input_tensor_names` | string[] | model order | Fixes the order of inputs as seen through index-based APIs (`input_name(i)`, positional inputs). It must list every input of the engine exactly once. |
| `output_tensor_names` | string[] | model order | Same as above, for outputs. |
| `profile` | object | none | Optimization profile for dynamic inputs. See [Dynamic shapes](#dynamic-shapes). |
| `engine_file` | string | derived | Path of the serialized engine cache. See [Engine cache](#engine-cache). |
| `data_dirs` | string[] | `[]` | Extra directories to search for the ONNX model if it is not found at the given path. |

`batch_size` is rejected with an error. Put the batch dimension in each input
tensor's shape instead, and use `profile` if it varies.

### Dynamic shapes

Models with dynamic dimensions (`-1` in the ONNX graph) need an optimization
profile. Give `min`, `opt`, and `max` shapes for each dynamic input, keyed by
input name:

```json
{
  "profile": {
    "input": {
      "min": [1, 3, 480, 640],
      "opt": [4, 3, 480, 640],
      "max": [8, 3, 480, 640]
    }
  }
}
```

- Each shape is a non-empty array of integers, at most `Dims::MAX_DIMS` long.
- All three of `min`, `opt`, and `max` are required for every entry.
- At inference time, send fully concrete input shapes that fall within
  `min`..`max`. TensorRT is tuned for `opt`.
- Buffers for tensors with static shapes are allocated when the runner is
  created. Buffers for dynamic tensors grow on demand.

## Builder options

These options are applied to `IBuilderConfig` when the engine is built. Leaving
one out keeps TensorRT's own default.

**Setting any of these options turns off engine cache reuse.** See
[Engine cache](#engine-cache).

| Key | Type | Description |
| --- | --- | --- |
| `builder_flags` | string[] | `BuilderFlag`s to set. Accepted: `DEBUG`, `GPU_FALLBACK`, `REFIT`, `DISABLE_TIMING_CACHE`, `TF32`, `SPARSE_WEIGHTS`, `VERSION_COMPATIBLE`, `EXCLUDE_LEAN_RUNTIME`, `ERROR_ON_TIMING_CACHE_MISS`, `DISABLE_COMPILATION_CACHE`, `STRIP_PLAN`, `REFIT_IDENTICAL`, `WEIGHT_STREAMING`, `REFIT_INDIVIDUAL`, `STRICT_NANS`, `MONITOR_MEMORY`, `EDITABLE_TIMING_CACHE`, `DISTRIBUTIVE_INDEPENDENCE`. A `k` prefix (`kTF32`) is also accepted. |
| `builder_optimization_level` | integer 0–5 | Higher levels search more tactics, so builds take longer and engines may run faster. |
| `avg_timing_iterations` | integer ≥ 1 | Number of averaging iterations when timing tactics. |
| `max_aux_streams` | integer ≥ 0 | Maximum auxiliary streams TensorRT may use for parallel layers inside one inference. |
| `max_threads` | integer ≥ 1 | Maximum threads the builder may use. |
| `tactic_sources` | uint32 bitmask | Bitmask of `TacticSource` values. |
| `timing_cache` | string | Path of a timing cache file. It is loaded before the build if it exists and updated after the build. It speeds up rebuilds of the same or similar networks. |
| `profiling_verbosity` | `"NONE"` \| `"LAYER_NAMES_ONLY"` \| `"DETAILED"` | How much layer information is kept in the engine. |
| `engine_capability` | `"STANDARD"` \| `"SAFETY"` \| `"DLA_STANDALONE"` | Engine capability. |
| `hardware_compatibility_level` | `"NONE"` \| `"AMPERE_PLUS"` \| `"SAME_COMPUTE_CAPABILITY"` | Build an engine that runs on other GPU architectures, possibly slower. |
| `runtime_platform` | `"SAME_AS_BUILD"` \| `"WINDOWS_AMD64"` | Target platform of the engine. |
| `tiling_optimization_level` | `"NONE"` \| `"FAST"` \| `"MODERATE"` \| `"FULL"` | Effort spent on tiling optimizations. |
| `tiling_l2_limit` | integer ≥ 0 (bytes) | L2 cache limit used for tiling. |
| `preview_features` | object of `name: bool` | Enable or disable preview features. Accepted: `ALIASED_PLUGIN_IO_10_03`, `RUNTIME_ACTIVATION_RESIZE_10_10`. |
| `plugins_to_serialize` | string[] | Plugin library paths to serialize into the engine. |
| `workspace_size` | integer ≥ 0 (bytes) | Shorthand for `memory_pool_limits.WORKSPACE`. |
| `memory_pool_limits` | object of `pool: bytes` | Memory pool limits. Pools: `WORKSPACE`, `DLA_MANAGED_SRAM`, `DLA_LOCAL_DRAM`, `DLA_GLOBAL_DRAM`, `TACTIC_DRAM`, `TACTIC_SHARED_MEMORY`. |

### DLA

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `dla_core` | integer | `-1` | DLA core to run the network on. `-1` means no DLA. |
| `allow_gpu_fallback` | bool | `true` | Let layers that DLA cannot run fall back to the GPU. |
| `default_device_type` | `"GPU"` \| `"DLA"` | TensorRT default | Default device for layers. |
| `layer_device_types` | object of `layer: "GPU" \| "DLA"` | none | Per-layer device overrides. Creation fails if a layer name is not in the network. |

### Precision flags (no effect)

`int8`, `fp16`, and `bf16` (booleans, default `false`) are accepted for
compatibility, but they do not change precision. TensorRT 11 always builds
strongly typed networks, so each tensor's precision comes from the ONNX graph.
To run in FP16, export the model in FP16. Setting any of these still counts as a
builder override and disables cache reuse.

## Engine cache

Building a TensorRT engine can take a long time, so the bridge saves the built
engine and reuses it on later runs.

- **Path:** `<model without extension>.engine` for static models, or
  `<model>.dynamic-<profile hash>.engine` when `profile` is set. A different
  profile produces a different file, so an engine built for other shape ranges
  is never reused. Set `engine_file` to use your own path.
- **Saving:** every successful build writes the engine to that path,
  overwriting any existing file.
- **Reuse:** the cache is loaded only when **no builder option** is set. That
  means none of the options under [Builder options](#builder-options),
  [DLA](#dla) (except leaving `dla_core` at `-1` and `allow_gpu_fallback` at
  `true`), or the precision flags. The cache file stores no record of the
  options it was built with, so the bridge rebuilds instead of risking a
  mismatched engine.
- **Invalidation:** the bridge does not check whether the ONNX file or the
  TensorRT version changed. Delete the `.engine` file after changing the model
  or upgrading TensorRT.

If you use builder options and want fast startup, set `timing_cache`. The
engine is still rebuilt, but tactic timing is reused.

## Examples

Several concurrent requests on the second GPU, with CUDA graphs off:

```json
{ "n_contexts": 4, "device_id": 1, "cuda_graph": false }
```

Dynamic batch with a timing cache and a larger workspace:

```json
{
  "profile": {
    "input": { "min": [1, 3, 224, 224], "opt": [8, 3, 224, 224], "max": [16, 3, 224, 224] }
  },
  "timing_cache": "cache/model.timing",
  "workspace_size": 2147483648,
  "builder_optimization_level": 4
}
```

Fixed I/O order, so index-based APIs do not depend on the ONNX export:

```json
{ "input_tensor_names": ["input"], "output_tensor_names": ["scores", "boxes"] }
```
