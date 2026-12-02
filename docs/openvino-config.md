# OpenVINO backend configuration

The OpenVINO bridge (`inferopenvino`) takes an optional JSON object as the
`json_config` argument of `Engine::create_infer_instance` (or
`create_infer_instance_on_opencl`). Every key is optional; leave the config out,
or pass `None`, to run on the CPU with the defaults.

```rust
use rsinference::{Engine, EngineType};

let engine = Engine::load(EngineType::OpenVINO)?;
let config = r#"{
    "device": "GPU",
    "performance_mode": "THROUGHPUT",
    "num_infer_requests": 4,
    "cache_dir": "cache/openvino"
}"#;
let instance = engine.create_infer_instance(&model_path, Some(config))?;
```

The model path is passed to `ov::Core::read_model`, so it can be an OpenVINO IR
`.xml` file or any other format OpenVINO reads, such as `.onnx`.

Most keys map directly to an OpenVINO compile property passed to
`ov::Core::compile_model`. Whether a device supports a property depends on the
device plugin. An unsupported property fails runner creation with the error
OpenVINO reports.

The source of truth is `parse_config` in
[`cpp/src/openvino/openvinorunnerimpl.cpp`](../cpp/src/openvino/openvinorunnerimpl.cpp)
and the `OpenVINORunner` constructor in
[`cpp/src/openvino/openvinorunner.cpp`](../cpp/src/openvino/openvinorunner.cpp).

## Validation rules

- The config must be a JSON object. Anything else fails with
  `InvalidArguments`.
- A known key with the wrong type or an out-of-range value fails runner
  creation, and the error message names the key.
- Unknown top-level keys are ignored. Check spelling: a misspelled key does
  nothing. To pass a property this bridge has no key for, use
  [`compile_properties`](#compile_properties).
- Enum values are case-sensitive and match OpenVINO's names (`"LATENCY"`,
  `"f16"`).

## Reading back the effective config

`InferInstance::json_config()` returns the configuration the runner uses, with
defaults filled in (`device`, `num_infer_requests`, `performance_mode`,
`inference_precision`). It uses the same keys, so you can pass it back to
`create_infer_instance` to get an identical runner. Unset optional properties
are left out.

## Model and device

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `device` | string | `"CPU"` | OpenVINO device name: `CPU`, `GPU`, `GPU.0`, `GPU.1`, `NPU`, `AUTO`, `HETERO:GPU,CPU`, `MULTI:...`, and so on. With `create_infer_instance_on_opencl` the default is `"GPU"`, and you may set it to another GPU such as `"GPU.1"`. |
| `model_weights_path` | string | beside the XML | Path to the `.bin` weights file, when it is not next to the `.xml` with the same name. |
| `num_infer_requests` | uint32 | `0` | Number of infer requests the runner creates, which is the number of requests that can run at the same time. `0` uses the compiled model's `optimal_number_of_infer_requests`. |

Buffers of kind `OpenCL` are only available when `device` is a GPU (`GPU` or
`GPU.N`).

## Performance hints

| Key | Type | Default | OpenVINO property |
| --- | --- | --- | --- |
| `performance_mode` | `"LATENCY"` \| `"THROUGHPUT"` \| `"CUMULATIVE_THROUGHPUT"` | `"LATENCY"` | `ov::hint::performance_mode` |
| `inference_precision` | `"f32"` \| `"f16"` \| `"bf16"` | `"f32"` | `ov::hint::inference_precision` |
| `execution_mode` | `"PERFORMANCE"` \| `"ACCURACY"` | plugin default | `ov::hint::execution_mode` |
| `model_priority` | `"LOW"` \| `"MEDIUM"` \| `"HIGH"` | plugin default | `ov::hint::model_priority` |
| `performance_hint_num_requests` | uint32 | plugin default | `ov::hint::num_requests` |

- `LATENCY` gives each request the whole device. It is fastest for one call at
  a time.
- `THROUGHPUT` splits the device into streams for many concurrent requests.
  Pair it with a higher `num_infer_requests` (or leave that at `0`) and submit
  requests with `infer_async`.
- `CUMULATIVE_THROUGHPUT` is for `AUTO`/`MULTI` devices: it uses all selected
  devices together.
- `inference_precision` defaults to `f32` here, which is more accurate than
  some plugins' own default (the GPU plugin uses `f16`). Set `"f16"` on GPU for
  speed.
- `performance_hint_num_requests` limits how many parallel requests the
  `THROUGHPUT` hint plans for. It is not the same as `num_infer_requests`, which
  is how many requests the runner actually creates.

## Threading and scheduling

| Key | Type | OpenVINO property |
| --- | --- | --- |
| `num_streams` | integer ≥ 0, `"AUTO"`, or `"NUMA"` | `ov::num_streams` |
| `inference_num_threads` | integer ≥ 1 | `ov::inference_num_threads` |
| `compilation_num_threads` | integer ≥ 1 | `ov::compilation_num_threads` |
| `scheduling_core_type` | `"ANY_CORE"` \| `"PCORE_ONLY"` \| `"ECORE_ONLY"` | `ov::hint::scheduling_core_type` |
| `enable_cpu_pinning` | bool | `ov::hint::enable_cpu_pinning` |
| `enable_hyper_threading` | bool | `ov::hint::enable_hyper_threading` |

These are mostly CPU plugin settings. An explicit `num_streams` overrides the
stream count that `performance_mode` would choose.

## Profiling and caching

| Key | Type | OpenVINO property |
| --- | --- | --- |
| `enable_profiling` | bool | `ov::enable_profiling` |
| `cache_dir` | string | `ov::cache_dir` |

`cache_dir` turns on OpenVINO's model cache. The first run compiles the model
and stores the result in that directory, and later runs load it, which can cut
startup time a lot (especially on GPU). OpenVINO keys the cache on the model,
device, and properties, so changing any of them compiles again.

## `compile_properties`

An object of extra properties passed straight to `compile_model`. Use it for
any common, device-specific, or newer OpenVINO property this bridge has no key
for. Values must be strings, numbers, or booleans. The names are OpenVINO
property names as strings:

```json
{
  "device": "CPU",
  "compile_properties": {
    "CPU_DENORMALS_OPTIMIZATION": true,
    "KV_CACHE_PRECISION": "u8"
  }
}
```

If a key in `compile_properties` sets the same property as one of the named
keys above (for example `"PERFORMANCE_HINT"` and `performance_mode`), the named
key wins. Since `performance_mode` and `inference_precision` always have a
value, they always override `PERFORMANCE_HINT` and `INFERENCE_PRECISION_HINT`
here.

## Examples

Low-latency CPU with a fixed thread count:

```json
{ "device": "CPU", "performance_mode": "LATENCY", "inference_num_threads": 4 }
```

GPU throughput in FP16 with the model cache:

```json
{
  "device": "GPU",
  "performance_mode": "THROUGHPUT",
  "inference_precision": "f16",
  "num_infer_requests": 4,
  "cache_dir": "cache/openvino"
}
```

Let OpenVINO pick the device:

```json
{ "device": "AUTO", "performance_mode": "CUMULATIVE_THROUGHPUT" }
```
