# rsinference documentation

## Backend configuration

Each backend takes an optional JSON object as the `json_config` argument of
`Engine::create_infer_instance`. The keys differ per backend:

- [TensorRT configuration](tensorrt-config.md): execution contexts, CUDA
  device, dynamic shape profiles, builder options, and the engine cache.
- [OpenVINO configuration](openvino-config.md): device selection, performance
  hints, threading, the model cache, and raw compile properties.

Both backends follow the same rules:

- The config must be a JSON object. Invalid JSON, or a known key with the wrong
  type or value, fails runner creation with `InvalidArguments`.
- Unknown keys are ignored.
- `InferInstance::json_config()` returns the effective configuration with
  defaults filled in, using the same keys, so it can be passed back to
  `create_infer_instance`.
