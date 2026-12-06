# Standalone C++ inference

This independent CMake project runs an ONNX model with the kernels registered
by `onnx-light-cpu`. With no argument, it creates and runs a small `Abs` model.
It can also load a compatible ONNX file with one FLOAT input of shape `[4]`
and one FLOAT output:

```bash
cmake -S examples/cpp/standalone_inference -B build-standalone \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="/path/to/onnx-light-cpu-cpp;/path/to/onnx-light-cpp"
cmake --build build-standalone --config Release
ctest --test-dir build-standalone -C Release --output-on-failure
```

To run with a model file, pass `model.onnx` to
`build-standalone/onnx_light_cpu_inference` (or
`build-standalone/Release/onnx_light_cpu_inference.exe` with Visual Studio).

Point CMake at the extracted `onnx-light-cpu` and `onnx-light` C++ release
archives for your platform. Use the `onnx-light` SDK version pinned in
`pyproject.toml` at the `onnx-light-cpu` release tag. The two SDKs are packaged
separately: `find_package(onnx_light_cpu CONFIG REQUIRED)` loads the
`onnx_light` dependency and exposes `onnx_light_cpu::lib_onnx_light_cpu_kernels`.
Install the OpenSSL development libraries for your target architecture if the
`onnx_light` package cannot find OpenSSL.
For source installs, build `onnx-light-cpu` with
`-DONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON`; the SDKs can also share a prefix.

The executable exercises kernel, shape, and pattern registration and verifies
both the numerical output and that `onnx_light_cpu::Abs` handled the model node.
