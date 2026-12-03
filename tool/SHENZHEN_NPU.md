# Shenzhen 0526 on Dragon Q6A NPU

Target: Radxa Dragon Q6A, QCM6490/QCS6490, Hexagon HTP v68, Ubuntu 24.04.
The Python tool supports standalone model verification. RMCS also provides a
native C++ QNN detector backend, selected at build time as described below.

## Quantize on the host

Use a Python 3.12 virtual environment with `onnxruntime`, `onnx`,
`opencv-python-headless`, and `numpy`. The deployment was calibrated using 200
real frames from 25 local armor recordings; the generated `manifest.json`
records video names and frame indices. Calibration data is not an accuracy
validation set.

```sh
python shenzhen_npu.py extract --videos /path/to/recordings --frames 8 --output calibration
python shenzhen_npu.py quantize --model ../models/shenzhen-0526.onnx \
  --images calibration --output shenzhen-0526-htp.w8a8.onnx

# W8A16: same 8-bit weights, 16-bit integer activations (not FP16).
python shenzhen_npu.py quantize --model ../models/shenzhen-0526.onnx \
  --images calibration --activation-bits 16 --output shenzhen-0526-htp.w8a16.onnx
```

The tool uses QNN-compatible unsigned 8-bit weights and activations (W8A8 QDQ),
not signed INT8 tensors. The original FP16 source is promoted to FP32 before
calibration. Source ONNX files are not modified.

The three raw detection heads are exported instead of quantizing decoded pixel
coordinates and classification logits together. Anchor/grid decode and NMS run
on the CPU; the learned network runs on NPU. The 0526 anchors are hard-coded and
other model variants are rejected. The host decoder has been compared with the
original FP32 graph. Three 5x5 stride-one max pools are replaced by pairs of
3x3 max pools, preserving the floating-point operation. The graph is upgraded
from opset 11 to 13 so ONNX Runtime can quantize MaxPool instead of leaving
unsupported floating-point pooling on HTP.

Preprocessing matches `armor_detection.cpp` and `models/shenzhen.hpp`: no ROI,
aspect-preserving resize to 640x640, top-left placement with black bottom/right
padding, BGR to RGB, NCHW float32 divided by 255.

## Board environment

```sh
sudo apt-get install qnn-tools libqnn1 python3-venv
python3 -m venv ~/shenzhen-npu/.venv
```

Install the Linux aarch64 Python 3.12 `onnxruntime-qnn` wheel linked from
[Radxa QNN EP documentation](https://docs.radxa.com/en/dragon/q6a/app-dev/npu-dev/qnn-onnxrt-execution-provider),
plus `opencv-python-headless`. The verified setup uses ONNX Runtime QNN 1.23.2
and Ubuntu's QAIRT 2.49 packages. Board-side GitHub downloads may return HTTP
403; downloading the wheel on the host and copying it is an alternative.

## Run and verify

```sh
cd ~/shenzhen-npu
export ADSP_LIBRARY_PATH='/usr/share/qcom/qcm6490/Thundercomm/RB3gen2/dsp/cdsp;/usr/share/qcom/qcs6490/radxa/dragon-q6a/dsp/cdsp'
.venv/bin/python shenzhen_npu.py run \
  --model shenzhen-0526-htp.w8a8.onnx --image test.jpg \
  --backend /usr/lib/libQnnHtp.so --runs 100 --output npu-test
```

CPU fallback is disabled at session creation and runtime. The tool checks actual
profile events, requiring QNN execution and rejecting CPU execution. It writes
timings/detections to `npu-test.json`, decoded output to `npu-test.npy`, an
annotated image to `npu-test.jpg`, and an ONNX Runtime profiling JSON file.
Reported timing covers `session.run` only, with profiling enabled: it excludes
image loading, preprocessing, host decode and NMS, and is not end-to-end FPS.

W8A8 changes corner precision; passing a smoke image is not proof of acceptable
aiming accuracy. Validate corner errors, recall and classification on a separate
labeled set before using the model for robot control.

## Measured result (2026-12-03)

On `192.168.1.249`, 10 warmups + 100 measured runs with profiling:

- Mean 9.60 ms, median 9.72 ms, p95 11.90 ms (~104 network inferences/s).
- Initialization 1.77 s; profile recorded 110 QNN calls and no CPU calls.
- Model size: 2,026,522 bytes.
- SHA256: `ff4a6226d94a4a99d465ceaa61d232f71dcfa8c46d87df51d0400fc3244de55c`.
- DSP platform validator calculator test passed.
- The project smoke-test image yielded two FP32 detections but three W8A8
  detections, including an extra degenerate/duplicate candidate. Corners also
  shifted. **This artifact is a working NPU deployment, not an accuracy-approved
  replacement for the production detector.**

Artifacts are in `/home/radxa/shenzhen-npu/` on the board and
`RMCS/.cache/shenzhen-npu/` on the host. `npu-test.json` and `npu-test.jpg`
contain the measured report and annotated smoke-test result.

### W8A16 result

Using the same 200 calibration frames and the same board, W8A16 (UINT8 weights,
UINT16 activations) also passed with CPU fallback disabled. The quantizer
automatically upgraded the output graph to opset 21 for 16-bit QDQ support;
the board's QNN EP 1.23.2 successfully loaded and executed it.

| Metric | W8A8 | W8A16 |
| --- | ---: | ---: |
| Mean network inference (100 runs) | 9.60 ms | 18.59 ms |
| Median | 9.72 ms | 18.56 ms |
| P95 | 11.90 ms | 19.76 ms |
| Network inferences/s | 104.1 | 53.8 |
| Model bytes | 2,026,522 | 2,034,579 |
| Smoke-image detections (FP32: 2) | 3 | 2 |
| Matched corner mean displacement from FP32 | 11.22 px | 9.59 px |

Corner displacements are original-image pixel distances, matching each FP32
detection to the nearest detected center, on **one smoke image only**. They are
not ground-truth accuracy metrics. W8A16 removed the extra candidate on this
image but still has notable corner drift (maximum matched displacement 16.51 px).
It is not yet approved for robot aiming.

The W8A16 profile contains 110 QNN calls and no CPU calls. Model:
`shenzhen-0526-htp.w8a16.onnx`; results: `npu-w8a16-test.{json,jpg,npy}` in the
same board/host artifact directories. To reproduce, use the run command above
with `--model shenzhen-0526-htp.w8a16.onnx --output npu-w8a16-test`.

## Native RMCS cross-development

In the `rmcs-develop-full` development container (with ARM64 sysroot):

```sh
cd /workspaces/RMCS
bash .script/prepare-qnn-sysroot
bash .script/build-rmcs-cross --target-arch arm64 \
  --packages-up-to rmcs_auto_aim_v2 --cmake-args \
  -DBUILD_TESTING=OFF -DRMCS_AUTO_AIM_BACKEND=QNN \
  -DRMCS_QNN_MODEL=/workspaces/RMCS/.cache/shenzhen-npu/shenzhen-0526-htp.w8a16.onnx
```

ARM64 defaults to QNN; x86 defaults to the existing OpenVINO implementation.
Only one `ArmorDetection` implementation is compiled. The QNN build does not
require OpenVINO. `prepare-qnn-sysroot` installs matching ORT 1.23.2 headers and
ARM64 shared libraries; CMake installs the ORT runtime and selected model into
the output tree. The quantized model is an explicit build input, not regenerated
during compilation. Keep its calibration manifest and quantization report.

Output: `rmcs_ws/install-cross-arm64/`. `sync-remote` defaults to native `install/`;
for cross-builds set `RMCS_SYNC_SOURCE=/workspaces/RMCS/rmcs_ws/install-cross-arm64`
and choose an isolated `RMCS_SYNC_DESTINATION` first. Its defaults remain unchanged.

The QNN kernel overlays installed `share/rmcs_auto_aim_v2/detector-qnn.yaml`
onto the detector section. It preserves camera calibration, green-light filter,
tracker and control settings. The overlay selects QNN/W8A16; change thresholds,
ROI or backend path there for the QNN deployment. Do not edit `config.yaml`'s
OpenVINO model path expecting it to override the QNN overlay.

The board must have `qnn-tools libqnn1` installed. A runtime container needs:

```text
--device /dev/fastrpc-cdsp-secure
--device /dev/dma_heap/system
-v /path/to/selective-qnn-libs:/opt/qnn-host/lib:ro
-v /usr/lib/dsp:/usr/lib/dsp:ro
-v /usr/share/qcom:/usr/share/qcom:ro
```

Existing RMCS containers already expose `/dev`; the above documents the QNN
resources in addition to ordinary camera/USB requirements. Source `.script/qnn-env`
after the ROS/install setup to add the host QNN/FastRPC library paths and DSP
search paths. Do not replace the container's entire `/usr/lib` with host libraries.
The selective library directory contains the board's `libQnn*.so`,
`libcdsprpc.so*`, and required `libyaml-0.so.2*`, copied with symlinks dereferenced.
Do not add host libc/OpenCV libraries to the container's search path.
The host CDSP firmware/RPC service must be running. Never select a CPU QNN
backend: initialization rejects backend filenames other than `libQnnHtp.so` and
disables ONNX Runtime CPU fallback.

An installed offline test uses the **same C++ detector** as RMCS, without loading
robot hardware or enabling firing:

On the Q6A host, the helper prepares selective runtime libraries and starts an
isolated container with all required mounts:

```sh
bash /path/to/RMCS/.script/test-qnn-cross /path/to/install-cross-arm64 /path/to/test.jpg
```

Or, inside an appropriately configured container:

```sh
source /opt/ros/jazzy/setup.bash
source /path/to/install-cross-arm64/local_setup.bash
source /path/to/RMCS/.script/qnn-env
ros2 run rmcs_auto_aim_v2 qnn_detector_smoke \
  /path/to/install-cross-arm64/share/rmcs_auto_aim_v2/detector-qnn.yaml \
  /path/to/install-cross-arm64/share/rmcs_auto_aim_v2/shenzhen-0526-htp.w8a16.onnx \
  /path/to/test.jpg
```

This checks inference, preprocessing, decode, enum mapping, NMS, empty input,
and failed-reinitialization behavior. It writes `rmcs-qnn-profile*.json`; inspect
the actual provider events, not just the provider list. Full camera/PnP/tracker/
gimbal integration and labeled accuracy validation remain separate acceptance
steps. No plugin, internal data-flow or reset interfaces are changed.

### Native integration verification status

- ARM64 cross-build of `rmcs_auto_aim_v2` plus five dependencies succeeded.
- QNN detector and offline test passed clang-tidy; kernel overlay passed clang-tidy.
- The copied sysroot's absolute BLAS/LAPACK alternatives prevented executable
  linking; `toolchain.cmake` now adds the real BLAS/LAPACK directories to
  `-rpath-link`. Existing build caches may require clearing only the cached
  `CMAKE_EXE_LINKER_FLAGS` (`--cmake-args -UCMAKE_EXE_LINKER_FLAGS`) once.
- x86 OpenVINO build also succeeded (all four shared-library targets).
- Native ARM64 C++ smoke test passed in an isolated runtime container on the
  board: two BLUE INFANTRY_4 detections, mean 30.52 ms for preprocessing + network
  + decode + NMS over 100 runs (10 warmups, profiling enabled).
- `rmcs-qnn-profile_2026-12-03_20-54-10.json` recorded **110 QNN calls, zero CPU
  calls**. Empty input and failed-reinitialization clearing checks passed.
- Initial container device creation failed with `QNN_DEVICE_ERROR_INVALID_CONFIG`.
  The root cause was missing `/usr/lib/dsp` (board-specific FastRPC shell files),
  not model compatibility. Adding the read-only mount above fixed the DSP
  calculator self-test and native model inference. Connectivity briefly failed
  during diagnosis but recovered. No existing robot container was restarted.
- Camera/PnP/tracker/control acceptance has not been performed. Do not enable
  automatic shooting on the basis of this cross-build.
