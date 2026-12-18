# Performance Optimizations for Hornet YOLO Inference

This document describes the performance optimizations implemented to improve inference speed on Raspberry Pi Zero (ARM64 Cortex-A53).

## Summary Table

| ID | Optimization | Est. Impact | Files Modified |
|----|--------------|-------------|----------------|
| OPT-1 | Enable XNNPACK Delegate | 2-4x faster inference | `yoloinference.hpp`, `yoloinference.cpp` |
| OPT-2 | Enable Multi-threading | 1.5-2x faster inference | `yoloinference.cpp` |
| OPT-3 | Use INT8 Quantized Model | 2-3x faster + less memory | Documentation only (model export) |
| OPT-4 | Eliminate Redundant Memory Copy | 10-20% faster preprocessing | `yoloinference.cpp` |
| OPT-5 | Switch to Release Build | 20-40% faster overall | `CMakeLists.txt` |
| OPT-6 | Fuse BGR-to-RGB with Letterbox | 15-25% faster preprocessing | `yoloinference.cpp`, `helperfuncs.hpp/cpp`, `main.cpp` |
| OPT-7 | Optimize NMS Algorithm | Minor improvement (post-process) | `helperfuncs.cpp` |
| OPT-8 | Double-buffered Camera Pipeline | Hides capture latency | `main.cpp` |
| OPT-9 | Pre-allocate Output Buffers | Reduces allocations | `yoloinference.hpp`, `yoloinference.cpp` |
| OPT-10 | ARM NEON Compiler Flags | Better SIMD codegen | `CMakeLists.txt` |

---

## Detailed Descriptions

### OPT-1: Enable XNNPACK Delegate

**Problem**: The XNNPACK delegate library was linked but never enabled in the inference code.

**Solution**: Added XNNPACK delegate initialization in `YoloInference` constructor. XNNPACK provides highly optimized implementations of neural network operators for ARM processors.

**Configuration**: 
- Number of threads configurable via `numThreads` parameter (default: 4)
- Delegate is automatically applied to compatible operations

**Code marker**: `// [OPT-1]`

---

### OPT-2: Enable Multi-threading

**Problem**: TensorFlow Lite interpreter was running single-threaded by default.

**Solution**: Set interpreter thread count to utilize all available CPU cores on Cortex-A53.

**Configuration**: Uses same thread count as XNNPACK delegate for consistency.

**Code marker**: `// [OPT-2]`

---

### OPT-3: Use INT8 Quantized Model

**Problem**: Float32 models require 4x more memory bandwidth and cannot leverage quantized SIMD operations.

**Solution**: The code already supports uint8 input tensors. To use this optimization:
1. Export your YOLO model with full INT8 post-training quantization
2. Use a representative dataset for calibration
3. The inference code will automatically detect and use the optimized uint8 path

**Note**: This is a model-level optimization, not a code change.

**Code marker**: `// [OPT-3]`

---

### OPT-4: Eliminate Redundant Memory Copy

**Problem**: In the float32 preprocessing path, data was:
1. Converted to float in a temporary `cv::Mat`
2. Then copied via `memcpy` to the TFLite input tensor

**Solution**: Create the `cv::Mat` wrapper directly on top of the TFLite input tensor buffer, eliminating the intermediate allocation and copy.

**Impact**: Saves ~4.7MB allocation and one full tensor copy per frame.

**Code marker**: `// [OPT-4]`

---

### OPT-5: Switch to Release Build

**Problem**: Build was configured for Debug mode with `-O0` (no optimization).

**Solution**: Changed default build type to Release, which enables `-O2` optimization.

**Code marker**: `// [OPT-5]`

---

### OPT-6: Fuse BGR-to-RGB with Letterbox

**Problem**: Color conversion (BGR to RGB) was performed before letterbox resize, and the `run()` method required RGB input, causing extra conversion overhead.

**Solution**: 
- Modified `run()` to accept BGR input directly
- Added `letterboxBGR()` variant that handles BGR images
- When input size matches model size (640x640), skip letterbox resize entirely
- Perform color conversion during tensor copy for optimal cache utilization

**Code marker**: `// [OPT-6]`

---

### OPT-7: Optimize NMS Algorithm

**Problem**: Original NMS had O(n^2) complexity with redundant comparisons.

**Solution**:
- Skip already-suppressed boxes in inner loop
- Start inner loop from `i+1` instead of beginning (avoid redundant symmetric comparisons)
- Early termination when possible

**Code marker**: `// [OPT-7]`

---

### OPT-8: Double-buffered Camera Pipeline

**Problem**: Sequential capture-process-capture-process loop leaves camera idle during inference.

**Solution**: Implemented double-buffered pipeline with:
- Dedicated capture thread that continuously grabs frames
- Frame queue with mutex protection
- Main thread processes while capture happens in parallel
- Configurable via `USE_PIPELINE_CAPTURE` define

**Note**: Can be disabled by commenting out `#define USE_PIPELINE_CAPTURE` in `main.cpp`.

**Code marker**: `// [OPT-8]`

---

### OPT-9: Pre-allocate Output Buffers

**Problem**: `std::vector<Detection>` was reallocated every frame during output parsing.

**Solution**: 
- Moved detection buffers to class members
- Use `reserve()` to pre-allocate expected capacity
- Use `clear()` instead of reallocation between frames

**Code marker**: `// [OPT-9]`

---

### OPT-10: ARM NEON Compiler Flags

**Problem**: Compiler may not fully utilize ARM NEON SIMD instructions.

**Solution**: Added `-march=armv8-a+simd` and `-ftree-vectorize` flags to Release build for better auto-vectorization of loops.

**Code marker**: `// [OPT-10]`

---

## Usage Notes

### Enabling/Disabling Pipeline Mode

The double-buffered pipeline (OPT-8) can be toggled:

```cpp
// In main.cpp - comment out to disable
#define USE_PIPELINE_CAPTURE
```

### Thread Configuration

Thread count can be adjusted in `YoloInference` constructor:

```cpp
YoloInference inference("model.tflite", 4);  // 4 threads
```

### Recommended Model Export Settings

For best performance with these optimizations:
1. Use INT8 quantization with representative dataset
2. Export with YOLO26 end-to-end format (includes NMS) to skip software NMS
3. Target input size 640x640 to skip letterbox resize

---

## Performance Measurement

The code includes built-in timing measurement via `Timings` struct:
- `preprocessMs`: Letterbox + normalization + tensor copy
- `inferenceMs`: TFLite `Invoke()` call
- `postprocessMs`: Output parsing + NMS
- `totalMs`: End-to-end latency

Enable detailed timing output by uncommenting lines in `main.cpp:76-78`.
