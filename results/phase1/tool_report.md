# CERTIS tool report (step 1.2)

macOS 15.3.1 arm64, Python 3.12.16

| Where | Tool | Result | Detail | Decision |
|---|---|---|---|---|
| Python | SciPy sparse solve | pass | 3600 unknowns, relative error 9.1e-16 | Use it |
| Python | NumPy mesh | pass | 1200 points, 4320 tetrahedra, volume 24000.000 mm3 (replaces Gmsh) | Use it |
| Python | PyTorch CPU | pass | output (1200, 3), gradient (128, 30) | Use it |
| Python | PyTorch MPS | pass | CPU vs MPS: output 4.7e-07, gradient 3.5e-07 | Use it |
| Python | ONNX export | pass | PyTorch vs ONNX 3.1e-07, file 90 KB | Use it |
| Python | MuJoCo soft body | pass | 75 points, mean height 0.100 -> 0.021 m after 2500 steps, 0 warnings | Use it |
| Chrome | 3D automatic | pass | WebGPU, block visible: true | Use it |
| Chrome | 3D WebGL2 fallback | pass | WebGL2, block visible: true | Use it |
| Chrome | ONNX WASM | pass | relative error 4.2e-7, first run 29 ms | Use it |
| Chrome | ONNX WebGPU | pass | relative error 5.2e-7, first run 28 ms | Use it |
| Safari | 3D automatic | pass | WebGL2, block visible: true | Use it |
| Safari | 3D WebGL2 fallback | pass | WebGL2, block visible: true | Use it |
| Safari | ONNX WASM | pass | relative error 4.2e-7, first run 32 ms | Use it |
| Safari | ONNX WebGPU | fail | no WebGPU here, use WASM | ONNX WASM |

Gmsh is not installed: it loads a second OpenMP runtime beside PyTorch. The NumPy mesh replaces it.

## Versions

- numpy: 2.5.5
- scipy: 1.18.1
- torch: 2.16.0
- onnx: 1.24.0
- onnxscript: 0.7.2
- onnxruntime: 1.32.0
- mujoco: 4.2.0
- meshio: 5.3.5
- node: v24.24.0
- onnxruntime-web: 1.31.1
- three: 0.188.0
- vite: 8.4.6
