# Tiny full chain (step 1.5)

Test of the tools only. Not a research result.

- points: 135
- tetrahedra: 384
- frames: 41
- solver_residual: 3.68e-14
- rigid_move_force: 7.92e-16
- largest_move_mm: 4
- largest_force_n: 0.00825
- network_vs_solver: 0.0424
- pytorch_vs_onnx: 3.25e-07

| Browser | Network | Relative error | Moving mesh |
|---|---|---|---|
| Chrome | wasm | 4.2e-07 | True |
| Chrome | webgpu | 4.2e-07 | True |
| Safari | wasm | 4.2e-07 | True |

STEP 1.5 PASSED
