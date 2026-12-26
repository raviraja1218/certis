# Model card: CERTIS fast tissue model, version 1

Frozen in step 5.5. Trained on 1,000 simulated lifts, chosen with 100 validation lifts. The test, calibration and
out-of-range sets were not read. Simulation only. Not a medical device. Not for clinical use.

## What it does

It predicts the shape and strain of a soft tissue flap, 80 x 50 mm, that is clamped at one edge and moved by a gripper.

- Inputs: gripper movement, grip place, thickness, shear modulus and Poisson ratio.
- Outputs: position of 1,200 points and the averaged strain in the attachment band.
- Method: 24 main shapes, 72 finer shapes from the average of 3 networks, and a search for the lowest elastic energy on
  300 of 4,320 tetrahedra. A small network gives the first guess.
- Five more networks estimate shear modulus and Poisson ratio, with uncertainty, from noisy camera points and force.

## Results on the 100 validation lifts

| Quantity | Result | Target |
|---|---|---|
| Shape error, 24 main shapes alone | 2.58% | below 5% |
| Strain error of the networks compared with main shapes alone | 83% lower | at least 10% lower |
| Speed compared with the solver, per gripper step | 28.9 times faster (8.5 ms) | at least 10 times |
| Stiffness error, median | 2.2% | below 15% |
| Exported networks, PyTorch and ONNX, largest relative difference | 1.3e-05 | below 1e-4 |

Final fast model: shape error 0.74%, median strain error 0.0046, 5% of lifts above 0.0130.
Main shapes alone: strain error 0.0255. Differences between walking to the last step and jumping there: at most 0.0019 mm.

## Limits

- It always assumes a Neo-Hookean material. Tissue with another law is predicted wrongly without a warning from this model.
- It is only trained inside the ranges of `results/phase3/ranges.yaml`: thickness 4 to 8 mm, shear modulus 2 to 15 kPa.
- Validation lifts were also used to choose settings, so these numbers can be slightly too good. The test set is opened in step 6.4.
- Early in a lift the force is small, and the stiffness estimate can be far off.
- The predicted uncertainty of the stiffness is not calibrated. Phase 6 sets the safety margin.

## Files

`basis.npz` shapes, `correction.pt` three networks, `elements.npz` chosen tetrahedra, `stepper.pt` first guess,
`encoder_1.pt` to `encoder_5.pt` stiffness networks. The `.onnx` files hold the same networks for the browser.
