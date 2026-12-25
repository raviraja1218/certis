# Solver verification (step 2.4)

## Stretch test against the exact formula

| Law | Worst error | Target 2% |
|---|---|---|
| Neo-Hookean | 1.3e-08 | met |
| Yeoh | 2.0e-08 | met |
| Ogden | 6.6e-09 | met |

## Flap mesh against the finer mesh

10 random movements. The median change decides, as fixed before the check.

| Quantity | Median change | Worst change | Target 5% |
|---|---|---|---|
| Strain, 4 mm average | 7.7% | 10.6% | MISSED |
| Strain, 6 mm average | 4.9% | 6.8% | met |
| Gripper force | 1.9% | 6.7% | no target |

The 4 mm average missed the target, so the 6 mm fallback is used from here on.
Some movements still change by more than 5%, which is a stated limit of the simulator.
