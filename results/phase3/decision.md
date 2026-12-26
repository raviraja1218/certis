# Decision after the pilot (step 3.5)

**Decision: go.** Phase 4 uses the ranges in `ranges.yaml`. Phase 5 builds the neural model.

## Results against the targets

| Question | Target | Result | |
|---|---|---|---|
| Runs that finish | at least 98% | 100% | met |
| Runs that tear | 10% to 40% | 33% | met |
| Neural error below linear error | at least 10% | 26% | met |
| Residual follows the true error | at least 0.5 | 0.58 | met |

## Why the residual result counts as borderline

The same code and data gave a correlation of 0.49 on a second computer, where only the network training
differed. Before this result was known, we agreed to use the fallback in either case. Five trainings show
the same: the correlation runs from 0.45 to 0.78, and the neural gain from 26% to 36%.

## What an average of 5 networks gives

| Quantity | Value |
|---|---|
| Neural error below linear error | 47% |
| Correlation, residual alone | 0.56 |
| Correlation, residual and ensemble spread | 0.67 |
| Highest strain only, residual alone | 0.53 |
| Highest strain only, residual and ensemble spread | 0.61 |

This check was made after the main test and used the same 30 test runs. It guides the design, but it is not
independent evidence. Phases 5 and 6 test it again on new data.

## What later phases must do

1. Phase 5 trains the correction with the 3 seeds of the contract and uses the average of the networks.
2. Phase 6 uses the residual and the ensemble spread together as its signal.
3. Phase 5 measures speed with all networks included, because several networks cost more time.
4. Phase 6 checks early whether the force mismatch finds a wrong material law. The pilot has only 16 such runs.
