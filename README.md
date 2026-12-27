# CERTIS

**[Open the interactive 3D website](https://raviraja1218.github.io/certis/)**

A robot gripper lifts simulated soft tissue. CERTIS studies whether a fast tissue model can notice
when its own prediction may be wrong, so that the robot can slow down or stop before the tissue tears.

By Ravi Raja. Simulation only. Not a medical device. Not for clinical use.

## What exists today

| Part | State |
|---|---|
| Physics solver for soft tissue, with three material laws | Built and checked |
| Dataset of 1,900 simulated lifts with a tear rule and noisy sensors | Complete |
| Fast tissue model | Complete, 28.9 times faster than the solver |
| Safety margin on tissue strain | Complete, holds in 92.5% of 200 unseen lifts (target 83 to 96%) |
| Website with 3D replays, linked charts, results and limits | Complete |
| Controller that acts on the margin, and its comparison with simpler methods | Not built yet |

No controller exists yet, so nothing here shows that CERTIS prevents tears. When the tissue follows another
material law, the margin holds in only 65% of the lifts and misses its target of 85%. The website lists all
results next to their targets, and the limits.

## How the results are protected

- `results/phase1/contract.yaml` holds the targets and fallbacks. They were written before the results.
- Finished folders are locked. `python tools/lock.py verify` compares their file fingerprints.
- The numbers in the text of the website come from the locked files through `export/early_results.py`.

## Folders

| Folder | Content |
|---|---|
| `sim` | Mesh, material laws, solver, strain and sensors |
| `data` | Making the simulated lifts |
| `model` | Fast model, its frozen weights and the pilot test |
| `certify` | Physics check, warning signals, safety margin and its tests |
| `results` | Locked results of every finished phase |
| `export` | Files and numbers for the website |
| `web/early` | The website |
| `tests` | Automatic tests |

## Run the website

You need Node.js.

```bash
cd web/early
npm install
npm run dev
```

## Make the pilot data again

The large run files are not in this repository. This makes them again from the same seeds:

```bash
python -m data.generate pilot_v1
```

The full dataset takes a few hours:

```bash
python -m data.make_v1 4.2
python -m data.make_v1 4.3
python -m data.make_v1 4.4
```

The recorded computing times will differ, so the lock check then reports files in `data` as changed.
The full test suite needs these run files.

## License

Code: [MIT](LICENSE). Result files and simulated data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
