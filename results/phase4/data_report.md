# Data check of data/v1 (step 4.5)

Every saved run was read again and compared with the locked list and with the physics.

| Set | Runs | Problems | Tears | Camera noise, mm | Force noise, N |
|---|---|---|---|---|---|
| train | 1000 | 0 | 334 (33%) | 0.500 | 0.0200 |
| val | 100 | 0 | 28 (28%) | 0.500 | 0.0202 |
| cal | 200 | 0 | 64 (32%) | 0.500 | 0.0201 |
| test | 200 | 0 | closed | 0.499 | 0.0201 |
| ood_material | 100 | 0 | closed | 0.500 | 0.0201 |
| ood_model | 100 | 0 | closed | 0.501 | 0.0201 |
| ood_shape | 100 | 0 | closed | 0.499 | 0.0202 |
| ood_noise | 100 | 0 | closed | 2.002 | 0.0999 |

Closed: tears of the test and out-of-range sets are not shown before steps 6.4 and 6.5.

## Problems found

- file missing: 0
- settings differ from the list: 0
- made with another solver: 0
- wrong array shapes: 0
- missing values: 0
- step without a solution: 0
- inverted tissue: 0
- clamp or gripper in the wrong place: 0
- strain does not fit the shape: 0
- force does not fit the shape: 0
- tear step does not fit the strain: 0
- note differs from the data: 0
- missing or extra runs: 0
- copies inside one set: 0
- copies between two sets, pilot included: 0
- sets with wrong sensor noise: 0
