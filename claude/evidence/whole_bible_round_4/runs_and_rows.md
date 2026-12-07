# Round 4: the rows and the ten runs

Computed by the build that assembled this record from the round's `data.json` and each run's `train.json`. `context tokens`: the tokens of the verses read before the verses a row learns, which carry no loss.

| Rows file | rows | words learned | tokens learned | context tokens a row (median; fifth percentile) | rows read when the state after Deuteronomy, Malachi, John is saved |
|---|---:|---:|---:|---|---|
| canon | 2,510 | 724,215 | 911,726 | 127; 98 | 476, 1,929, 2,193 |
| scrambled | 2,509 | 724,215 | 911,726 | 127; 98 | 487, 1,927, 2,200 |
| scrambled_s2 | 2,510 | 724,215 | 911,726 | 127; 98 | 485, 1,927, 2,201 |
| stories | 2,510 | 724,215 | 912,317 | 116; 78 | 476, 1,929, 2,193 |

Verses: 31,086. Verses read at the three states: 5,852, 23,145, 26,913.

| Run | recipe | matrices | learning rate | rows read, of | minutes | peak GB | stopped early |
|---|---|---:|---:|---|---:|---:|---|
| canon run 1 | all | 238 | 0.0001 | 2,510 of 2,510 | 47.9 | 6.84 | no |
| canon run 2 | all | 238 | 0.0001 | 2,510 of 2,510 | 47.9 | 6.84 | no |
| scrambled run 1 | all | 238 | 0.0001 | 2,509 of 2,509 | 47.9 | 6.84 | no |
| scrambled run 2 | all | 238 | 0.0001 | 2,510 of 2,510 | 47.8 | 6.84 | no |
| stories run 1 | all | 238 | 0.0001 | 2,510 of 2,510 | 47.1 | 6.84 | no |
| canon run 1 | qkv | 102 | 0.0001 | 2,510 of 2,510 | 40.9 | 6.61 | no |
| canon run 2 | qkv | 102 | 0.0001 | 2,510 of 2,510 | 40.9 | 6.61 | no |
| scrambled run 1 | qkv | 102 | 0.0001 | 2,509 of 2,509 | 40.9 | 6.61 | no |
| scrambled run 2 | qkv | 102 | 0.0001 | 2,510 of 2,510 | 40.9 | 6.61 | no |
| stories run 1 | qkv | 102 | 0.0001 | 2,510 of 2,510 | 40.4 | 6.66 | no |
