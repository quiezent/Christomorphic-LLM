# Round 5: the orders, the rows and the runs

Computed by the build that assembled this record from the round's `data.json` and each run's `train.json`.

The plan's 494 passages are 287 runs of the canon (207 passages are followed by their canon neighbour). Verses: 31,086, of which 23,145 in the Old Testament.

| Rows file | rows | tokens learned | places where the next verse is not the canon's next | rows holding such a place | last Old Testament run | verses more than a tenth of the Bible from their canon place | rows read when the state after the Old Testament is saved |
|---|---:|---:|---:|---:|---|---:|---:|
| chrono | 2,511 | 911,726 | 286 | 334 | Mal.1.1 to Mal.4.6 | 7,780 | 1,929 |
| blocks | 2,507 | 911,726 | 284 | 331 | Psa.96.1 to Psa.96.13 | 22,552 | 1,927 |
| blocks_s2 | 2,510 | 911,726 | 285 | 330 | Psa.82.1 to Psa.83.18 | 18,687 | 1,925 |

For comparison, round 4's two verse-by-verse scrambles (its `scrambled` arm) set 20,281 and 20,409 verses more than a tenth of the Bible from their canon place.

The canon's rows are round 4's (2,510 rows). Cross-reference pairs of round 4's set that a row of this round holds together: 1; pairs that the canon, the plan or a blocks arm reads within 50 rows of each other: 182. New Testament verses that pass R1's freshness test: 7,641.

| Run | recipe | matrices | learning rate | rows read, of | minutes | peak GB | stopped early |
|---|---|---:|---:|---|---:|---:|---|
| chrono run 1 | all | 238 | 0.0001 | 2,511 of 2,511 | 48.5 | 6.84 | no |
| chrono run 2 | all | 238 | 0.0001 | 2,511 of 2,511 | 48.6 | 6.84 | no |
| blocks run 1 | all | 238 | 0.0001 | 2,507 of 2,507 | 48.4 | 6.84 | no |
| blocks run 2 | all | 238 | 0.0001 | 2,510 of 2,510 | 48.5 | 6.84 | no |
| canon run 1 (trained again) | all | 238 | 0.0001 | 2,510 of 2,510 | 48.6 | 6.84 | no |
| canon run 2 (trained again) | all | 238 | 0.0001 | 2,510 of 2,510 | 48.7 | 6.84 | no |
| chrono run 1 | qkv | 102 | 0.0001 | 2,511 of 2,511 | 41.2 | 6.61 | no |
| chrono run 2 | qkv | 102 | 0.0001 | 2,511 of 2,511 | 41.9 | 6.61 | no |
| blocks run 1 | qkv | 102 | 0.0001 | 2,507 of 2,507 | 41.3 | 6.61 | no |
| blocks run 2 | qkv | 102 | 0.0001 | 2,510 of 2,510 | 41.3 | 6.61 | no |
| canon run 1 (trained again) | qkv | 102 | 0.0001 | 2,510 of 2,510 | 41.3 | 6.61 | no |
| canon run 2 (trained again) | qkv | 102 | 0.0001 | 2,510 of 2,510 | 41.4 | 6.61 | no |
