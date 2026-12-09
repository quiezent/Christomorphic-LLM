# Round 5 after the runs: K and Km taken apart

Computed by the build that assembled this record, from the round's kept readings (`order_after.py kept`, the losses of every verse, which are not published) and base's loss on every verse. Nothing here was fixed before the runs, and nothing here is read by a rule: every line is shown. K reads the canon's own rows, Km the plan's own rows; `mid` is, verse by verse, the mean of the plan-against-the-canon contrast on the two row sets (the reading that `order_after.py tables` calls "with neither arm favoured"). Signs as in those tables: above zero, the plan's models (chrono) expect the verse more than the canon's. Nats per verse. Intervals are 95%, chapters resampled; their random draws are this build's own, so an interval's ends can differ from those tables' in the last place.

## At the state after the Old Testament (K1, K1m)

Verses read by both K and Km: 20603; with the same verses before them in both rows (one example in both readings): 7649; cut differently: 12954.

| Part | verses both read | share | same example | share |
|---|---:|---:|---:|---:|
| Law | 5837 | 28% | 3155 | 41% |
| History | 6284 | 31% | 1785 | 23% |
| Poetry and Wisdom | 3216 | 16% | 976 | 13% |
| Prophets | 5266 | 26% | 1733 | 23% |

### Recipe all

| Reading | verses | run 1 | run 2 | floor | the word |
|---|---:|---|---|---:|---|
| mid (K and Km together) | 20603 | +0.165 (+0.064 to +0.266) | +0.269 (+0.156 to +0.379) | 0.135 | above zero |
| K (the canon's rows) | 20960 | -0.037 (-0.133 to +0.060) | +0.051 (-0.056 to +0.159) | 0.124 | not shown |
| Km (the plan's rows) | 20998 | +0.353 (+0.244 to +0.457) | +0.458 (+0.344 to +0.572) | 0.134 | above zero |
| mid, same example | 7649 | +0.021 (-0.138 to +0.189) | +0.134 (-0.031 to +0.306) | 0.115 | not shown |
| mid, cut differently | 12954 | +0.251 (+0.122 to +0.382) | +0.349 (+0.211 to +0.489) | 0.146 | above zero |
| mid, same example without Job | 7047 | +0.248 (+0.120 to +0.371) | +0.384 (+0.253 to +0.515) | 0.125 | above zero |

Two runs of one arm on mid's verses (run 2's mean loss minus run 1's, the two row sets averaged): canon -0.031, chrono -0.135, blocks -0.188.

mid by part of the Bible: run 1, run 2 | on the canon's rows (K) | on the plan's rows (Km) | the same-example verses of the part only (how many):

| Part | verses | mid | on the canon's rows | on the plan's rows | same example |
|---|---:|---|---|---|---|
| Law | 5837 | +0.124, +0.180 | -0.003, +0.049 | +0.250, +0.311 | (3155) +0.065, +0.167 |
| History | 6284 | +0.870, +0.980 | +0.595, +0.681 | +1.144, +1.279 | (1785) +0.613, +0.662 |
| Poetry and Wisdom | 3216 | -1.091, -1.168 | -1.166, -1.239 | -1.017, -1.097 | (976) -1.738, -1.850 |
| Prophets | 5266 | +0.139, +0.397 | -0.096, +0.163 | +0.374, +0.631 | (1733) +0.322, +0.647 |

What reading its own rows is worth, on the verses cut differently (its loss on the other arm's rows minus its loss on its own, less the same difference for the yardstick; above zero, the arm does better on its own rows). The two arms' sum does not depend on the yardstick. `tilt` is how far the yardstick's split would move mid on all the verses both read, towards the plan if above zero; `mid less tilt` and its word use mid's own floor.

| Yardstick | run | canon arm | chrono arm | the two together | tilt | mid less tilt | its word |
|---|---:|---:|---:|---:|---:|---:|---|
| the blocks run of the same number | 1 | +0.302 | +0.306 | +0.608 | +0.001 | +0.164 |  |
| the blocks run of the same number | 2 | +0.343 | +0.291 | +0.634 | -0.016 | +0.285 | above zero |
| base | 1 | +0.243 | +0.365 | +0.608 | +0.038 | +0.127 |  |
| base | 2 | +0.255 | +0.379 | +0.634 | +0.039 | +0.230 | not shown |
| none | 1 | +0.316 | +0.293 | +0.608 | -0.007 | +0.173 |  |
| none | 2 | +0.328 | +0.306 | +0.634 | -0.007 | +0.276 | above zero |

Leaving out one book at a time (only where a reading's word changes):

- without 2Ki: mid becomes not shown: +0.109 (+0.007 to +0.209), +0.210 (+0.097 to +0.320), floor 0.132
- without Neh: mid becomes not shown: +0.113 (+0.008 to +0.216), +0.211 (+0.110 to +0.324), floor 0.132
- without Jer: mid becomes not shown: +0.087 (-0.018 to +0.188), +0.176 (+0.064 to +0.287), floor 0.140
- without Eze: mid becomes not shown: +0.108 (+0.005 to +0.207), +0.204 (+0.083 to +0.313), floor 0.149

### Recipe qkv

| Reading | verses | run 1 | run 2 | floor | the word |
|---|---:|---|---|---:|---|
| mid (K and Km together) | 20603 | -0.027 (-0.085 to +0.030) | -0.001 (-0.058 to +0.052) | 0.033 | not shown |
| K (the canon's rows) | 20960 | -0.187 (-0.239 to -0.131) | -0.158 (-0.214 to -0.100) | 0.035 | below zero |
| Km (the plan's rows) | 20998 | +0.124 (+0.065 to +0.181) | +0.144 (+0.081 to +0.209) | 0.028 | above zero |
| mid, same example | 7649 | -0.121 (-0.197 to -0.048) | -0.074 (-0.151 to +0.003) | 0.025 | not shown |
| mid, cut differently | 12954 | +0.028 (-0.048 to +0.102) | +0.041 (-0.034 to +0.118) | 0.039 | not shown |
| mid, same example without Job | 7047 | -0.042 (-0.110 to +0.029) | +0.013 (-0.058 to +0.081) | 0.039 | not shown |

Two runs of one arm on mid's verses (run 2's mean loss minus run 1's, the two row sets averaged): canon +0.033, chrono +0.007, blocks -0.138.

mid by part of the Bible: run 1, run 2 | on the canon's rows (K) | on the plan's rows (Km) | the same-example verses of the part only (how many):

| Part | verses | mid | on the canon's rows | on the plan's rows | same example |
|---|---:|---|---|---|---|
| Law | 5837 | +0.076, +0.127 | +0.006, +0.061 | +0.146, +0.193 | (3155) +0.052, +0.120 |
| History | 6284 | +0.478, +0.500 | +0.260, +0.288 | +0.695, +0.713 | (1785) +0.227, +0.281 |
| Poetry and Wisdom | 3216 | -0.446, -0.577 | -0.504, -0.632 | -0.389, -0.521 | (976) -0.638, -0.744 |
| Prophets | 5266 | -0.488, -0.391 | -0.713, -0.612 | -0.263, -0.170 | (1733) -0.505, -0.414 |

What reading its own rows is worth, on the verses cut differently (its loss on the other arm's rows minus its loss on its own, less the same difference for the yardstick; above zero, the arm does better on its own rows). The two arms' sum does not depend on the yardstick. `tilt` is how far the yardstick's split would move mid on all the verses both read, towards the plan if above zero; `mid less tilt` and its word use mid's own floor.

| Yardstick | run | canon arm | chrono arm | the two together | tilt | mid less tilt | its word |
|---|---:|---:|---:|---:|---:|---:|---|
| the blocks run of the same number | 1 | +0.246 | +0.239 | +0.486 | -0.002 | -0.025 |  |
| the blocks run of the same number | 2 | +0.242 | +0.231 | +0.473 | -0.003 | +0.002 | not shown |
| base | 1 | +0.193 | +0.293 | +0.486 | +0.031 | -0.059 |  |
| base | 2 | +0.183 | +0.290 | +0.473 | +0.034 | -0.035 | not shown |
| none | 1 | +0.266 | +0.220 | +0.486 | -0.014 | -0.013 |  |
| none | 2 | +0.256 | +0.217 | +0.473 | -0.012 | +0.011 | not shown |

Leaving out one book at a time (only where a reading's word changes):

- without Neh: mid becomes below zero: -0.074 (-0.127 to -0.024), -0.050 (-0.101 to -0.003), floor 0.032

## At the final adapter (K2, K2m)

Verses read by both K and Km: 27285; with the same verses before them in both rows (one example in both readings): 9253; cut differently: 18032.

| Part | verses both read | share | same example | share |
|---|---:|---:|---:|---:|
| Law | 5837 | 21% | 3155 | 34% |
| History | 6284 | 23% | 1785 | 19% |
| Poetry and Wisdom | 3216 | 12% | 976 | 11% |
| Prophets | 5266 | 19% | 1733 | 19% |
| Gospels | 2803 | 10% | 272 | 3% |
| Acts | 959 | 4% | 530 | 6% |
| Letters | 2527 | 9% | 409 | 4% |
| Revelation | 393 | 1% | 393 | 4% |

### Recipe all

| Reading | verses | run 1 | run 2 | floor | the word |
|---|---:|---|---|---:|---|
| mid (K and Km together) | 27285 | -0.151 (-0.211 to -0.090) | -0.058 (-0.125 to +0.007) | 0.086 | not shown |
| K (the canon's rows) | 27832 | -0.336 (-0.402 to -0.272) | -0.244 (-0.309 to -0.183) | 0.088 | below zero |
| Km (the plan's rows) | 27876 | +0.030 (-0.037 to +0.098) | +0.118 (+0.052 to +0.184) | 0.081 | not shown |
| mid, same example | 9253 | -0.258 (-0.370 to -0.148) | -0.145 (-0.263 to -0.035) | 0.116 | below zero |
| mid, cut differently | 18032 | -0.097 (-0.177 to -0.018) | -0.013 (-0.090 to +0.070) | 0.070 | not shown |
| mid, Old Testament | 20603 | -0.208 (-0.286 to -0.126) | -0.081 (-0.164 to +0.001) | 0.111 | not shown |
| mid, New Testament | 6682 | +0.024 (-0.055 to +0.103) | +0.015 (-0.059 to +0.088) | 0.017 | not shown |
| mid, same example without Job | 8651 | -0.086 (-0.172 to +0.002) | +0.030 (-0.051 to +0.111) | 0.144 | not shown |

Two runs of one arm on mid's verses (run 2's mean loss minus run 1's, the two row sets averaged): canon +0.086, chrono -0.008, blocks -0.138.

mid by part of the Bible: run 1, run 2 | on the canon's rows (K) | on the plan's rows (Km) | the same-example verses of the part only (how many):

| Part | verses | mid | on the canon's rows | on the plan's rows | same example |
|---|---:|---|---|---|---|
| Law | 5837 | -0.118, +0.091 | -0.248, -0.031 | +0.013, +0.213 | (3155) -0.175, +0.054 |
| History | 6284 | +0.435, +0.527 | +0.137, +0.224 | +0.734, +0.830 | (1785) +0.318, +0.343 |
| Poetry and Wisdom | 3216 | -1.178, -1.170 | -1.253, -1.244 | -1.102, -1.095 | (976) -1.951, -1.953 |
| Prophets | 5266 | -0.485, -0.333 | -0.747, -0.587 | -0.224, -0.078 | (1733) -0.308, -0.111 |
| Gospels | 2803 | -0.070, -0.006 | -0.164, -0.098 | +0.025, +0.086 | (272) -0.066, +0.094 |
| Acts | 959 | -0.248, -0.134 | -0.365, -0.241 | -0.131, -0.027 | (530) -0.154, +0.047 |
| Letters | 2527 | +0.209, +0.134 | +0.139, +0.056 | +0.278, +0.212 | (409) +0.167, +0.047 |
| Revelation | 393 | +0.169, -0.229 | +0.169, -0.229 | +0.169, -0.229 | (393) +0.169, -0.229 |

What reading its own rows is worth, on the verses cut differently (its loss on the other arm's rows minus its loss on its own, less the same difference for the yardstick; above zero, the arm does better on its own rows). The two arms' sum does not depend on the yardstick. `tilt` is how far the yardstick's split would move mid on all the verses both read, towards the plan if above zero; `mid less tilt` and its word use mid's own floor.

| Yardstick | run | canon arm | chrono arm | the two together | tilt | mid less tilt | its word |
|---|---:|---:|---:|---:|---:|---:|---|
| the blocks run of the same number | 1 | +0.273 | +0.260 | +0.533 | -0.004 | -0.147 |  |
| the blocks run of the same number | 2 | +0.272 | +0.256 | +0.527 | -0.005 | -0.052 | not shown |
| base | 1 | +0.249 | +0.285 | +0.533 | +0.012 | -0.163 |  |
| base | 2 | +0.238 | +0.289 | +0.527 | +0.017 | -0.074 | not shown |
| none | 1 | +0.291 | +0.242 | +0.533 | -0.016 | -0.135 |  |
| none | 2 | +0.281 | +0.247 | +0.527 | -0.011 | -0.046 | not shown |

Leaving out one book at a time (only where a reading's word changes):

- without Neh: mid becomes below zero: -0.184 (-0.247 to -0.122), -0.088 (-0.150 to -0.024), floor 0.087
- without Job: Km becomes above zero: +0.135 (+0.073 to +0.193), +0.225 (+0.161 to +0.282), floor 0.096

### Recipe qkv

| Reading | verses | run 1 | run 2 | floor | the word |
|---|---:|---|---|---:|---|
| mid (K and Km together) | 27285 | +0.012 (-0.019 to +0.042) | +0.017 (-0.014 to +0.049) | 0.026 | not shown |
| K (the canon's rows) | 27832 | -0.113 (-0.146 to -0.081) | -0.106 (-0.139 to -0.075) | 0.028 | below zero |
| Km (the plan's rows) | 27876 | +0.133 (+0.100 to +0.167) | +0.136 (+0.103 to +0.170) | 0.024 | above zero |
| mid, same example | 9253 | -0.047 (-0.097 to +0.001) | -0.040 (-0.092 to +0.010) | 0.022 | not shown |
| mid, cut differently | 18032 | +0.042 (+0.003 to +0.081) | +0.046 (+0.006 to +0.082) | 0.028 | above zero |
| mid, Old Testament | 20603 | -0.005 (-0.045 to +0.034) | +0.002 (-0.039 to +0.041) | 0.053 | not shown |
| mid, New Testament | 6682 | +0.062 (+0.024 to +0.100) | +0.063 (+0.026 to +0.101) | 0.060 | above zero |
| mid, same example without Job | 8651 | +0.017 (-0.025 to +0.059) | +0.029 (-0.015 to +0.072) | 0.020 | not shown |

Two runs of one arm on mid's verses (run 2's mean loss minus run 1's, the two row sets averaged): canon +0.026, chrono +0.021, blocks -0.123.

mid by part of the Bible: run 1, run 2 | on the canon's rows (K) | on the plan's rows (Km) | the same-example verses of the part only (how many):

| Part | verses | mid | on the canon's rows | on the plan's rows | same example |
|---|---:|---|---|---|---|
| Law | 5837 | +0.074, +0.111 | +0.012, +0.049 | +0.137, +0.172 | (3155) +0.049, +0.098 |
| History | 6284 | +0.347, +0.283 | +0.157, +0.101 | +0.536, +0.466 | (1785) +0.172, +0.107 |
| Poetry and Wisdom | 3216 | -0.438, -0.409 | -0.483, -0.455 | -0.393, -0.362 | (976) -0.655, -0.655 |
| Prophets | 5266 | -0.248, -0.205 | -0.433, -0.388 | -0.063, -0.022 | (1733) -0.144, -0.191 |
| Gospels | 2803 | -0.021, -0.033 | -0.111, -0.121 | +0.069, +0.055 | (272) -0.135, -0.049 |
| Acts | 959 | +0.077, +0.161 | -0.033, +0.043 | +0.188, +0.279 | (530) -0.057, +0.131 |
| Letters | 2527 | +0.159, +0.150 | +0.061, +0.049 | +0.257, +0.251 | (409) +0.140, +0.151 |
| Revelation | 393 | -0.001, -0.046 | -0.001, -0.046 | -0.001, -0.046 | (393) -0.001, -0.046 |

What reading its own rows is worth, on the verses cut differently (its loss on the other arm's rows minus its loss on its own, less the same difference for the yardstick; above zero, the arm does better on its own rows). The two arms' sum does not depend on the yardstick. `tilt` is how far the yardstick's split would move mid on all the verses both read, towards the plan if above zero; `mid less tilt` and its word use mid's own floor.

| Yardstick | run | canon arm | chrono arm | the two together | tilt | mid less tilt | its word |
|---|---:|---:|---:|---:|---:|---:|---|
| the blocks run of the same number | 1 | +0.182 | +0.182 | +0.364 | +0.000 | +0.011 |  |
| the blocks run of the same number | 2 | +0.180 | +0.179 | +0.359 | -0.000 | +0.017 | not shown |
| base | 1 | +0.157 | +0.207 | +0.364 | +0.016 | -0.005 |  |
| base | 2 | +0.154 | +0.205 | +0.359 | +0.017 | -0.000 | not shown |
| none | 1 | +0.200 | +0.164 | +0.364 | -0.012 | +0.023 |  |
| none | 2 | +0.197 | +0.163 | +0.359 | -0.011 | +0.028 | not shown |

Leaving out one book at a time (only where a reading's word changes):

- without Job: mid becomes above zero: +0.053 (+0.023 to +0.082), +0.060 (+0.033 to +0.089), floor 0.024

## From the state after the Old Testament to the final adapter

On the 20603 Old Testament verses read by both K and Km: each run's mean loss at the final adapter minus at the state after the Old Testament, the two row sets averaged (above zero: the verses became less expected while the New Testament was read).

| Recipe | canon run 1 | canon run 2 | chrono run 1 | chrono run 2 | blocks run 1 | blocks run 2 |
|---|---:|---:|---:|---:|---:|---:|
| all | +0.963 | +1.105 | +1.337 | +1.455 | +1.140 | +1.153 |
| qkv | +0.863 | +0.883 | +0.840 | +0.880 | +1.057 | +1.029 |

