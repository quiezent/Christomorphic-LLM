# W2's control and how often a verse is cited

This file is the count behind the notes of 13 December 2026 in the records of rounds 4 and 5. No model was run for it. It reads scores that those rounds had already saved. Every treatment below was chosen after the numbers were known, so none of them is a test with a rule fixed beforehand. The figures come from two scripts, [`w2_standing.py`](../../code/w2_standing.py) and [`w2_standing_adjust.py`](../../code/w2_standing_adjust.py). This file was generated from the two files those scripts write, `standing.json` and `standing_adjust.json`. The checks listed under "What the notes say" also read the cross-reference file and the saved pairs, and two further sets of draws made from copies of the scripts. It holds no verse text.

## What is measured

W2 in round 4 and R3 in round 5 are one measure: log p(b after a) minus log p(b after the control), in nats a verse of b. Here b is a verse, a is a verse joined to b by cross-references, and the control is a verse of a's own book and nearly a's length with no link to b. A model that had mirrored the Bible's links should place b higher after a than after the control. The control was not matched on how often a verse is cited. That is what this file counts.

- **Standing (count) of a verse:** the number of distinct verses it is joined to by OpenBible cross-references of 10 or more votes. A line of the cross-reference file that gives a range inside one chapter pairs every verse of the range with every verse of the other side. A line whose range crosses a chapter boundary is not read: it is left out of the counts, and out of the test that the control has no link to b. Every pair was joined by such a line of 10 or more votes, so b is among a's counted verses in every pair, and a's count includes it. The control has no link to b of any kind, so b is never among the control's.
- **Gap of a pair:** log(1 + count of a) minus log(1 + count of the control), the natural logarithm.
- **Body of a verse:** its summed log p without its last token. **Margin of a pair:** the body of b after a minus the body of b after the control. **A** is the body of b after a minus the body of b alone. **C** is the body of b after the control minus the body of b alone. So the margin is A minus C.
- **The pairs:** `w2_600` is the 600 pairs of round 4's W2. `w2_599` is the 599 of them that no row of either round holds together, which is round 5's R3. `w2_quotations_189` is the 189 pairs of the set `w2_quotations`: the pairs whose a and b stand in different Testaments and share a run of 8 words.
- **The arms:** base; `canon`, `scrambled` and `stories` (round 4); `chrono` and `blocks` (round 5, the plan's order and the shuffled order). The recipes are `all` (every matrix) and `qkv` (only Q, K and V). A second run ends in `_s2`. The stories arm has one run for each recipe. A line `x minus y` is the mean over the pairs of x's margin minus y's margin.

Three treatments were tried, all chosen after the numbers were known. The notes call the first two adjustments to equal citation and name them "equal count" and "control side", as this file does: equal count is the notes' first adjustment and control side their second. The third is the pairs where a is no more cited than its control:

1. **Equal count (T1), the first adjustment.** The margin, or the difference of two arms' margins, is regressed on the gap by least squares. The value at gap zero is the figure. The column is called `equal count`.
2. **Control side (T2), the second adjustment.** The control has no link to b. If C rises with the control's own count, b is the more expected after a more cited verse even with no link between them. sC is the slope of C on log(1 + count of the control), fitted for each arm. For a difference of two arms it is the difference of their slopes. The adjusted margin is the mean margin minus sC times the mean gap. The column is called `control side adjusted`.
3. **Subset (T3).** The pairs where a's count is no more than its control's (the notes' 112 pairs), and the mean margin there. The column is called `subset: a no more cited`.

`equal count and base loss` is T1 with one more term: the gap in base's loss on a and on the control, read in context as training reads it. It is shown beside the three and the notes do not use it. `published margin` is the mean over all the pairs, with the interval made by resampling chapters of b as above. `with the record's interval` gives the point value saved for the interval the records print, and that interval. It is in the tables of differences too, so that a reader can set them beside the records.

**Intervals.** Every interval is 95%, the 2.5th to the 97.5th percentile of 2000 draws. Each draw resamples whole chapters of b with replacement, because the pairs whose b stands in one chapter move together. The same 2000 draws serve every arm and every treatment, so a difference between arms is paired. The records' own intervals were made another way, with pairs that share a verse allowed to covary. The check reproduces them as `mean_shared_interval`: for base on the 600 pairs it gives +4.72 (+4.03 to +5.42) here, where the record prints +4.72 (+4.02 to +5.42). The saved figure is 4.025 once rounded to three decimals, and the record rounded from the unrounded value.

**Thirds.** The pairs are put in order of the gap in counts (a minus control) and split in three equal parts by rank. Third 1 holds the lowest gaps, third 3 the highest. Pairs with the same gap are split between neighbouring thirds in the order of the saved set, so a gap at the edge of a third can fall in either. The columns `third 1`, `third 2` and `third 3` give the mean of the margin in each.

**Printing.** The check saves each figure rounded to three decimals and prints it to two. This file prints them the same way. Where the third decimal is 5 the second decimal can differ by one from a figure rounded straight from the unrounded value. For example, canon_all_s2 minus stories_all is saved as -0.655 and prints -0.66 here, in both the column `published margin` and the column `with the record's interval`; round 4's record prints -0.65 for it, from the unrounded value. An interval end printed as +0.00 or -0.00 is a value of less than 0.005, on that side of zero; it decides the reading like any other end.

## The mismatch

Counts are the standing defined above. The loss is base's own, per token, on the verse as it stands in the canon's rows, with the line break counted as a token.

| | 600 pairs (round 4's W2) | 599 pairs (round 5's R3) | 189 quotation pairs |
|---|---|---|---|
| pairs | 600 | 599 | 189 |
| count of a: median (mean; quartiles) | 22 (27.56; 10 and 38) | 22 (27.60; 10 and 38) | 11 (15.57; 6 and 22) |
| count of the control: median (mean; quartiles) | 4 (9.88; 1 and 14) | 4 (9.90; 1 and 14) | 3 (8.88; 1 and 9) |
| controls with no counted cross-reference (none of 10 or more votes) | 141 | 140 | 39 |
| count of b: median (mean) | 20 (27.83) | 20 (27.87) | 12 (15.85) |
| a more cited than its control | 81.3% | 81.3% | 77.2% |
| a and its control equally cited | 1.8% | 1.8% | 2.1% |
| a less cited than its control | 16.8% | 16.9% | 20.6% |
| pairs where a is no more cited than its control | 112 | 112 | 43 |
| votes of the a to b link: median (mean) | 16 (28.36) | 16 (28.39) | 40 (56.74) |
| rank correlation of a's count with those votes | 0.23 | 0.23 | 0.47 |
| base's loss in context, nats a token: a (mean) | 0.468 | 0.468 | 0.416 |
| base's loss in context, nats a token: control (mean) | 0.604 | 0.605 | 0.597 |
| pairs where base's loss on a is the lower | 62.8% | 62.9% | 69.8% |
| base's loss in context, nats a token: medians, a and control | 0.395 and 0.512 | 0.396 and 0.513 | 0.349 and 0.508 |
| tokens in the canon rows: a and control (mean) | 28.47 and 28.82 | 28.48 and 28.83 | 31.76 and 31.02 |
| words: a, control and b (mean) | 23.47, 23.34 and 23.85 | 23.48, 23.35 and 23.86 | 25.79, 25.34 and 26.30 |
| lowest third of the gap in counts (a minus control): smallest and largest gap, pairs | -81 to 5, 200 pairs | -81 to 5, 200 pairs | -72 to 2, 63 pairs |
| middle third: smallest and largest gap, pairs | 5 to 23, 200 pairs | 5 to 23, 200 pairs | 2 to 10, 63 pairs |
| highest third: smallest and largest gap, pairs | 23 to 261, 200 pairs | 23 to 261, 199 pairs | 10 to 86, 63 pairs |

## Round 4, 600 pairs

Every arm.

| arm | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | sC | control side adjusted |
|---|---|---|---|---|---|---|---|
| base | +4.72 (+4.06 to +5.44) | +4.72 (+4.03 to +5.42) | +4.81 (+3.27 to +6.54) | +3.71 (+2.72 to +4.73) | +3.64 (+2.64 to +4.67) | +1.33 (+0.63 to +1.97) | +2.95 (+1.95 to +4.04) |
| canon_all | +5.40 (+4.76 to +6.07) | +5.40 (+4.73 to +6.08) | +5.16 (+3.69 to +6.79) | +4.62 (+3.76 to +5.55) | +4.60 (+3.73 to +5.54) | +1.30 (+0.81 to +1.80) | +3.67 (+2.77 to +4.51) |
| canon_all_s2 | +5.02 (+4.39 to +5.66) | +5.02 (+4.40 to +5.64) | +4.70 (+3.30 to +6.23) | +4.31 (+3.47 to +5.21) | +4.26 (+3.43 to +5.16) | +1.01 (+0.58 to +1.45) | +3.66 (+2.82 to +4.47) |
| canon_qkv | +4.65 (+4.07 to +5.23) | +4.65 (+4.04 to +5.25) | +4.22 (+2.94 to +5.64) | +3.78 (+3.00 to +4.62) | +3.78 (+2.98 to +4.65) | +1.26 (+0.86 to +1.67) | +2.97 (+2.20 to +3.69) |
| canon_qkv_s2 | +4.66 (+4.04 to +5.29) | +4.66 (+4.04 to +5.27) | +4.38 (+3.07 to +5.87) | +3.81 (+3.00 to +4.68) | +3.81 (+3.01 to +4.70) | +1.26 (+0.84 to +1.69) | +2.98 (+2.20 to +3.75) |
| scrambled_all | +0.70 (+0.56 to +0.83) | +0.70 (+0.57 to +0.82) | +0.68 (+0.42 to +0.93) | +0.66 (+0.52 to +0.82) | +0.66 (+0.50 to +0.81) | +0.49 (+0.19 to +0.79) | +0.05 (-0.38 to +0.49) |
| scrambled_all_s2 | +0.63 (+0.49 to +0.76) | +0.63 (+0.49 to +0.76) | +0.69 (+0.48 to +0.92) | +0.66 (+0.50 to +0.82) | +0.64 (+0.48 to +0.80) | +0.39 (+0.09 to +0.71) | +0.10 (-0.37 to +0.54) |
| scrambled_qkv | +1.07 (+0.92 to +1.24) | +1.07 (+0.91 to +1.24) | +1.18 (+0.79 to +1.57) | +1.02 (+0.79 to +1.25) | +1.00 (+0.77 to +1.22) | +0.50 (+0.17 to +0.85) | +0.41 (-0.08 to +0.86) |
| scrambled_qkv_s2 | +0.88 (+0.71 to +1.05) | +0.88 (+0.70 to +1.05) | +1.04 (+0.61 to +1.52) | +0.90 (+0.64 to +1.20) | +0.89 (+0.63 to +1.18) | +0.40 (+0.11 to +0.71) | +0.34 (-0.14 to +0.78) |
| stories_all | +5.67 (+4.85 to +6.58) | +5.67 (+4.80 to +6.55) | +5.00 (+3.22 to +6.80) | +4.11 (+3.02 to +5.22) | +3.92 (+2.80 to +5.02) | +2.32 (+1.47 to +3.17) | +2.57 (+1.19 to +3.92) |
| stories_qkv | +5.59 (+4.72 to +6.54) | +5.59 (+4.65 to +6.52) | +4.42 (+2.46 to +6.48) | +3.68 (+2.47 to +4.90) | +3.51 (+2.29 to +4.78) | +2.12 (+1.30 to +2.92) | +2.75 (+1.36 to +4.21) |

The differences round 4 reads.

| difference | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | difference in sC | control side adjusted | third 1 | third 2 | third 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| canon_all minus scrambled_all | +4.70 (+4.07 to +5.35) | +4.70 (+4.05 to +5.36) | +4.48 (+3.00 to +6.08) | +3.95 (+3.10 to +4.88) | +3.95 (+3.09 to +4.88) | +0.81 (+0.30 to +1.32) | +3.62 (+2.69 to +4.48) | +4.16 (+3.01 to +5.37) | +5.22 (+4.07 to +6.51) | +4.73 (+3.80 to +5.72) |
| canon_all_s2 minus scrambled_all_s2 | +4.39 (+3.79 to +5.00) | +4.39 (+3.79 to +5.00) | +4.02 (+2.67 to +5.52) | +3.65 (+2.83 to +4.48) | +3.62 (+2.81 to +4.47) | +0.62 (+0.15 to +1.08) | +3.56 (+2.73 to +4.42) | +4.00 (+2.92 to +5.16) | +4.63 (+3.57 to +5.82) | +4.55 (+3.62 to +5.53) |
| canon_qkv minus scrambled_qkv | +3.57 (+3.02 to +4.15) | +3.57 (+3.01 to +4.14) | +3.04 (+1.84 to +4.38) | +2.75 (+2.04 to +3.54) | +2.78 (+2.04 to +3.58) | +0.76 (+0.32 to +1.20) | +2.56 (+1.81 to +3.31) | +2.74 (+1.68 to +3.85) | +4.02 (+3.03 to +5.11) | +3.96 (+3.10 to +4.86) |
| canon_qkv_s2 minus scrambled_qkv_s2 | +3.78 (+3.19 to +4.38) | +3.78 (+3.19 to +4.37) | +3.35 (+2.09 to +4.72) | +2.91 (+2.15 to +3.72) | +2.93 (+2.17 to +3.76) | +0.85 (+0.44 to +1.29) | +2.64 (+1.88 to +3.39) | +2.96 (+1.86 to +4.11) | +4.43 (+3.44 to +5.53) | +3.96 (+3.03 to +4.91) |
| canon_all minus base | +0.68 (+0.15 to +1.18) | +0.68 (+0.14 to +1.22) | +0.35 (-0.92 to +1.66) | +0.91 (+0.17 to +1.64) | +0.96 (+0.22 to +1.70) | -0.03 (-0.65 to +0.63) | +0.72 (-0.28 to +1.70) | +0.53 (-0.46 to +1.51) | +1.43 (+0.51 to +2.35) | +0.08 (-0.83 to +0.94) |
| canon_all_s2 minus base | +0.29 (-0.25 to +0.79) | +0.29 (-0.25 to +0.84) | -0.11 (-1.30 to +1.15) | +0.60 (-0.11 to +1.32) | +0.63 (-0.10 to +1.36) | -0.32 (-0.92 to +0.31) | +0.72 (-0.24 to +1.64) | +0.40 (-0.60 to +1.35) | +0.82 (-0.08 to +1.71) | -0.33 (-1.30 to +0.54) |
| canon_qkv minus base | -0.08 (-0.57 to +0.38) | -0.08 (-0.57 to +0.42) | -0.59 (-1.75 to +0.60) | +0.07 (-0.59 to +0.77) | +0.14 (-0.53 to +0.86) | -0.07 (-0.66 to +0.56) | +0.02 (-0.93 to +0.93) | -0.48 (-1.36 to +0.39) | +0.65 (-0.12 to +1.38) | -0.40 (-1.26 to +0.40) |
| canon_qkv_s2 minus base | -0.07 (-0.56 to +0.41) | -0.07 (-0.57 to +0.44) | -0.43 (-1.64 to +0.80) | +0.10 (-0.59 to +0.79) | +0.18 (-0.52 to +0.91) | -0.07 (-0.66 to +0.56) | +0.03 (-0.93 to +0.95) | -0.39 (-1.25 to +0.50) | +0.85 (+0.04 to +1.62) | -0.66 (-1.54 to +0.19) |
| canon_all minus stories_all | -0.27 (-1.01 to +0.43) | -0.27 (-1.04 to +0.50) | +0.16 (-1.53 to +1.98) | +0.51 (-0.42 to +1.44) | +0.68 (-0.26 to +1.63) | -1.02 (-1.80 to -0.23) | +1.10 (-0.17 to +2.34) | +0.05 (-1.23 to +1.38) | -0.40 (-1.87 to +0.95) | -0.47 (-1.76 to +0.78) |
| canon_all_s2 minus stories_all | -0.66 (-1.41 to +0.07) | -0.66 (-1.43 to +0.12) | -0.30 (-1.93 to +1.48) | +0.20 (-0.71 to +1.18) | +0.34 (-0.58 to +1.34) | -1.31 (-2.08 to -0.52) | +1.09 (-0.18 to +2.38) | -0.08 (-1.44 to +1.31) | -1.00 (-2.46 to +0.37) | -0.88 (-2.27 to +0.46) |
| canon_qkv minus stories_qkv | -0.94 (-1.76 to -0.13) | -0.94 (-1.79 to -0.09) | -0.20 (-1.94 to +1.65) | +0.10 (-0.89 to +1.17) | +0.27 (-0.76 to +1.35) | -0.87 (-1.63 to -0.03) | +0.22 (-1.15 to +1.48) | -0.47 (-1.92 to +1.09) | -0.82 (-2.36 to +0.59) | -1.53 (-3.01 to +0.02) |
| canon_qkv_s2 minus stories_qkv | -0.93 (-1.79 to -0.11) | -0.93 (-1.78 to -0.08) | -0.04 (-1.81 to +1.88) | +0.13 (-0.89 to +1.21) | +0.31 (-0.73 to +1.38) | -0.86 (-1.64 to -0.03) | +0.23 (-1.17 to +1.47) | -0.38 (-1.84 to +1.23) | -0.62 (-2.16 to +0.79) | -1.79 (-3.33 to -0.26) |
| scrambled_all minus base | -4.03 (-4.72 to -3.38) | -4.03 (-4.70 to -3.35) | -4.13 (-5.82 to -2.59) | -3.04 (-4.06 to -2.08) | -2.98 (-4.00 to -2.02) | -0.84 (-1.42 to -0.23) | -2.90 (-3.90 to -1.92) | -3.63 (-5.05 to -2.39) | -3.79 (-5.03 to -2.64) | -4.65 (-5.81 to -3.61) |
| scrambled_all_s2 minus base | -4.10 (-4.79 to -3.46) | -4.10 (-4.78 to -3.42) | -4.13 (-5.78 to -2.63) | -3.05 (-4.05 to -2.11) | -3.00 (-4.04 to -2.04) | -0.94 (-1.52 to -0.32) | -2.84 (-3.84 to -1.90) | -3.60 (-5.01 to -2.37) | -3.81 (-5.06 to -2.61) | -4.88 (-6.05 to -3.82) |
| scrambled_qkv minus base | -3.65 (-4.33 to -3.03) | -3.65 (-4.30 to -3.00) | -3.63 (-5.16 to -2.22) | -2.68 (-3.61 to -1.81) | -2.64 (-3.61 to -1.73) | -0.83 (-1.36 to -0.27) | -2.54 (-3.51 to -1.64) | -3.22 (-4.53 to -2.05) | -3.37 (-4.56 to -2.24) | -4.36 (-5.47 to -3.35) |
| scrambled_qkv_s2 minus base | -3.85 (-4.53 to -3.23) | -3.85 (-4.51 to -3.19) | -3.78 (-5.24 to -2.46) | -2.81 (-3.70 to -1.92) | -2.75 (-3.65 to -1.85) | -0.93 (-1.48 to -0.34) | -2.61 (-3.58 to -1.67) | -3.35 (-4.64 to -2.19) | -3.57 (-4.79 to -2.41) | -4.62 (-5.77 to -3.57) |
| stories_all minus base | +0.95 (+0.34 to +1.53) | +0.95 (+0.37 to +1.53) | +0.19 (-1.18 to +1.39) | +0.40 (-0.38 to +1.12) | +0.29 (-0.48 to +1.02) | +0.99 (+0.45 to +1.51) | -0.38 (-1.26 to +0.47) | +0.48 (-0.66 to +1.54) | +1.82 (+0.93 to +2.83) | +0.55 (-0.44 to +1.51) |
| stories_qkv minus base | +0.86 (+0.19 to +1.57) | +0.86 (+0.18 to +1.54) | -0.39 (-1.81 to +0.94) | -0.03 (-0.87 to +0.80) | -0.13 (-0.95 to +0.69) | +0.79 (+0.20 to +1.38) | -0.19 (-1.13 to +0.78) | -0.01 (-1.26 to +1.19) | +1.47 (+0.32 to +2.71) | +1.13 (-0.05 to +2.37) |

## Round 5, 599 pairs

Every arm. Base, canon and stories are round 4's, scored on these 599 pairs.

| arm | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | sC | control side adjusted |
|---|---|---|---|---|---|---|---|
| base | +4.68 (+4.02 to +5.41) | +4.68 (+3.99 to +5.38) | +4.81 (+3.27 to +6.54) | +3.67 (+2.69 to +4.71) | +3.60 (+2.59 to +4.65) | +1.32 (+0.61 to +1.97) | +2.91 (+1.91 to +3.99) |
| canon_all | +5.34 (+4.70 to +6.01) | +5.34 (+4.68 to +6.01) | +5.16 (+3.69 to +6.79) | +4.57 (+3.68 to +5.51) | +4.55 (+3.68 to +5.50) | +1.29 (+0.79 to +1.79) | +3.63 (+2.72 to +4.47) |
| canon_all_s2 | +4.99 (+4.38 to +5.63) | +4.99 (+4.37 to +5.60) | +4.70 (+3.30 to +6.23) | +4.29 (+3.44 to +5.18) | +4.24 (+3.40 to +5.13) | +1.02 (+0.59 to +1.46) | +3.62 (+2.79 to +4.43) |
| canon_qkv | +4.60 (+4.01 to +5.21) | +4.60 (+4.00 to +5.20) | +4.22 (+2.94 to +5.64) | +3.74 (+2.96 to +4.56) | +3.73 (+2.94 to +4.58) | +1.26 (+0.86 to +1.67) | +2.92 (+2.17 to +3.65) |
| canon_qkv_s2 | +4.61 (+4.00 to +5.23) | +4.61 (+4.00 to +5.22) | +4.38 (+3.07 to +5.87) | +3.77 (+2.98 to +4.65) | +3.77 (+2.97 to +4.64) | +1.26 (+0.84 to +1.69) | +2.93 (+2.13 to +3.71) |
| chrono_all | +5.19 (+4.54 to +5.86) | +5.19 (+4.54 to +5.84) | +5.35 (+4.02 to +6.86) | +4.56 (+3.72 to +5.46) | +4.54 (+3.69 to +5.42) | +1.17 (+0.73 to +1.66) | +3.63 (+2.71 to +4.51) |
| chrono_all_s2 | +5.38 (+4.67 to +6.12) | +5.38 (+4.69 to +6.08) | +5.69 (+4.29 to +7.23) | +4.85 (+3.98 to +5.78) | +4.84 (+3.96 to +5.75) | +1.19 (+0.74 to +1.68) | +3.79 (+2.88 to +4.67) |
| chrono_qkv | +4.75 (+4.17 to +5.38) | +4.75 (+4.15 to +5.35) | +4.56 (+3.28 to +5.92) | +4.02 (+3.23 to +4.90) | +4.03 (+3.23 to +4.91) | +1.30 (+0.89 to +1.74) | +3.02 (+2.22 to +3.79) |
| chrono_qkv_s2 | +4.71 (+4.08 to +5.37) | +4.71 (+4.08 to +5.35) | +4.52 (+3.20 to +5.91) | +3.97 (+3.14 to +4.87) | +3.96 (+3.13 to +4.84) | +1.32 (+0.89 to +1.77) | +2.95 (+2.14 to +3.76) |
| blocks_all | +4.23 (+3.56 to +4.89) | +4.23 (+3.61 to +4.86) | +4.87 (+3.49 to +6.27) | +3.99 (+3.12 to +4.88) | +3.95 (+3.08 to +4.82) | +0.79 (+0.36 to +1.23) | +3.18 (+2.31 to +4.02) |
| blocks_all_s2 | +3.84 (+3.31 to +4.42) | +3.84 (+3.30 to +4.37) | +4.20 (+2.97 to +5.52) | +3.71 (+2.98 to +4.50) | +3.68 (+2.92 to +4.47) | +0.37 (-0.02 to +0.79) | +3.34 (+2.60 to +4.05) |
| blocks_qkv | +3.47 (+2.96 to +3.97) | +3.47 (+2.98 to +3.95) | +3.22 (+2.12 to +4.41) | +3.03 (+2.38 to +3.74) | +3.02 (+2.36 to +3.71) | +0.80 (+0.45 to +1.15) | +2.40 (+1.76 to +3.03) |
| blocks_qkv_s2 | +3.45 (+2.94 to +3.98) | +3.45 (+2.95 to +3.95) | +3.21 (+2.03 to +4.51) | +3.10 (+2.41 to +3.91) | +3.06 (+2.38 to +3.88) | +0.83 (+0.50 to +1.19) | +2.34 (+1.70 to +2.98) |
| stories_all | +5.64 (+4.80 to +6.54) | +5.64 (+4.77 to +6.51) | +5.00 (+3.22 to +6.80) | +4.08 (+2.98 to +5.18) | +3.89 (+2.78 to +5.00) | +2.32 (+1.46 to +3.17) | +2.54 (+1.18 to +3.91) |
| stories_qkv | +5.56 (+4.68 to +6.52) | +5.56 (+4.63 to +6.50) | +4.42 (+2.46 to +6.48) | +3.66 (+2.47 to +4.89) | +3.49 (+2.27 to +4.76) | +2.12 (+1.28 to +2.91) | +2.74 (+1.35 to +4.20) |

The differences round 5 reads.

| difference | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | difference in sC | control side adjusted | third 1 | third 2 | third 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| chrono_all minus canon_all | -0.15 (-0.45 to +0.15) | -0.15 (-0.45 to +0.14) | +0.19 (-0.49 to +0.85) | -0.01 (-0.40 to +0.41) | -0.01 (-0.41 to +0.40) | -0.12 (-0.41 to +0.18) | +0.00 (-0.43 to +0.47) | +0.01 (-0.54 to +0.59) | -0.45 (-0.99 to +0.09) | -0.01 (-0.45 to +0.42) |
| chrono_all_s2 minus canon_all_s2 | +0.40 (+0.07 to +0.73) | +0.40 (+0.07 to +0.72) | +0.99 (+0.44 to +1.57) | +0.56 (+0.17 to +0.95) | +0.60 (+0.20 to +0.99) | +0.17 (-0.06 to +0.42) | +0.17 (-0.26 to +0.59) | +0.16 (-0.47 to +0.78) | +0.67 (+0.22 to +1.20) | +0.36 (-0.20 to +0.89) |
| chrono_qkv minus canon_qkv | +0.15 (-0.02 to +0.32) | +0.15 (-0.02 to +0.33) | +0.34 (-0.10 to +0.77) | +0.28 (+0.06 to +0.52) | +0.29 (+0.06 to +0.53) | +0.04 (-0.10 to +0.19) | +0.09 (-0.15 to +0.33) | +0.34 (+0.02 to +0.67) | +0.11 (-0.16 to +0.41) | +0.01 (-0.34 to +0.31) |
| chrono_qkv_s2 minus canon_qkv_s2 | +0.10 (-0.09 to +0.29) | +0.10 (-0.08 to +0.28) | +0.14 (-0.27 to +0.50) | +0.20 (-0.04 to +0.43) | +0.19 (-0.04 to +0.42) | +0.06 (-0.11 to +0.23) | +0.02 (-0.26 to +0.28) | +0.14 (-0.24 to +0.51) | -0.04 (-0.36 to +0.27) | +0.20 (-0.16 to +0.53) |
| chrono_all minus blocks_all | +0.96 (+0.59 to +1.33) | +0.96 (+0.59 to +1.32) | +0.48 (-0.41 to +1.40) | +0.58 (+0.03 to +1.10) | +0.59 (+0.04 to +1.11) | +0.38 (+0.08 to +0.67) | +0.45 (-0.09 to +1.02) | +0.81 (+0.16 to +1.43) | +0.84 (+0.17 to +1.50) | +1.22 (+0.68 to +1.76) |
| chrono_all_s2 minus blocks_all_s2 | +1.55 (+1.16 to +1.95) | +1.55 (+1.13 to +1.97) | +1.49 (+0.66 to +2.32) | +1.14 (+0.66 to +1.63) | +1.16 (+0.69 to +1.64) | +0.82 (+0.52 to +1.13) | +0.45 (-0.14 to +1.01) | +0.99 (+0.30 to +1.66) | +1.93 (+1.24 to +2.71) | +1.72 (+1.07 to +2.35) |
| chrono_qkv minus blocks_qkv | +1.29 (+1.00 to +1.57) | +1.29 (+0.99 to +1.58) | +1.34 (+0.82 to +1.87) | +0.99 (+0.62 to +1.35) | +1.01 (+0.64 to +1.38) | +0.50 (+0.27 to +0.75) | +0.62 (+0.20 to +1.03) | +1.16 (+0.71 to +1.66) | +1.36 (+0.84 to +1.89) | +1.34 (+0.85 to +1.84) |
| chrono_qkv_s2 minus blocks_qkv_s2 | +1.26 (+0.96 to +1.58) | +1.26 (+0.95 to +1.57) | +1.31 (+0.71 to +1.89) | +0.88 (+0.47 to +1.29) | +0.90 (+0.49 to +1.31) | +0.49 (+0.22 to +0.75) | +0.61 (+0.17 to +1.04) | +0.94 (+0.40 to +1.50) | +1.33 (+0.82 to +1.88) | +1.52 (+1.00 to +2.03) |
| canon_all minus blocks_all | +1.11 (+0.76 to +1.47) | +1.11 (+0.75 to +1.47) | +0.29 (-0.61 to +1.29) | +0.58 (+0.05 to +1.11) | +0.60 (+0.06 to +1.14) | +0.50 (+0.21 to +0.80) | +0.45 (-0.06 to +0.95) | +0.81 (+0.12 to +1.50) | +1.29 (+0.68 to +1.97) | +1.23 (+0.69 to +1.78) |
| canon_all_s2 minus blocks_all_s2 | +1.15 (+0.77 to +1.54) | +1.15 (+0.76 to +1.54) | +0.50 (-0.40 to +1.34) | +0.57 (+0.08 to +1.06) | +0.56 (+0.06 to +1.07) | +0.65 (+0.34 to +0.95) | +0.28 (-0.24 to +0.82) | +0.83 (+0.18 to +1.49) | +1.26 (+0.60 to +2.00) | +1.36 (+0.73 to +1.99) |
| canon_qkv minus blocks_qkv | +1.14 (+0.85 to +1.41) | +1.14 (+0.83 to +1.44) | +1.00 (+0.48 to +1.55) | +0.71 (+0.35 to +1.05) | +0.72 (+0.35 to +1.06) | +0.46 (+0.23 to +0.69) | +0.52 (+0.14 to +0.93) | +0.82 (+0.34 to +1.31) | +1.25 (+0.70 to +1.84) | +1.33 (+0.87 to +1.83) |
| canon_qkv_s2 minus blocks_qkv_s2 | +1.16 (+0.86 to +1.46) | +1.16 (+0.87 to +1.46) | +1.17 (+0.62 to +1.75) | +0.68 (+0.31 to +1.06) | +0.71 (+0.33 to +1.10) | +0.43 (+0.20 to +0.66) | +0.59 (+0.19 to +0.98) | +0.80 (+0.24 to +1.33) | +1.36 (+0.87 to +1.88) | +1.32 (+0.83 to +1.82) |
| chrono_all minus base | +0.51 (-0.04 to +1.00) | +0.51 (-0.05 to +1.07) | +0.54 (-0.88 to +1.86) | +0.89 (+0.14 to +1.63) | +0.94 (+0.17 to +1.70) | -0.16 (-0.82 to +0.51) | +0.72 (-0.35 to +1.73) | +0.47 (-0.58 to +1.47) | +0.97 (+0.11 to +1.81) | +0.09 (-0.95 to +1.01) |
| chrono_all_s2 minus base | +0.70 (+0.13 to +1.26) | +0.70 (+0.12 to +1.29) | +0.88 (-0.54 to +2.34) | +1.18 (+0.41 to +1.97) | +1.24 (+0.48 to +2.07) | -0.13 (-0.75 to +0.51) | +0.88 (-0.20 to +1.87) | +0.58 (-0.46 to +1.67) | +1.47 (+0.58 to +2.34) | +0.06 (-1.01 to +1.01) |
| chrono_qkv minus base | +0.07 (-0.42 to +0.54) | +0.07 (-0.44 to +0.58) | -0.25 (-1.44 to +0.88) | +0.35 (-0.29 to +1.00) | +0.43 (-0.24 to +1.13) | -0.02 (-0.64 to +0.63) | +0.10 (-0.89 to +1.03) | -0.19 (-1.06 to +0.71) | +0.77 (+0.03 to +1.47) | -0.37 (-1.32 to +0.49) |
| chrono_qkv_s2 minus base | +0.03 (-0.49 to +0.53) | +0.03 (-0.51 to +0.57) | -0.29 (-1.51 to +0.94) | +0.30 (-0.38 to +1.00) | +0.37 (-0.32 to +1.09) | -0.01 (-0.64 to +0.69) | +0.04 (-0.98 to +1.01) | -0.30 (-1.25 to +0.66) | +0.83 (+0.05 to +1.58) | -0.45 (-1.39 to +0.40) |
| chrono_all minus stories_all | -0.45 (-1.20 to +0.27) | -0.45 (-1.23 to +0.33) | +0.34 (-1.27 to +2.03) | +0.48 (-0.41 to +1.42) | +0.64 (-0.26 to +1.58) | -1.15 (-1.96 to -0.30) | +1.08 (-0.28 to +2.38) | -0.02 (-1.37 to +1.44) | -0.90 (-2.34 to +0.40) | -0.43 (-1.80 to +0.90) |
| chrono_all_s2 minus stories_all | -0.26 (-1.04 to +0.49) | -0.26 (-1.05 to +0.54) | +0.69 (-0.97 to +2.43) | +0.77 (-0.13 to +1.74) | +0.94 (+0.02 to +1.91) | -1.13 (-1.93 to -0.28) | +1.25 (-0.11 to +2.53) | +0.09 (-1.27 to +1.62) | -0.40 (-1.93 to +0.94) | -0.46 (-1.90 to +0.96) |
| chrono_qkv minus stories_qkv | -0.81 (-1.63 to +0.00) | -0.81 (-1.66 to +0.04) | +0.14 (-1.57 to +2.01) | +0.36 (-0.62 to +1.43) | +0.54 (-0.45 to +1.58) | -0.81 (-1.61 to +0.04) | +0.27 (-1.11 to +1.54) | -0.22 (-1.64 to +1.32) | -0.71 (-2.25 to +0.66) | -1.50 (-3.06 to +0.04) |
| chrono_qkv_s2 minus stories_qkv | -0.85 (-1.70 to -0.02) | -0.85 (-1.72 to +0.01) | +0.10 (-1.69 to +1.99) | +0.31 (-0.72 to +1.41) | +0.48 (-0.56 to +1.55) | -0.80 (-1.59 to +0.08) | +0.21 (-1.21 to +1.47) | -0.34 (-1.85 to +1.31) | -0.65 (-2.18 to +0.70) | -1.57 (-3.14 to -0.06) |
| blocks_all minus base | -0.45 (-1.03 to +0.08) | -0.45 (-1.02 to +0.13) | +0.06 (-1.45 to +1.54) | +0.31 (-0.45 to +1.07) | +0.35 (-0.45 to +1.12) | -0.54 (-1.15 to +0.11) | +0.27 (-0.79 to +1.21) | -0.34 (-1.41 to +0.65) | +0.13 (-0.80 to +0.98) | -1.14 (-2.12 to -0.26) |
| blocks_all_s2 minus base | -0.84 (-1.39 to -0.36) | -0.84 (-1.42 to -0.27) | -0.61 (-1.99 to +0.79) | +0.04 (-0.73 to +0.81) | +0.08 (-0.70 to +0.88) | -0.95 (-1.57 to -0.31) | +0.43 (-0.59 to +1.35) | -0.41 (-1.34 to +0.52) | -0.46 (-1.37 to +0.40) | -1.66 (-2.67 to -0.79) |
| blocks_qkv minus base | -1.22 (-1.75 to -0.67) | -1.22 (-1.78 to -0.65) | -1.59 (-2.87 to -0.30) | -0.64 (-1.37 to +0.13) | -0.58 (-1.34 to +0.23) | -0.53 (-1.13 to +0.12) | -0.52 (-1.48 to +0.41) | -1.35 (-2.38 to -0.39) | -0.59 (-1.54 to +0.30) | -1.71 (-2.70 to -0.82) |
| blocks_qkv_s2 minus base | -1.23 (-1.76 to -0.71) | -1.23 (-1.78 to -0.68) | -1.60 (-2.86 to -0.40) | -0.58 (-1.28 to +0.16) | -0.53 (-1.26 to +0.23) | -0.49 (-1.07 to +0.12) | -0.57 (-1.54 to +0.31) | -1.24 (-2.23 to -0.31) | -0.49 (-1.40 to +0.37) | -1.97 (-2.95 to -1.08) |

## The 189 quotation pairs

The same tables, shorter: the first run of each arm and recipe only. The second runs are in the saved files.

| arm | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | sC | control side adjusted |
|---|---|---|---|---|---|---|---|
| base | +11.21 (+9.92 to +12.64) | +11.21 (+9.74 to +12.67) | +9.69 (+6.80 to +13.24) | +10.80 (+9.00 to +12.77) | +10.70 (+8.87 to +12.81) | +2.39 (+1.35 to +3.53) | +8.93 (+7.19 to +10.70) |
| canon_all | +11.53 (+10.28 to +12.98) | +11.53 (+10.12 to +12.94) | +10.78 (+8.11 to +13.81) | +11.28 (+9.77 to +13.11) | +11.15 (+9.56 to +13.07) | +1.20 (+0.36 to +1.96) | +10.39 (+8.81 to +12.22) |
| canon_qkv | +11.33 (+10.20 to +12.67) | +11.33 (+10.02 to +12.63) | +11.09 (+8.57 to +14.05) | +11.46 (+9.97 to +13.21) | +11.44 (+9.90 to +13.23) | +0.96 (+0.15 to +1.71) | +10.41 (+8.98 to +12.07) |
| scrambled_all | +1.77 (+1.28 to +2.34) | +1.77 (+1.27 to +2.27) | +2.61 (+1.36 to +4.30) | +2.29 (+1.53 to +3.26) | +2.31 (+1.53 to +3.28) | +0.45 (-0.27 to +1.24) | +1.33 (+0.44 to +2.23) |
| scrambled_qkv | +3.26 (+2.71 to +3.90) | +3.26 (+2.67 to +3.86) | +4.07 (+2.73 to +5.82) | +3.83 (+3.00 to +4.85) | +3.79 (+2.93 to +4.84) | +0.22 (-0.41 to +0.89) | +3.06 (+2.25 to +3.89) |
| stories_all | +13.61 (+11.88 to +15.61) | +13.61 (+11.73 to +15.48) | +12.15 (+8.71 to +16.41) | +13.04 (+10.88 to +15.36) | +13.11 (+10.92 to +15.55) | +2.89 (+1.48 to +4.33) | +10.84 (+8.57 to +13.19) |
| stories_qkv | +13.04 (+11.22 to +15.04) | +13.04 (+11.10 to +14.97) | +11.42 (+7.42 to +16.13) | +12.33 (+9.94 to +14.91) | +12.41 (+10.03 to +15.05) | +2.98 (+1.36 to +4.92) | +10.19 (+7.54 to +12.70) |
| chrono_all | +11.23 (+10.01 to +12.64) | +11.23 (+9.83 to +12.63) | +9.96 (+6.96 to +13.51) | +10.90 (+9.34 to +12.89) | +10.65 (+8.98 to +12.76) | +0.93 (+0.06 to +1.71) | +10.34 (+8.90 to +12.12) |
| chrono_qkv | +11.47 (+10.30 to +12.89) | +11.47 (+10.10 to +12.84) | +11.01 (+8.28 to +14.17) | +11.50 (+9.88 to +13.46) | +11.47 (+9.82 to +13.58) | +1.01 (+0.10 to +1.83) | +10.51 (+9.03 to +12.24) |
| blocks_all | +9.84 (+8.52 to +11.44) | +9.84 (+8.30 to +11.37) | +8.50 (+5.32 to +12.36) | +9.59 (+7.74 to +11.93) | +9.55 (+7.68 to +11.94) | +0.37 (-0.43 to +1.09) | +9.49 (+7.88 to +11.41) |
| blocks_qkv | +8.52 (+7.42 to +9.92) | +8.52 (+7.24 to +9.81) | +7.92 (+5.30 to +11.06) | +8.45 (+6.91 to +10.38) | +8.44 (+6.84 to +10.48) | +0.53 (-0.19 to +1.19) | +8.02 (+6.62 to +9.72) |

| difference | published margin | with the record's interval | subset: a no more cited | equal count | equal count and base loss | difference in sC | control side adjusted | third 1 | third 2 | third 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| canon_all minus scrambled_all | +9.76 (+8.67 to +10.98) | +9.76 (+8.57 to +10.95) | +8.17 (+6.01 to +10.64) | +8.99 (+7.76 to +10.51) | +8.84 (+7.50 to +10.53) | +0.74 (-0.17 to +1.56) | +9.05 (+7.66 to +10.61) | +8.36 (+6.53 to +10.28) | +11.61 (+9.55 to +13.86) | +9.32 (+7.69 to +11.15) |
| canon_qkv minus scrambled_qkv | +8.06 (+7.23 to +9.11) | +8.06 (+7.09 to +9.03) | +7.02 (+5.16 to +9.03) | +7.63 (+6.57 to +8.88) | +7.64 (+6.53 to +8.97) | +0.75 (+0.06 to +1.39) | +7.35 (+6.22 to +8.63) | +6.87 (+5.29 to +8.63) | +9.66 (+8.01 to +11.32) | +7.66 (+6.30 to +9.35) |
| canon_all minus base | +0.32 (-0.70 to +1.43) | +0.32 (-0.65 to +1.29) | +1.09 (-1.16 to +3.63) | +0.48 (-0.68 to +1.75) | +0.45 (-0.78 to +1.79) | -1.19 (-2.42 to -0.13) | +1.46 (+0.02 to +3.12) | +0.39 (-1.33 to +2.33) | +0.65 (-1.30 to +2.61) | -0.06 (-1.94 to +1.84) |
| canon_qkv minus base | +0.12 (-0.79 to +1.02) | +0.12 (-0.74 to +0.98) | +1.40 (-0.34 to +3.12) | +0.66 (-0.32 to +1.70) | +0.73 (-0.25 to +1.82) | -1.42 (-2.54 to -0.44) | +1.48 (+0.23 to +2.85) | +0.56 (-0.97 to +2.05) | +0.41 (-1.16 to +1.92) | -0.62 (-2.48 to +1.28) |
| canon_all minus stories_all | -2.08 (-3.43 to -0.72) | -2.08 (-3.38 to -0.77) | -1.37 (-4.13 to +1.17) | -1.76 (-3.25 to -0.26) | -1.96 (-3.51 to -0.47) | -1.70 (-3.06 to -0.45) | -0.46 (-2.29 to +1.40) | -2.09 (-4.38 to +0.09) | -1.68 (-3.94 to +0.54) | -2.46 (-4.94 to -0.38) |
| canon_qkv minus stories_qkv | -1.71 (-3.19 to -0.26) | -1.71 (-3.08 to -0.34) | -0.33 (-2.96 to +2.44) | -0.88 (-2.48 to +0.81) | -0.98 (-2.60 to +0.66) | -2.02 (-3.82 to -0.51) | +0.22 (-1.75 to +2.42) | -1.45 (-3.74 to +0.84) | -1.33 (-3.83 to +1.11) | -2.35 (-5.12 to +0.08) |
| scrambled_all minus base | -9.44 (-10.68 to -8.24) | -9.44 (-10.68 to -8.19) | -7.08 (-9.61 to -4.86) | -8.51 (-10.03 to -7.03) | -8.39 (-10.00 to -6.95) | -1.93 (-2.96 to -0.90) | -7.59 (-9.10 to -6.11) | -7.97 (-10.07 to -5.95) | -10.96 (-13.09 to -8.94) | -9.38 (-11.42 to -7.09) |
| scrambled_qkv minus base | -7.95 (-9.12 to -6.84) | -7.95 (-9.10 to -6.79) | -5.62 (-7.93 to -3.54) | -6.98 (-8.39 to -5.59) | -6.91 (-8.38 to -5.59) | -2.17 (-3.11 to -1.24) | -5.87 (-7.28 to -4.38) | -6.31 (-8.29 to -4.39) | -9.25 (-11.09 to -7.40) | -8.27 (-10.27 to -6.20) |
| stories_all minus base | +2.40 (+1.13 to +3.73) | +2.40 (+1.19 to +3.61) | +2.46 (+0.25 to +4.84) | +2.23 (+0.96 to +3.55) | +2.41 (+1.11 to +3.74) | +0.51 (-0.55 to +1.56) | +1.92 (+0.61 to +3.38) | +2.48 (+0.59 to +4.50) | +2.32 (+0.16 to +4.61) | +2.40 (+0.30 to +4.96) |
| stories_qkv minus base | +1.83 (+0.46 to +3.28) | +1.83 (+0.55 to +3.11) | +1.73 (-0.97 to +4.18) | +1.53 (-0.04 to +3.00) | +1.71 (+0.18 to +3.21) | +0.60 (-0.79 to +2.03) | +1.26 (-0.51 to +3.14) | +2.02 (-0.17 to +4.05) | +1.74 (-0.47 to +4.03) | +1.73 (-0.72 to +4.68) |
| chrono_all minus canon_all | -0.30 (-0.92 to +0.31) | -0.30 (-0.96 to +0.36) | -0.81 (-2.25 to +0.64) | -0.39 (-1.14 to +0.44) | -0.50 (-1.28 to +0.35) | -0.27 (-0.81 to +0.23) | -0.05 (-0.75 to +0.72) | -0.97 (-1.96 to +0.10) | +0.03 (-1.25 to +1.22) | +0.04 (-1.05 to +1.04) |
| chrono_qkv minus canon_qkv | +0.14 (-0.20 to +0.51) | +0.14 (-0.23 to +0.52) | -0.08 (-0.81 to +0.68) | +0.04 (-0.36 to +0.48) | +0.04 (-0.40 to +0.51) | +0.05 (-0.21 to +0.30) | +0.10 (-0.30 to +0.53) | -0.01 (-0.54 to +0.55) | +0.03 (-0.46 to +0.54) | +0.41 (-0.23 to +1.11) |
| chrono_all minus blocks_all | +1.39 (+0.66 to +2.16) | +1.39 (+0.63 to +2.16) | +1.46 (-0.16 to +2.98) | +1.30 (+0.33 to +2.32) | +1.09 (+0.11 to +2.16) | +0.57 (-0.01 to +1.22) | +0.85 (-0.04 to +1.74) | +1.32 (-0.09 to +2.87) | +1.55 (+0.21 to +2.87) | +1.30 (+0.33 to +2.23) |
| chrono_qkv minus blocks_qkv | +2.95 (+2.44 to +3.52) | +2.95 (+2.34 to +3.55) | +3.08 (+2.04 to +4.16) | +3.04 (+2.43 to +3.68) | +3.03 (+2.41 to +3.64) | +0.48 (-0.04 to +1.00) | +2.49 (+1.89 to +3.12) | +3.15 (+2.12 to +4.35) | +3.04 (+2.18 to +3.88) | +2.64 (+1.80 to +3.56) |
| canon_all minus blocks_all | +1.69 (+0.94 to +2.48) | +1.69 (+0.92 to +2.47) | +2.27 (+0.52 to +3.90) | +1.69 (+0.65 to +2.61) | +1.60 (+0.53 to +2.57) | +0.83 (+0.25 to +1.49) | +0.90 (-0.20 to +1.85) | +2.29 (+0.89 to +3.64) | +1.53 (+0.20 to +2.95) | +1.26 (+0.11 to +2.41) |
| canon_qkv minus blocks_qkv | +2.80 (+2.35 to +3.29) | +2.80 (+2.25 to +3.35) | +3.17 (+2.17 to +4.16) | +3.00 (+2.40 to +3.65) | +2.99 (+2.39 to +3.61) | +0.43 (+0.02 to +0.91) | +2.39 (+1.80 to +2.96) | +3.16 (+2.15 to +4.34) | +3.01 (+2.14 to +3.84) | +2.23 (+1.61 to +2.92) |
| chrono_all minus base | +0.02 (-1.09 to +1.16) | +0.02 (-1.00 to +1.05) | +0.28 (-2.16 to +2.79) | +0.09 (-1.27 to +1.54) | -0.06 (-1.41 to +1.31) | -1.45 (-2.86 to -0.22) | +1.41 (-0.08 to +3.14) | -0.58 (-2.45 to +1.39) | +0.67 (-1.26 to +2.67) | -0.02 (-1.92 to +2.02) |
| chrono_qkv minus base | +0.27 (-0.72 to +1.26) | +0.27 (-0.65 to +1.18) | +1.32 (-0.60 to +3.27) | +0.69 (-0.36 to +1.84) | +0.77 (-0.29 to +1.91) | -1.38 (-2.59 to -0.30) | +1.58 (+0.23 to +3.13) | +0.55 (-1.11 to +2.22) | +0.44 (-1.10 to +2.00) | -0.20 (-2.12 to +1.84) |
| chrono_all minus stories_all | -2.38 (-3.91 to -0.92) | -2.38 (-3.78 to -0.97) | -2.19 (-4.89 to +0.59) | -2.14 (-3.76 to -0.46) | -2.47 (-4.08 to -0.84) | -1.96 (-3.43 to -0.68) | -0.50 (-2.25 to +1.33) | -3.06 (-5.40 to -0.82) | -1.65 (-3.96 to +0.64) | -2.42 (-5.10 to -0.24) |
| chrono_qkv minus stories_qkv | -1.57 (-3.02 to -0.12) | -1.57 (-2.91 to -0.23) | -0.41 (-3.11 to +2.29) | -0.84 (-2.45 to +0.81) | -0.94 (-2.57 to +0.70) | -1.98 (-3.94 to -0.36) | +0.32 (-1.73 to +2.67) | -1.47 (-3.77 to +0.83) | -1.30 (-3.67 to +1.11) | -1.93 (-4.56 to +0.40) |
| blocks_all minus base | -1.37 (-2.53 to -0.22) | -1.37 (-2.44 to -0.29) | -1.18 (-3.34 to +0.93) | -1.21 (-2.54 to +0.13) | -1.15 (-2.50 to +0.18) | -2.02 (-3.35 to -0.88) | +0.56 (-0.99 to +2.31) | -1.90 (-3.84 to +0.07) | -0.88 (-3.02 to +1.19) | -1.32 (-3.12 to +0.68) |
| blocks_qkv minus base | -2.68 (-3.63 to -1.74) | -2.68 (-3.56 to -1.80) | -1.77 (-3.63 to +0.05) | -2.35 (-3.47 to -1.24) | -2.26 (-3.37 to -1.14) | -1.86 (-3.08 to -0.82) | -0.91 (-2.14 to +0.57) | -2.60 (-4.27 to -0.90) | -2.60 (-4.30 to -1.07) | -2.85 (-4.71 to -0.92) |

## The slopes

Slopes of the kind the control side adjustment uses, on the 600 pairs, with the same 2000 draws. The rows chrono_all and blocks_all in this table are on the 600 pairs too, not on round 5's 599. C on the control's count is sC. A on a's count is the same test on a's own side. The two on base's loss use base's loss per token in context. The last is the margin on log(1 + the votes of the link from a to b).

| arm | C on log(1+control count) | A on log(1+a count) | C on control's base loss (nats/token, in context) | A on a's base loss (nats/token, in context) | margin on log(1+a-b link votes) |
|---|---|---|---|---|---|
| base | +1.33 (+0.63 to +1.97) | +0.47 (-0.82 to +1.63) | -1.53 (-3.49 to +0.72) | -2.02 (-4.67 to +0.90) | +0.36 (-0.66 to +1.37) |
| canon_all | +1.30 (+0.81 to +1.80) | +0.29 (-0.40 to +1.01) | +0.09 (-1.54 to +1.70) | -1.88 (-4.04 to +0.33) | +0.34 (-0.61 to +1.36) |
| canon_all_s2 | +1.01 (+0.58 to +1.45) | +0.10 (-0.59 to +0.84) | -0.52 (-2.10 to +1.06) | -1.88 (-3.67 to +0.08) | +0.24 (-0.69 to +1.23) |
| canon_qkv | +1.26 (+0.86 to +1.67) | +0.33 (-0.31 to +0.99) | -0.25 (-1.64 to +1.10) | -1.69 (-3.47 to +0.12) | +0.62 (-0.23 to +1.49) |
| scrambled_all | +0.49 (+0.19 to +0.79) | +0.25 (-0.18 to +0.67) | -0.55 (-1.48 to +0.36) | -0.72 (-1.81 to +0.30) | +0.05 (-0.13 to +0.22) |
| stories_all | +2.32 (+1.47 to +3.17) | +0.41 (-1.08 to +1.78) | -3.25 (-5.62 to -0.81) | -2.23 (-4.87 to +0.76) | +0.44 (-0.73 to +1.67) |
| chrono_all | +1.17 (+0.72 to +1.65) | +0.26 (-0.45 to +1.01) | -0.29 (-1.95 to +1.32) | -2.05 (-4.04 to -0.04) | +0.28 (-0.59 to +1.23) |
| blocks_all | +0.79 (+0.36 to +1.23) | +0.44 (-0.21 to +1.10) | -0.73 (-2.25 to +0.78) | -2.15 (-4.41 to +0.09) | +0.56 (-0.30 to +1.48) |

The sC of every arm, with its margin adjusted, is in the arm tables above (column `sC`).

## What the notes say, checked against these figures

A treatment shows a figure above zero when the lower end of its interval is over zero, and below zero when the upper end is under zero. The script that generated this file, which is not published here, checked each line below against the saved figures.

- Counts, 600 pairs: the median count of a is 22 and of the control 4. a is the more cited in 81% of the pairs. a is no more cited than its control in 112 pairs.
- b is among a's counted verses in 600 of the 600 pairs and among the control's in 0. The rank correlation of a's count with the votes of its link to b is 0.23.
- Base's slope of the margin on the gap in log(1 + count) is +0.76 (+0.27 to +1.26), shown above zero. Base's sC, the slope of C on log(1 + the control's count), is +1.33 (+0.63 to +1.97), shown above zero.
- Canon minus scrambled, four cells (`all`, `all_s2`, `qkv`, `qkv_s2`) under each of the three treatments: 12 of 12 shown above zero. The lowest lower end is +1.81.
- Canon minus stories in recipe qkv, both runs, under each treatment: 0 of 6 shown below zero. As published it is shown below zero in both runs.
- Stories minus base, both recipes, under each treatment: 0 of 6 shown above zero. As published it is shown above zero in both.
- Base's margin is +4.72 as published, +3.71 at equal count and +2.95 control side adjusted. In the subset it is +4.81 (+3.27 to +6.54).
- Scrambled minus base is 2.54 to 3.05 nats below zero under equal count and control side (eight cells, all shown below zero). In the subset it is 3.63 to 4.13 (four cells, all shown below zero).
- The rule "the Bible's links mirrored" needs canon above base and above stories in both runs. It is met in 0 of the six cases (three treatments, two recipes). Round 5's rule for chrono is met in 0 of six.
- Chrono minus canon, 599 pairs, three treatments and two recipes: both runs shown different from zero in 0 of the six cases. Runs shown above zero: under equal count recipe all run 2 (+0.56), recipe qkv run 1 (+0.28); under control side 0; in the subset recipe all run 2 (+0.99). Shown below zero in 0 of the 12 cells.
- Chrono minus stories, 599 pairs, three treatments, two recipes, both runs: 0 of 12 shown above zero. Chrono minus base, recipe all, equal count: +0.89 and +1.18, both shown above zero (the note prints them to one decimal, +0.9 and +1.2).
- Canon minus blocks and chrono minus blocks in recipe qkv, both runs, three treatments: 12 of 12 shown above zero.
- Both recipes, the eight differences (canon minus blocks and chrono minus blocks, both runs): all eight are shown above zero under equal count only (equal count 8 of 8, control side 4 of 8, subset 5 of 8).
- Recipe all, the same four differences: at equal count 4 of 4 are shown above zero, from +0.57 to +1.14, the lowest lower end +0.03, each 0.50 to 0.73 of its published margin (+1.11, +1.15, +0.96, +1.55). Control side: 0 of 4. Subset: 1 of 4, among 112 pairs. Under control side and in the subset the number of the four shown is at most one.

## What limits this

- Every treatment was chosen after the numbers were known. None has a rule fixed beforehand. A reading that appears under one treatment and not under the others is not a result.
- The two adjustments, equal count and control side, assume a straight line in the log of one plus the count. No other shape was tried.
- The control side adjustment takes away sC times the mean gap. The mean gap is +1.335 in the 600 pairs (the saved figure, to three decimals), so for base it takes away 1.78 of +4.72. It assumes that b's expectation rises with a's count as much as it does with the control's. The slope of C on the control's count is an association: a much cited control may also lie nearer b in theme or manner, and b is itself cited (median count 20). On a's own side the slope of A on log(1 + a's count) is not shown in base: +0.47 (-0.82 to +1.63), saved as +0.470 with -0.825 to +1.628. The check did not test the two slopes against each other. Their intervals overlap, which does not by itself show that they do not differ. If a's own slope is the smaller one, the control side adjustment takes away too much.
- a's count includes its own link to b in every pair, and the control's count cannot. So part of the gap is there by construction. a's count also goes with the votes of that link (rank correlation 0.23 in the 600 pairs). So the equal count adjustment, which removes whatever goes with the gap, may remove part of the link itself. In base the slope of the margin on log(1 + those votes) is +0.36 (-0.66 to +1.37), which is not shown. That is a statement about the votes, one measure of the link, and not about the link.
- The control is not matched on base's own loss either. Base's loss in context is lower on a than on the control in 62.8% of the 600 pairs (0.468 against 0.604 nats a token). Only the column `equal count and base loss` allows for it, and the notes do not use that column.
- How the pairs were drawn explains why a is the more cited. They were drawn from the cross-references themselves, a link at a time, with a and b swapped at random, so a verse enters as a (or as b) in proportion to its links. The control was drawn from a's own book with no regard to links, except that it has none to b.
- All three treatments rest on the same count. They are not three independent checks. If the count measures only roughly what makes a verse raise b's expectation, the two adjustments, equal count and control side, take away too little, and the subset keeps part of the mismatch: the same error could run through all three.
- The subset is 112 pairs and its intervals are wide. Base's mean there is +4.81 (+3.27 to +6.54), an interval about 3.3 nats wide. Over all 600 pairs it is +4.72 (+4.06 to +5.44), about 1.4 wide. The 112 pairs are those where a is no more cited, not a random part of the 600.
- The intervals cover the draw of chapters of b. They do not cover the choice among treatments. They are one set of 2000 draws (seed 20261213); another set would move the ends of an interval, and a reading whose deciding end lies close to zero could change with it.
- Two other sets of 2000 draws (seeds 11 and 22) were made from copies of the two scripts, to see how far the ends move. Over the 117 cells the notes read, under the three treatments, an interval end moved by a median of 0.024, 0.025 and by at most 0.135, 0.192 (the two sets in that order); the largest move under either set, by treatment: equal count 0.104, control side 0.135, subset 0.192. No reading of any of those cells changed: none went across zero.
- Round 4's note reads 57 intervals (base, canon minus scrambled, canon minus base, canon minus stories, scrambled minus base and stories minus base, under the three treatments): 0 of them end within 0.06 of zero. Round 5's note reads 60 (chrono minus canon, base, stories and blocks, and canon minus blocks, under the three treatments): four end within 0.06 of zero, all of them in cells round 5's note reads: chrono_qkv minus canon_qkv, 599 pairs, equal count +0.28 (+0.06 to +0.52), the end near zero +0.055; chrono_qkv_s2 minus canon_qkv_s2, 599 pairs, equal count +0.20 (-0.04 to +0.43), the end near zero -0.045; chrono_all minus blocks_all, 599 pairs, equal count +0.58 (+0.03 to +1.10), the end near zero +0.032; canon_all minus blocks_all, 599 pairs, equal count +0.58 (+0.05 to +1.11), the end near zero +0.048. The nearest end beyond that is -0.063, in canon_all minus blocks_all, 599 pairs, control side (+0.45 (-0.06 to +0.95)). A reading that rests on one of them is the least firm.
- This file does not say how much of a W2 value is the link and how much is a's standing. It shows which of the records' readings remain under each of three treatments of standing, none of which is known to remove all of it, or only that.
