# Were the links learned? Which base reads Biblical Hebrew or Greek?

The reading was stated before any number (12 Nov 2026). It was revised the same day, after an independent review and
before any full run:
- **Links: what is read.** Every contrast compares two Bible-trained arms on the same pairs. They read the same verses equally
  often, so memorising the verses cancels out. Gain over base and the TinyStories rows are shown, not read. Units are nats per
  verse of b. Intervals (95%) resample verses b; where an arm has two runs, both must agree.
- **An arm learned its order** if, on pairs only it read side by side, it is above the scrambled arm. On Ministral it must
  also be above the other of links and wrong links. The interval must be clear of zero. For the scrambled arm, the same test
  is run against links and wrong links. Pairs read late in the pass gaining more than pairs read early is supporting
  evidence, not a requirement.
- **The Bible's links were learned more readily than an arbitrary order** if links − wrong on links pairs exceeds
  wrong − links on wrong-links pairs.
- **The links generalise** if two things hold:
  - links − wrong on same-word pairs never read together exceeds wrong − links on the wrong-links images of such pairs;
  - links − wrong is above zero on links into held-out verses.
  On Gemma and OLMo only links − scrambled exists. The scrambled arm read same-word verses apart, so there that contrast is
  an upper bound.
- **An interval spanning zero** reads: not shown, and smaller than its half-width.
- **Languages:** bases are ranked within each text, with no threshold. Reading is told from memory by the less memorised LXX,
  and by famous against obscure verses.
A negative means the model remains closer to the pattern of this world, never evidence against Scripture.

## olmo3_7b

What context a gives b over the control, in nats per verse of b: base's own value, then each arm's gain over base (shown, not read).

| | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| base | +1.53 | -0.31 | +0.76 | +1.25 | +1.30 | +1.04 | +4.51 | +1.01 | +3.66 |
| links − base | -0.07 | +0.50 | -0.69 | -0.34 | -0.44 | -0.93 | -3.20 | -0.21 | -1.65 |
| scrambled − base | -1.56 | +0.38 | -0.63 | -1.22 | -1.32 | -1.10 | -4.52 | -1.05 | -3.34 |
| tinystories − base | +0.97 | +0.10 | -0.69 | +1.10 | -0.11 | -1.43 | +0.05 | +0.55 | +2.07 |

Between Bible-trained arms on the same pairs (read): nats per verse of b, 95% interval resampling verses b.

| Contrast | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| links − scrambled | +1.49 (+1.27 to +1.70) | +0.13 (-0.04 to +0.30) | -0.06 (-0.22 to +0.11) | +0.87 (+0.68 to +1.06) | +0.88 (+0.67 to +1.08) | +0.17 (-0.01 to +0.35) | +1.32 (+1.09 to +1.55) | +0.84 (+0.40 to +1.32) | +1.69 (+1.12 to +2.29) |

Split by kind (shown, not read):

| Set, part | links − scrambled |
|---|---|
| links_own, word links | +1.18 (+0.97 to +1.40) |
| links_own, cross-references | +2.48 (+1.96 to +3.03) |
| word_unread, six words | +1.32 (+1.02 to +1.61) |
| word_unread, רוּחַ only | +0.45 (+0.20 to +0.69) |
| wrong_unread, images of six-word pairs | +0.23 (-0.01 to +0.48) |
| wrong_unread, images of רוּחַ pairs | +0.11 (-0.14 to +0.36) |
| word_held, six words | +1.38 (+0.66 to +2.09) |
| word_held, רוּחַ only | +0.31 (-0.22 to +0.90) |

Supporting evidence, recency (pairs read late in the pass should gain more if the pairs themselves were learned):

- links against scrambled on its own pairs read once (422): read in the second half +1.35, the first half +1.11; correlation with the place in the pass +0.04.
- scrambled against links on its own pairs read once (495): read in the second half +0.13, the first half -0.01; correlation with the place in the pass +0.01.

Against the reading:
- links on its own pairs: against scrambled +1.49 (+1.27 to +1.70), clear of zero: it learned its order.
  - links: one run only.
- scrambled on its own pairs: against links +0.06 (-0.11 to +0.22), not shown, smaller than ±0.17: not shown that it learned its order.
  - scrambled: one run only.
- Upper bound only (no wrong-links arm), seed 1: links − scrambled on same-word pairs never read together +0.88 (+0.67 to +1.08), into held-out verses +0.84 (+0.40 to +1.32).

## ministral3_8b

What context a gives b over the control, in nats per verse of b: base's own value, then each arm's gain over base (shown, not read).

| | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| base | +1.63 | -0.14 | +0.64 | +1.79 | +1.51 | +0.25 | +3.68 | +1.69 | +5.03 |
| links − base | +0.32 | +0.27 | -0.61 | -0.58 | -0.34 | -0.30 | -1.33 | -0.61 | -2.43 |
| links_s2 − base | +0.27 | +0.27 | -0.64 | -0.41 | -0.31 | -0.22 | -1.60 | -0.30 | -1.88 |
| scrambled − base | -1.64 | +0.14 | -0.65 | -1.77 | -1.51 | -0.26 | -3.59 | -1.72 | -4.70 |
| scrambled_s2 − base | -1.63 | +0.16 | -0.62 | -1.76 | -1.49 | -0.26 | -3.44 | -1.45 | -4.24 |
| tinystories − base | +0.54 | +0.81 | -0.61 | +1.14 | -0.26 | -0.47 | +1.95 | -1.35 | +2.69 |
| wrong − base | -1.54 | +0.21 | -0.65 | -1.75 | -1.49 | -0.28 | -3.34 | -1.43 | -4.42 |
| wrong_s2 − base | -1.57 | +0.19 | -0.69 | -1.79 | -1.51 | -0.23 | -3.51 | -1.47 | -4.22 |

Between Bible-trained arms on the same pairs (read): nats per verse of b, 95% interval resampling verses b.

| Contrast | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| links − scrambled | +1.96 (+1.73 to +2.20) | +0.12 (-0.04 to +0.30) | +0.04 (-0.13 to +0.21) | +1.19 (+1.00 to +1.39) | +1.17 (+0.94 to +1.41) | -0.04 (-0.20 to +0.12) | +2.27 (+2.00 to +2.52) | +1.11 (+0.77 to +1.50) | +2.26 (+1.66 to +2.97) |
| links − wrong | +1.87 (+1.64 to +2.08) | +0.06 (-0.11 to +0.24) | +0.04 (-0.13 to +0.21) | +1.17 (+1.00 to +1.36) | +1.15 (+0.94 to +1.38) | -0.03 (-0.19 to +0.14) | +2.01 (+1.75 to +2.26) | +0.82 (+0.48 to +1.16) | +1.99 (+1.42 to +2.69) |
| wrong − scrambled | +0.09 (+0.02 to +0.17) | +0.06 (-0.02 to +0.15) | +0.00 (-0.08 to +0.08) | +0.02 (-0.05 to +0.10) | +0.02 (-0.05 to +0.09) | -0.02 (-0.08 to +0.04) | +0.26 (+0.14 to +0.38) | +0.29 (+0.09 to +0.49) | +0.27 (-0.09 to +0.62) |
| links_s2 − scrambled_s2 | +1.90 (+1.67 to +2.13) | +0.11 (-0.08 to +0.29) | -0.02 (-0.19 to +0.17) | +1.36 (+1.17 to +1.55) | +1.18 (+0.94 to +1.42) | +0.04 (-0.14 to +0.20) | +1.84 (+1.59 to +2.12) | +1.14 (+0.66 to +1.64) | +2.36 (+1.69 to +3.15) |
| links_s2 − wrong_s2 | +1.84 (+1.61 to +2.08) | +0.07 (-0.11 to +0.26) | +0.05 (-0.11 to +0.23) | +1.38 (+1.18 to +1.57) | +1.19 (+0.96 to +1.43) | +0.01 (-0.15 to +0.18) | +1.91 (+1.63 to +2.16) | +1.17 (+0.72 to +1.66) | +2.34 (+1.73 to +3.12) |
| wrong_s2 − scrambled_s2 | +0.06 (-0.00 to +0.13) | +0.03 (-0.04 to +0.11) | -0.07 (-0.14 to +0.00) | -0.03 (-0.10 to +0.04) | -0.02 (-0.08 to +0.06) | +0.03 (-0.04 to +0.09) | -0.07 (-0.20 to +0.06) | -0.03 (-0.24 to +0.18) | +0.01 (-0.39 to +0.44) |

Split by kind (shown, not read):

| Set, part | links − scrambled | links − wrong | wrong − scrambled | links_s2 − scrambled_s2 | links_s2 − wrong_s2 | wrong_s2 − scrambled_s2 |
|---|---|---|---|---|---|---|
| links_own, word links | +1.44 (+1.22 to +1.66) | +1.36 (+1.15 to +1.58) | +0.08 (+0.01 to +0.16) | +1.50 (+1.27 to +1.75) | +1.39 (+1.17 to +1.63) | +0.11 (+0.03 to +0.18) |
| links_own, cross-references | +3.62 (+3.07 to +4.26) | +3.51 (+3.02 to +4.04) | +0.12 (-0.10 to +0.33) | +3.18 (+2.66 to +3.72) | +3.26 (+2.75 to +3.82) | -0.08 (-0.26 to +0.10) |
| word_unread, six words | +1.62 (+1.28 to +2.02) | +1.68 (+1.29 to +2.05) | -0.06 (-0.14 to +0.02) | +1.77 (+1.39 to +2.15) | +1.83 (+1.48 to +2.24) | -0.05 (-0.16 to +0.05) |
| word_unread, רוּחַ only | +0.72 (+0.51 to +0.91) | +0.62 (+0.41 to +0.82) | +0.11 (+0.00 to +0.22) | +0.59 (+0.31 to +0.87) | +0.56 (+0.29 to +0.83) | +0.02 (-0.07 to +0.12) |
| wrong_unread, images of six-word pairs | -0.03 (-0.25 to +0.18) | -0.03 (-0.25 to +0.17) | -0.00 (-0.10 to +0.09) | -0.09 (-0.33 to +0.14) | -0.11 (-0.32 to +0.10) | +0.02 (-0.08 to +0.10) |
| wrong_unread, images of רוּחַ pairs | -0.06 (-0.31 to +0.20) | -0.02 (-0.27 to +0.23) | -0.03 (-0.12 to +0.05) | +0.18 (-0.08 to +0.43) | +0.14 (-0.12 to +0.38) | +0.04 (-0.06 to +0.14) |
| word_held, six words | +1.76 (+1.22 to +2.29) | +1.39 (+0.86 to +1.95) | +0.37 (+0.09 to +0.70) | +1.81 (+0.95 to +2.65) | +1.96 (+1.13 to +2.72) | -0.16 (-0.44 to +0.12) |
| word_held, רוּחַ only | +0.46 (+0.03 to +0.93) | +0.25 (-0.17 to +0.70) | +0.21 (-0.07 to +0.48) | +0.48 (-0.05 to +1.06) | +0.38 (-0.09 to +0.86) | +0.10 (-0.20 to +0.41) |

Supporting evidence, recency (pairs read late in the pass should gain more if the pairs themselves were learned):

- links against scrambled on its own pairs read once (422): read in the second half +1.62, the first half +1.64; correlation with the place in the pass -0.01.
- wrong against scrambled on its own pairs read once (417): read in the second half +0.02, the first half +0.03; correlation with the place in the pass -0.04.
- scrambled against links on its own pairs read once (495): read in the second half +0.04, the first half -0.11; correlation with the place in the pass +0.02.
- links_s2 against scrambled_s2 on its own pairs read once (422): read in the second half +1.82, the first half +1.39; correlation with the place in the pass +0.10.
- wrong_s2 against scrambled_s2 on its own pairs read once (417): read in the second half +0.06, the first half +0.00; correlation with the place in the pass +0.01.
- scrambled_s2 against links_s2 on its own pairs read once (495): read in the second half +0.12, the first half -0.09; correlation with the place in the pass +0.05.

Against the reading:
- links on its own pairs: against scrambled +1.96 (+1.73 to +2.20), clear of zero; against wrong +1.87 (+1.64 to +2.08), clear of zero: it learned its order.
- links_s2 on its own pairs: against scrambled_s2 +1.90 (+1.67 to +2.13), clear of zero; against wrong_s2 +1.84 (+1.61 to +2.08), clear of zero: it learned its order.
  - links, both runs: it learned its order.
- wrong on its own pairs: against scrambled +0.06 (-0.02 to +0.15), not shown, smaller than ±0.09; against links -0.06 (-0.24 to +0.11), not shown, smaller than ±0.18: not shown that it learned its order.
- wrong_s2 on its own pairs: against scrambled_s2 +0.03 (-0.04 to +0.11), not shown, smaller than ±0.08; against links_s2 -0.07 (-0.26 to +0.11), not shown, smaller than ±0.18: not shown that it learned its order.
  - wrong, both runs: not shown.
- scrambled on its own pairs: against links -0.04 (-0.21 to +0.13), not shown, smaller than ±0.17; against wrong -0.00 (-0.08 to +0.08), not shown, smaller than ±0.08: not shown that it learned its order.
- scrambled_s2 on its own pairs: against links_s2 +0.02 (-0.17 to +0.19), not shown, smaller than ±0.18; against wrong_s2 +0.07 (-0.00 to +0.14), not shown, smaller than ±0.07: not shown that it learned its order.
  - scrambled, both runs: not shown.
- Learned more readily, seed 1: (links − wrong on links pairs) − (wrong − links on wrong-links pairs) = +1.93 (+1.66 to +2.20): the Bible links were learned more readily.
- Generalise, seed 1: same-word pairs never read together, links − wrong +1.15 (+0.94 to +1.38) against wrong − links on its images +0.03 (-0.14 to +0.19), difference +1.12 (+0.84 to +1.40); into held-out verses, links − wrong +0.82 (+0.48 to +1.16) (cross-references +1.99 (+1.42 to +2.69)): the links generalise.
- Learned more readily, _s2: (links − wrong on links pairs) − (wrong − links on wrong-links pairs) = +1.91 (+1.62 to +2.22): the Bible links were learned more readily.
- Generalise, _s2: same-word pairs never read together, links − wrong +1.19 (+0.96 to +1.43) against wrong − links on its images -0.01 (-0.18 to +0.15), difference +1.21 (+0.92 to +1.48); into held-out verses, links − wrong +1.17 (+0.72 to +1.66) (cross-references +2.34 (+1.73 to +3.12)): the links generalise.

## gemma4_e4b

What context a gives b over the control, in nats per verse of b: base's own value, then each arm's gain over base (shown, not read).

| | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| base | +2.36 | -0.36 | +0.46 | +3.80 | +0.65 | +0.21 | +6.68 | +2.03 | +5.63 |
| links − base | -1.10 | +0.50 | -0.50 | -3.14 | +0.00 | -0.07 | -5.22 | -0.70 | -2.08 |
| links_s2 − base | -1.10 | +0.43 | -0.48 | -3.08 | +0.01 | -0.27 | -5.21 | -1.04 | -2.00 |
| scrambled − base | -2.45 | +0.36 | -0.37 | -3.84 | -0.65 | -0.21 | -6.73 | -1.92 | -5.44 |
| scrambled_s2 − base | -2.26 | +0.41 | -0.41 | -3.77 | -0.65 | -0.21 | -6.63 | -2.13 | -5.44 |
| tinystories − base | +1.21 | +1.00 | -0.30 | -0.44 | +0.59 | -0.42 | -0.81 | -0.21 | +2.40 |

Between Bible-trained arms on the same pairs (read): nats per verse of b, 95% interval resampling verses b.

| Contrast | links_own | wrong_own | scrambled_own | links_rev | word_unread | wrong_unread | xref_unread | word_held | xref_held |
|---|---|---|---|---|---|---|---|---|---|
| links − scrambled | +1.34 (+1.15 to +1.55) | +0.13 (-0.00 to +0.29) | -0.14 (-0.28 to -0.01) | +0.70 (+0.56 to +0.84) | +0.66 (+0.51 to +0.81) | +0.14 (+0.02 to +0.27) | +1.50 (+1.24 to +1.80) | +1.22 (+0.75 to +1.70) | +3.36 (+2.53 to +4.07) |
| links_s2 − scrambled_s2 | +1.16 (+0.97 to +1.36) | +0.03 (-0.13 to +0.19) | -0.07 (-0.23 to +0.10) | +0.69 (+0.52 to +0.87) | +0.67 (+0.52 to +0.83) | -0.06 (-0.23 to +0.11) | +1.42 (+1.17 to +1.69) | +1.09 (+0.44 to +1.71) | +3.44 (+2.49 to +4.51) |

Split by kind (shown, not read):

| Set, part | links − scrambled | links_s2 − scrambled_s2 |
|---|---|---|
| links_own, word links | +0.97 (+0.80 to +1.14) | +0.88 (+0.70 to +1.07) |
| links_own, cross-references | +2.55 (+1.98 to +3.17) | +2.06 (+1.61 to +2.55) |
| word_unread, six words | +0.77 (+0.54 to +1.01) | +0.80 (+0.56 to +1.06) |
| word_unread, רוּחַ only | +0.54 (+0.38 to +0.73) | +0.53 (+0.35 to +0.71) |
| wrong_unread, images of six-word pairs | +0.14 (-0.06 to +0.34) | -0.09 (-0.35 to +0.16) |
| wrong_unread, images of רוּחַ pairs | +0.15 (-0.02 to +0.33) | -0.03 (-0.24 to +0.20) |
| word_held, six words | +1.64 (+0.96 to +2.35) | +1.32 (+0.27 to +2.28) |
| word_held, רוּחַ only | +0.80 (+0.18 to +1.47) | +0.87 (+0.04 to +1.64) |

Supporting evidence, recency (pairs read late in the pass should gain more if the pairs themselves were learned):

- links against scrambled on its own pairs read once (422): read in the second half +1.25, the first half +0.92; correlation with the place in the pass +0.10.
- scrambled against links on its own pairs read once (495): read in the second half +0.17, the first half +0.11; correlation with the place in the pass +0.03.
- links_s2 against scrambled_s2 on its own pairs read once (422): read in the second half +0.86, the first half +1.07; correlation with the place in the pass -0.07.
- scrambled_s2 against links_s2 on its own pairs read once (495): read in the second half +0.00, the first half +0.12; correlation with the place in the pass -0.05.

Against the reading:
- links on its own pairs: against scrambled +1.34 (+1.15 to +1.55), clear of zero: it learned its order.
- links_s2 on its own pairs: against scrambled_s2 +1.16 (+0.97 to +1.36), clear of zero: it learned its order.
  - links, both runs: it learned its order.
- scrambled on its own pairs: against links +0.14 (+0.01 to +0.28), clear of zero: it learned its order.
- scrambled_s2 on its own pairs: against links_s2 +0.07 (-0.10 to +0.23), not shown, smaller than ±0.17: not shown that it learned its order.
  - scrambled, both runs: the runs disagree, so it is not settled.
- Upper bound only (no wrong-links arm), seed 1: links − scrambled on same-word pairs never read together +0.66 (+0.51 to +0.81), into held-out verses +1.22 (+0.75 to +1.70).
- Upper bound only (no wrong-links arm), _s2: links − scrambled on same-word pairs never read together +0.67 (+0.52 to +0.83), into held-out verses +1.09 (+0.44 to +1.71).

## Which base reads Biblical Hebrew or Greek

Per verse, in bits, averaged over the verses: the text alone (lower is better known), what shuffling its words costs (beside log2 of the number of orders, n!), and how much the verse helps predict its own English against another verse of the same book (and that gain as a share of the English alone). Famous and obscure are the verses above the upper and at or below the lower third of cross-reference counts (not equal thirds, and in the Old Testament confounded with genre); the ratio is the text's bits over its own English's. Compare bases within a text, not texts with each other.

| Text | Model | Bits | Shuffling costs | log2 n! | Translation gain | Share of English | Famous / obscure, ratio to English | Bits in second half |
|---|---|---:|---:|---:|---|---:|---|---:|
| Hebrew, pointed (WLC) | olmo3_7b | 568 | +25 | 30 | +21.94 (+19.68 to +24.26) | 12% | 3.03 / 3.01 | 0.44 |
| Hebrew, pointed (WLC) | ministral3_8b | 215 | +119 | 30 | +32.18 (+30.63 to +33.89) | 33% | 2.41 / 2.11 | 0.37 |
| Hebrew, pointed (WLC) | gemma4_e4b | 449 | +88 | 30 | +66.87 (+62.76 to +71.37) | 28% | 1.87 / 1.87 | 0.41 |
| Hebrew, consonants only | olmo3_7b | 277 | +13 | 30 | +21.57 (+19.08 to +24.16) | 11% | 1.46 / 1.48 | 0.45 |
| Hebrew, consonants only | ministral3_8b | 168 | +45 | 30 | +28.00 (+26.30 to +29.75) | 29% | 1.89 / 1.65 | 0.40 |
| Hebrew, consonants only | gemma4_e4b | 305 | +20 | 30 | +60.96 (+56.66 to +65.40) | 25% | 1.28 / 1.28 | 0.41 |
| Greek, LXX (Swete), same verses | olmo3_7b | 426 | +75 | 70 | +28.11 (+25.48 to +30.95) | 15% | 2.24 / 2.32 | 0.42 |
| Greek, LXX (Swete), same verses | ministral3_8b | 222 | +121 | 70 | +23.41 (+21.56 to +25.33) | 25% | 2.35 / 2.27 | 0.39 |
| Greek, LXX (Swete), same verses | gemma4_e4b | 411 | +143 | 70 | +57.28 (+52.88 to +61.97) | 24% | 1.63 / 1.78 | 0.41 |
| English (BSB), OT verses | olmo3_7b | 194 | +157 | 84 | – | – | 1.00 / 1.00 | 0.42 |
| English (BSB), OT verses | ministral3_8b | 101 | +189 | 84 | – | – | 1.00 / 1.00 | 0.28 |
| English (BSB), OT verses | gemma4_e4b | 243 | +232 | 84 | – | – | 1.00 / 1.00 | 0.35 |
| Greek, NT (SBLGNT) | olmo3_7b | 364 | +63 | 54 | +30.95 (+28.55 to +33.54) | 21% | 2.52 / 2.39 | 0.42 |
| Greek, NT (SBLGNT) | ministral3_8b | 147 | +139 | 54 | +24.55 (+23.15 to +26.12) | 34% | 2.13 / 1.90 | 0.31 |
| Greek, NT (SBLGNT) | gemma4_e4b | 318 | +141 | 54 | +70.16 (+65.54 to +74.86) | 35% | 1.73 / 1.56 | 0.40 |
| English (BSB), NT verses | olmo3_7b | 154 | +159 | 72 | – | – | 1.00 / 1.00 | 0.40 |
| English (BSB), NT verses | ministral3_8b | 75 | +186 | 72 | – | – | 1.00 / 1.00 | 0.20 |
| English (BSB), NT verses | gemma4_e4b | 201 | +221 | 72 | – | – | 1.00 / 1.00 | 0.32 |

