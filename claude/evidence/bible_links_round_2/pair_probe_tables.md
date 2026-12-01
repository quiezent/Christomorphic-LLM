# Round 2: were particular links learned, and carried beyond base?

THE READING, fixed before any round-2 adapter was scored (14 Nov 2026):
- R1, particular links learned. For each verse b that has a cross-reference partner read with it twice and another never read with it
  (both partners read elsewhere), take log p(b | dose-2 partner) − log p(b | dose-0 partner). Average pairs_links minus pairs_scrambled.
  Learned if the 95% interval is above zero in both runs. Same-word links (Isaiah 11:2's seven words) are read the same way,
  separately. Shown beside it: the same net of base, dose 1, and the 25% and 50% checkpoints.
- Intervals are normal 95% intervals in which items sharing any verse, in any role, may covary (multiway clustering).
- R2, carried beyond base. On cross-references from a read verse into a verse no arm read (held out, or unread in the pair graph),
  log p(b | a) − log p(b | matched control). pairs_links minus base. Carried if the interval is above zero in both runs.
  pairs_tinystories − base is shown beside it: on the walks, continuous text of any kind raised this measure by about +2 nats,
  so R2 may fail as an effect of the format, and a pass does not by itself credit the Bible's links.
- Predicted half-widths, from the step-0 calibration (the old walk adapters on these sets, 14 Nov): R1 about ±0.4 nats on
  cross-references and ±0.3 on same-word links; R2 about ±0.8. A real effect smaller than these will read as not shown.
  The same calibration gives the prior for R2: walk links − base was −1.4 (−2.2 to −0.6) and walk scrambled − base −3.9 into
  verses neither read. Base, which saw no dose, gives R1 +0.47 (−0.28 to +1.22) on cross-references, as random assignment should.
- Shown, not read: each arm on its own pairs; the letter check (recall of each verse's last two thirds from its first third); the
  12 Nov pair sets; the replies.
- An interval spanning zero reads: not shown. A negative means the model remains closer to the pattern of this world, never
  evidence against Scripture.

## R1: particular links learned

log p(b | partner read twice) − log p(b | partner never read with it), nats per verse of b, mean (95% interval).

| | cross-references | same-word links |
|---|---|---|
| base | +0.47 (-0.28 to +1.22) | -0.88 (-2.50 to +0.74) |
| pairs_links − pairs_scrambled | +2.23 (+1.93 to +2.53) | +1.79 (+1.38 to +2.19) |
| pairs_links_s2 − pairs_scrambled_s2 | +2.09 (+1.77 to +2.42) | +1.54 (+1.25 to +1.82) |
| pairs_links − base | +1.87 (+1.16 to +2.57) | +2.79 (+1.06 to +4.53) |
| pairs_links_s2 − base | +1.71 (+0.98 to +2.45) | +2.43 (+0.79 to +4.08) |
| pairs_scrambled − base | -0.37 (-1.10 to +0.37) | +1.01 (-0.61 to +2.62) |
| pairs_tinystories − base | +0.39 (-0.67 to +1.46) | -1.25 (-3.11 to +0.61) |
| pairs_links_c25 − pairs_scrambled_c25 | +0.68 (+0.37 to +1.00) | +0.58 (+0.13 to +1.04) |
| pairs_links_c50 − pairs_scrambled_c50 | +0.97 (+0.71 to +1.22) | +0.98 (+0.48 to +1.49) |
| links − scrambled (old walk adapters: calibration only) | +0.04 (-0.37 to +0.44) | -0.13 (-0.42 to +0.17) |
| links − base (old walk adapters: calibration only) | -0.31 (-0.98 to +0.35) | +0.71 (-0.93 to +2.34) |

Dose 1 against dose 0, the same way (items with a dose-1 partner):

| | cross-references | same-word links |
|---|---|---|
| pairs_links − pairs_scrambled | +1.29 (+0.95 to +1.62) | +1.19 (+0.83 to +1.55) |
| pairs_links_s2 − pairs_scrambled_s2 | +1.19 (+0.85 to +1.54) | +0.98 (+0.64 to +1.32) |

## R2: carried beyond base, into verses no arm read

log p(b | a) − log p(b | matched control), each arm minus base, nats per verse of b. Base's own value first.

| | into unread verses | its own read pairs (links) | the scrambled arm's pairs |
|---|---|---|---|
| base | +4.56 (+3.72 to +5.40) | +2.93 (+2.10 to +3.75) | +0.41 (-0.30 to +1.11) |
| pairs_links − base | -0.94 (-1.53 to -0.34) | +1.03 (+0.28 to +1.79) | +0.01 (-0.69 to +0.70) |
| pairs_links_s2 − base | -1.26 (-1.96 to -0.56) | +0.52 (-0.25 to +1.29) | -0.25 (-0.94 to +0.44) |
| pairs_scrambled − base | -3.87 (-4.64 to -3.11) | -2.77 (-3.57 to -1.96) | -0.20 (-0.89 to +0.49) |
| pairs_scrambled_s2 − base | -3.83 (-4.58 to -3.07) | -2.71 (-3.52 to -1.89) | -0.19 (-0.90 to +0.52) |
| pairs_tinystories − base | +2.51 (+1.85 to +3.18) | +0.64 (-0.43 to +1.72) | +1.02 (-0.01 to +2.06) |
| pairs_links_c25 − base | -1.36 (-1.88 to -0.84) | -0.19 (-0.92 to +0.54) | +0.10 (-0.59 to +0.78) |
| pairs_links_c50 − base | -1.85 (-2.47 to -1.23) | -0.35 (-1.08 to +0.38) | -0.14 (-0.81 to +0.53) |
| links − base | -1.40 (-2.21 to -0.59) | -0.57 (-1.32 to +0.18) | -0.25 (-0.92 to +0.42) |
| scrambled − base | -3.89 (-4.84 to -2.94) | -2.63 (-3.44 to -1.82) | -0.41 (-1.11 to +0.30) |

Opening and rest: R1's links − scrambled and R2's links − base, split into b's first 8 tokens and the rest.

| | R1 cross-ref, opening | rest | R2, opening | rest |
|---|---|---|---|---|
| pairs_links | +2.02 | +0.21 | -0.44 | -0.50 |
| pairs_links_s2 | +1.93 | +0.16 | -0.61 | -0.65 |

## The letter: each verse's last two thirds, given its first third

Nats per verse (arm − base; negative is worse), and the share of verses the model would have finished word for word.

| | walk_read | pair_read | held | unread |
|---|---|---|---|---|
| base | -22.2 nats, 3% | -19.8 nats, 4% | -28.3 nats, 1% | -27.0 nats, 0% |
| links | +14.2, 8% | +6.2, 5% | -7.4, 0% | -7.9, 0% |
| pairs_links | +14.1, 34% | +14.5, 38% | -5.6, 0% | -5.0, 1% |
| pairs_links_s2 | +14.6, 37% | +15.0, 41% | -4.8, 1% | -4.6, 1% |
| pairs_scrambled | +14.0, 32% | +14.5, 36% | -4.9, 0% | -5.4, 1% |
| pairs_scrambled_s2 | +14.1, 34% | +14.6, 39% | -6.0, 0% | -4.9, 1% |
| pairs_tinystories | -17.6, 0% | -16.8, 0% | -20.9, 0% | -18.9, 0% |
| scrambled | +12.9, 3% | +5.0, 2% | -9.6, 0% | -8.2, 0% |
| tinystories | -23.9, 0% | -23.1, 0% | -26.8, 0% | -25.1, 0% |
| wrong | +14.3, 7% | +6.6, 5% | -8.6, 0% | -7.9, 0% |

## The dose check: the old links adapter at full and half strength, on the 12 Nov sets

Link gain = after a − after control, in b's first 8 tokens and the rest; memorising = b scored alone, arm − base. Nats per verse of b.

| | links_own gain, opening | rest | links_own alone − base | xref_held gain − base | xref_held alone − base |
|---|---|---|---|---|---|
| base | +1.47 | +0.17 | +0.00 | +0.00 | +0.00 |
| links, full | +1.99 | -0.03 | +46.42 | -2.43 | -0.68 |
| links_x0.5 | +1.68 | -0.01 | +46.76 | -2.23 | +13.36 |
