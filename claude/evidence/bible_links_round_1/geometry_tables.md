# Before and after: linked against scrambled verses

## olmo3_7b (layer 24 of 32)

Scores are beyond wording; 0.50 means linked verses are no nearer than scrambled ones. Net subtracts the same arm's unlinked-pair control, so shared drift of trained verses cancels. The interval is on the paired difference and resamples verses only, so it says nothing about run-to-run noise, and this model has one training run per arm. Scramble partners of trained pairs are mostly verses never read in training, so absolute levels mix the relations with having been read; contrasts between arms share their partners. Each arm's all-verse mean vector is subtracted before the cosine. 'Held out' drops 14 of the 146 held-out verses as near-copies of trained text (8-word cover of 0.5 or more).

| Pairs | Base | Links | Scrambled | TinyStories | Links − scrambled | Interval | Net of control | Interval |
|---|---:|---:|---:|---:|---:|---|---:|---|
| Same word, both trained | 0.534 | 0.545 | 0.547 | 0.519 | -0.002 | -0.005 to +0.002 | -0.001 | -0.004 to +0.004 |
| Same word, both trained, never read together in the links arm | 0.535 | 0.545 | 0.547 | 0.519 | -0.002 | -0.006 to +0.001 | -0.001 | -0.006 to +0.003 |
| Same word, both held out | 0.517 | 0.530 | 0.530 | 0.510 | -0.000 | -0.008 to +0.009 | +0.004 | -0.008 to +0.016 |
| רוּחַ alone, both trained | 0.538 | 0.547 | 0.551 | 0.520 | -0.004 | -0.008 to +0.001 | -0.003 | -0.009 to +0.003 |
| רוּחַ alone, both held out | 0.511 | 0.527 | 0.530 | 0.504 | -0.004 | -0.013 to +0.007 | +0.001 | -0.010 to +0.014 |
| The six other words, both trained | 0.533 | 0.554 | 0.548 | 0.525 | +0.006 | +0.000 to +0.012 | +0.007 | +0.001 to +0.014 |
| The six other words, both held out | 0.562 | 0.567 | 0.561 | 0.549 | +0.006 | -0.012 to +0.024 | +0.011 | -0.006 to +0.030 |
| OpenBible to New Testament, seven-word verse trained | 0.722 | 0.749 | 0.743 | 0.697 | +0.006 | -0.003 to +0.016 | +0.007 | -0.003 to +0.017 |
| OpenBible to New Testament, held-out Old Testament verse (the New Testament verse may be trained) | 0.753 | 0.770 | 0.773 | 0.735 | -0.003 | -0.030 to +0.019 | +0.002 | -0.032 to +0.025 |
| Control: both trained, not linked | 0.541 | 0.536 | 0.537 | 0.533 | | | | |
| Control: both held out, not linked | 0.559 | 0.558 | 0.562 | 0.550 | | | | |

Sanity check: LoRA does not touch the word embeddings, so at layer 0 the arms should agree. Largest links − scrambled there: 0.0000.

- links: 336,877 tokens, 16.8 minutes, mean logged loss over the last quarter 0.429, stop note: None
- scrambled: 337,269 tokens, 16.4 minutes, mean logged loss over the last quarter 0.360, stop note: None
- tinystories: 337,529 tokens, 17.0 minutes, mean logged loss over the last quarter 1.414, stop note: None

## ministral3_8b (layer 25 of 34)

Scores are beyond wording; 0.50 means linked verses are no nearer than scrambled ones. Net subtracts the same arm's unlinked-pair control, so shared drift of trained verses cancels. The interval is on the paired difference and resamples verses only, so it says nothing about run-to-run noise; the second training runs below show that noise. Scramble partners of trained pairs are mostly verses never read in training, so absolute levels mix the relations with having been read; contrasts between arms share their partners. Each arm's all-verse mean vector is subtracted before the cosine. 'Held out' drops 14 of the 146 held-out verses as near-copies of trained text (8-word cover of 0.5 or more).

| Pairs | Base | Links | Scrambled | TinyStories | Links − scrambled | Interval | Net of control | Interval |
|---|---:|---:|---:|---:|---:|---|---:|---|
| Same word, both trained | 0.519 | 0.551 | 0.540 | 0.518 | +0.011 | +0.006 to +0.017 | +0.011 | +0.003 to +0.018 |
| Same word, both trained, never read together in the links arm | 0.520 | 0.553 | 0.542 | 0.518 | +0.011 | +0.005 to +0.017 | +0.011 | +0.004 to +0.018 |
| Same word, both held out | 0.512 | 0.519 | 0.504 | 0.504 | +0.016 | +0.003 to +0.026 | +0.012 | -0.003 to +0.026 |
| רוּחַ alone, both trained | 0.520 | 0.556 | 0.548 | 0.520 | +0.009 | +0.003 to +0.016 | +0.009 | +0.001 to +0.017 |
| רוּחַ alone, both held out | 0.513 | 0.528 | 0.516 | 0.498 | +0.013 | -0.002 to +0.028 | +0.009 | -0.010 to +0.028 |
| The six other words, both trained | 0.527 | 0.550 | 0.532 | 0.523 | +0.017 | +0.009 to +0.026 | +0.017 | +0.007 to +0.027 |
| The six other words, both held out | 0.550 | 0.539 | 0.524 | 0.541 | +0.016 | -0.008 to +0.042 | +0.012 | -0.014 to +0.040 |
| OpenBible to New Testament, seven-word verse trained | 0.718 | 0.777 | 0.767 | 0.695 | +0.010 | -0.007 to +0.027 | +0.009 | -0.009 to +0.029 |
| OpenBible to New Testament, held-out Old Testament verse (the New Testament verse may be trained) | 0.752 | 0.770 | 0.776 | 0.719 | -0.005 | -0.039 to +0.024 | -0.009 | -0.041 to +0.021 |
| Control: both trained, not linked | 0.536 | 0.550 | 0.549 | 0.526 | | | | |
| Control: both held out, not linked | 0.547 | 0.558 | 0.555 | 0.539 | | | | |

Sanity check: LoRA does not touch the word embeddings, so at layer 0 the arms should agree. Largest links − scrambled there: 0.0000.

- links: 343,728 tokens, 21.4 minutes, mean logged loss over the last quarter 0.381, stop note: None
- scrambled: 344,229 tokens, 20.8 minutes, mean logged loss over the last quarter 0.352, stop note: None
- tinystories: 342,563 tokens, 21.2 minutes, mean logged loss over the last quarter 1.421, stop note: None

### Second training run

Rule set before seed 2 was trained. On 'Same word, both trained': seed 2's links − scrambled keeps seed 1's sign and reaches at least 0.005. The two same-arm differences (links seed 1 − seed 2, scrambled seed 1 − seed 2) hold only training-run noise: about 0.002 or less means seed 1's gap is several times that noise; 0.005 or more means it is near noise.

| Contrast | Same word, both trained | Same word, both held out | OpenBible to New Testament, seven-word verse trained |
|---|---|---|---|
| Seed 1: links − scrambled | +0.011 (+0.006 to +0.017) | +0.016 (+0.003 to +0.026) | +0.010 (-0.007 to +0.027) |
| Seed 2: links − scrambled | +0.014 (+0.008 to +0.020) | +0.015 (+0.002 to +0.026) | +0.012 (-0.002 to +0.026) |
| Links 1 − scrambled 2 | +0.012 (+0.006 to +0.018) | +0.014 (-0.003 to +0.025) | +0.015 (-0.001 to +0.033) |
| Links 2 − scrambled 1 | +0.014 (+0.007 to +0.019) | +0.017 (+0.005 to +0.028) | +0.007 (-0.009 to +0.024) |
| Links: seed 1 − seed 2 (noise only) | -0.002 (-0.007 to +0.003) | -0.001 (-0.014 to +0.012) | +0.003 (-0.014 to +0.019) |
| Scrambled: seed 1 − seed 2 (noise only) | +0.001 (-0.004 to +0.006) | -0.002 (-0.014 to +0.009) | +0.005 (-0.010 to +0.019) |

Against the rule: seed 2's gap is +0.014 against seed 1's +0.011, so it repeats. The larger same-arm difference is 0.002: about 0.002 or less.

- links, seed 2: 343,728 tokens, 24.7 minutes, mean logged loss over the last quarter 0.376, stop note: None
- scrambled, seed 2: 344,229 tokens, 31.3 minutes, mean logged loss over the last quarter 0.395, stop note: None

### Wrong links

Rule set before the wrong-links arm was trained, and revised before training after an independent review. The wrong-links arm reads the links arm's walks with each trained seven-word verse replaced by another read exactly as often: an order as consistent as the Bible's, whose relations are the Bible's only by chance. 2,253 of its 9,345 steps are still real links: 482 through the 10 verses alone in their visit count, which keep their place (Isaiah 11:2 among them), and 1,771 by chance (31% of trained pairs share a word). Those pairs are left out of A and B, but they pull both toward zero. A = links − wrong links on same-word pairs the wrong-links arm was not given. B = wrong links − links on the wrong-links arm's own pairs that are not real links, minus the same difference on trained pairs linked in neither arm: drift between runs moves those two sets together and does not move the same-word pairs with them, so A is not netted. Both at the primary layer, beyond wording, with links seed 1, which shares the wrong-links run's initialisation and row order; A, B and A − B are read as printed, to three decimals. A ≥ 0.005 and A − B ≥ 0.005: the Bible's links drew their verses together more than an arbitrary consistent order drew its own. A ≥ 0.005 and A − B from −0.004 to +0.004: the two orders are not told apart. B ≥ 0.005 and A − B ≤ −0.005: the model took up the arbitrary order more than the Bible's. Otherwise, no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm. A first or third reading whose A − B interval includes zero is stated as not established beyond verse sampling. The reading holds only if links seed 2 gives the same one; otherwise it is not settled. There is one wrong-links run, so its own run noise is not seen; between the two links runs, A's pairs moved by 0.003. Readings other than the first are negatives: the model remains closer to the pattern of this world, never evidence against Scripture.

| Pairs | base | links | links_s2 | wrong | scrambled | scrambled_s2 | tinystories |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same word, both trained, not a wrong-links pair | 0.517 | 0.546 | 0.549 | 0.550 | 0.536 | 0.535 | 0.515 |
| Wrong-links pair, both trained, not a real link | 0.533 | 0.548 | 0.549 | 0.550 | 0.549 | 0.543 | 0.524 |
| Same word, both trained | 0.519 | 0.551 | 0.554 | 0.554 | 0.540 | 0.539 | 0.518 |
| Same word, both held out | 0.512 | 0.519 | 0.521 | 0.521 | 0.504 | 0.506 | 0.504 |
| Control: both trained, linked in neither arm | 0.534 | 0.548 | 0.549 | 0.549 | 0.548 | 0.541 | 0.524 |

| Contrast | Same word, both trained, not a wrong-links pair | Wrong-links pair, both trained, not a real link | Same word, both trained | Same word, both held out | Control: both trained, linked in neither arm |
|---|---|---|---|---|---|
| Links 1 − wrong links | -0.004 (-0.011 to +0.003) | -0.002 (-0.007 to +0.003) | -0.003 (-0.008 to +0.003) | -0.001 (-0.015 to +0.010) | -0.001 (-0.006 to +0.004) |
| Links 2 − wrong links | -0.001 (-0.008 to +0.005) | -0.001 (-0.005 to +0.004) | -0.001 (-0.007 to +0.005) | -0.000 (-0.013 to +0.012) | -0.001 (-0.006 to +0.005) |
| Wrong links − scrambled 1 | +0.014 (+0.008 to +0.022) | +0.001 (-0.004 to +0.006) | +0.014 (+0.008 to +0.020) | +0.017 (+0.003 to +0.033) | +0.001 (-0.003 to +0.007) |
| Wrong links − scrambled 2 | +0.015 (+0.007 to +0.023) | +0.007 (+0.002 to +0.012) | +0.015 (+0.009 to +0.021) | +0.015 (+0.001 to +0.027) | +0.008 (+0.002 to +0.014) |

- With links seed 1: A -0.004 (-0.011 to +0.003), B +0.001 (-0.006 to +0.009), A − B -0.004 (-0.015 to +0.005, approximate: the sets resample different verses): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm. Shown, not read: B before netting +0.002.
- With links seed 2: A -0.001 (-0.008 to +0.005), B -0.000 (-0.008 to +0.007), A − B -0.000 (-0.010 to +0.009, approximate: the sets resample different verses): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm. Shown, not read: B before netting +0.001.

Run noise alone, two runs of one arm in the two roles: links − links_s2: A -0.003, B +0.001; scrambled − scrambled_s2: A +0.001, B +0.000.

Against the rule: no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm; links seed 2 gives the same reading, so it holds.

- wrong links: 344,076 tokens, 18.6 minutes, mean logged loss over the last quarter 0.444, stop note: None

### The word split

Rule set on 12 Nov 2026, before a second wrong-links run was trained and after the first run showed the split; revised three times the same day, before training, after independent reviews. The first run's readings are shown, not read; its A enters the run-noise test. The second run is the same arm with the same relabelling at seed 2: it shares links seed 2's initialisation and row order. Both wrong-links runs keep the word table on the CPU while training and both links runs kept it on the card (checked on one batch: forward pass bit-identical, gradients within the card's own run-to-run noise); memory settings changed between them too, without changing the arithmetic. It tests whether the split survives a second training run, for this relabelling and these verses, not for other orders or other verses. The wrong-links rule's pairs fall in two groups, each with its own A and B: the six words other than רוּחַ (A on 8,456 pairs sharing wisdom, understanding, counsel, might, knowledge or fear, B on 8,430) and רוּחַ (A on 28,024, B on 28,053); 15 A pairs and 18 B pairs are in both groups. A = links − wrong links on the group's both-trained same-word pairs the wrong-links arm was not given, minus the same difference on trained pairs linked in neither arm (the control). B = wrong links − links on the wrong-links arm's image of all the group's both-trained same-word pairs, real links left out, minus the same difference on the control. Unlike the pooled rule, A is netted too, for both groups alike: between the scrambled arm's two runs the six words' A pairs moved with the control (+0.007 and +0.007), so a drift of a whole run would otherwise decide the reading. Because A and B share the control, a move of the control alone shifts A − B by twice that move. Both at the primary layer, beyond wording, with links seed 2. A and B are rounded to three decimals, A − B is taken from the rounded values, and they are read with the wrong-links rule's four readings and a fifth: A ≤ −0.005 where none of the first three applies, the wrong-links arm, which never read these pairs as neighbouring verses, drew them together more than the links arm (A alone). A first or third reading whose A − B interval includes zero, or a fifth whose A interval does, is stated as not established beyond verse sampling; 'includes zero' means the unrounded 2.5% to 97.5% range contains 0. A group's reading holds only if links seed 1 gives the same one, qualifiers aside; otherwise it is not settled. This compares the same second run with the other links run; it is not a further training run. Run noise is the larger of two changes on the group's A pairs, as printed: the links arm's seed 1 − seed 2, net of the control, and the wrong-links arm's second-run A minus its first-run A, both with links seed 2. A reading is stated as near run noise if that noise is 0.005 or more and more than half the size of the second run's A, unless the first run's A was already 0.005 or more in size and the second run's has the same sign and is no smaller. The six words are the test: their lift is borne out only by a first reading that holds and is not near run noise, stated with whether its A − B interval includes zero; any other outcome means it is not borne out. With the first run's A at +0.012, this comes to: the second run's A at least +0.008, and A − B at least +0.005. רוּחַ is read as well, not as a second test. Shown, not read: the run noise on the image pairs and on the control, the scrambled arm's two runs, the wrong-links rule's pooled pairs with the second run, and the held-out pairs, too few to tell 0 from the lift being tested. Readings other than the first are negatives: the model remains closer to the pattern of this world, never evidence against Scripture.

| Pairs | base | links | links_s2 | wrong | wrong_s2 | scrambled | scrambled_s2 | tinystories |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| The six other words, both trained, not a wrong-links pair | 0.523 | 0.549 | 0.549 | 0.537 | 0.541 | 0.532 | 0.524 | 0.521 |
| Wrong-links image of the six other words, both trained, not a real link | 0.555 | 0.567 | 0.565 | 0.567 | 0.570 | 0.563 | 0.554 | 0.534 |
| רוּחַ alone, both trained, not a wrong-links pair | 0.519 | 0.550 | 0.554 | 0.558 | 0.557 | 0.542 | 0.541 | 0.517 |
| Wrong-links image of רוּחַ, both trained, not a real link | 0.527 | 0.542 | 0.544 | 0.544 | 0.549 | 0.544 | 0.538 | 0.521 |
| Control: both trained, linked in neither arm | 0.534 | 0.548 | 0.549 | 0.549 | 0.554 | 0.548 | 0.541 | 0.524 |
| The six other words, both held out | 0.550 | 0.539 | 0.543 | 0.540 | 0.546 | 0.524 | 0.521 | 0.541 |
| רוּחַ alone, both held out | 0.513 | 0.528 | 0.530 | 0.532 | 0.527 | 0.516 | 0.517 | 0.498 |

Wrong links, seed 1, the run the split was chosen from (readings shown, not read):

- The six other words, with links seed 1: A +0.013 (+0.002 to +0.022), B -0.001 (-0.011 to +0.008), A − B +0.014 (-0.003 to +0.028, approximate): the Bible's links drew their verses together more than an arbitrary consistent order drew its own, not established beyond verse sampling.
- The six other words, with links seed 2: A +0.012 (+0.002 to +0.023), B +0.001 (-0.009 to +0.010), A − B +0.011 (-0.006 to +0.029, approximate): the Bible's links drew their verses together more than an arbitrary consistent order drew its own, not established beyond verse sampling.
- רוּחַ (read as well, not the test), with links seed 1: A -0.007 (-0.015 to +0.002), B +0.001 (-0.007 to +0.009), A − B -0.008 (-0.021 to +0.006, approximate): the wrong-links arm, which never read these pairs as neighbouring verses, drew them together more than the links arm, not established beyond verse sampling.
- רוּחַ (read as well, not the test), with links seed 2: A -0.003 (-0.012 to +0.009), B +0.000 (-0.009 to +0.007), A − B -0.003 (-0.016 to +0.014, approximate): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm.

Wrong links, seed 2, the run this rule reads:

- The six other words, with links seed 2: A +0.014 (+0.002 to +0.025), B +0.000 (-0.010 to +0.010), A − B +0.014 (-0.005 to +0.030, approximate): the Bible's links drew their verses together more than an arbitrary consistent order drew its own, not established beyond verse sampling.
- The six other words, with links seed 1: A +0.014 (+0.004 to +0.025), B -0.002 (-0.012 to +0.006), A − B +0.016 (+0.000 to +0.035, approximate): the Bible's links drew their verses together more than an arbitrary consistent order drew its own.
- רוּחַ (read as well, not the test), with links seed 2: A +0.003 (-0.007 to +0.012), B +0.000 (-0.010 to +0.009), A − B +0.003 (-0.012 to +0.018, approximate): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm.
- רוּחַ (read as well, not the test), with links seed 1: A -0.001 (-0.012 to +0.007), B +0.001 (-0.007 to +0.009), A − B -0.002 (-0.016 to +0.011, approximate): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm.

Run noise on each group's A pairs, as printed: the six other words: links seed 1 − seed 2, net of the control, +0.001; wrong links, the second run's A minus the first's, +0.002; רוּחַ: links seed 1 − seed 2, net of the control, -0.004; wrong links, the second run's A minus the first's, +0.006.

Shown, not read. Run noise on the image pairs (seed 1 − seed 2, net of the control): the six other words: links +0.002, wrong links +0.001; רוּחַ: links -0.001, wrong links +0.000. The wrong-links arm's control, seed 1 − seed 2, not netted: -0.005. The scrambled arm's two runs, not netted, on the A pairs: the six other words +0.007; רוּחַ +0.001; on its control +0.007. The wrong-links rule's pooled pairs with the second run, as that rule takes them: with links seed 2: A -0.001, B +0.000; with links seed 1: A -0.004, B +0.001.

Against the rule, the six other words: the Bible's links drew their verses together more than an arbitrary consistent order drew its own, not established beyond verse sampling; links seed 1 gives the same reading, so this reading holds.
Against the rule, רוּחַ (read as well, not the test): no reading: the links arm did not draw the Bible's pairs together clearly more than the wrong-links arm; links seed 1 gives the same reading, so this reading holds; the run noise is 0.006, so this reading is near run noise.

The test, the six other words: the lift is borne out in the second training run, for this relabelling and these verses, but its A − B interval over resampled verses includes zero.

- wrong links, seed 2: 344,076 tokens, 18.7 minutes, mean logged loss over the last quarter 0.418, stop note: None

## gemma4_e4b (layer 31 of 42)

Scores are beyond wording; 0.50 means linked verses are no nearer than scrambled ones. Net subtracts the same arm's unlinked-pair control, so shared drift of trained verses cancels. The interval is on the paired difference and resamples verses only, so it says nothing about run-to-run noise; the second training runs below show that noise. Scramble partners of trained pairs are mostly verses never read in training, so absolute levels mix the relations with having been read; contrasts between arms share their partners. Each arm's all-verse mean vector is subtracted before the cosine. 'Held out' drops 14 of the 146 held-out verses as near-copies of trained text (8-word cover of 0.5 or more).

| Pairs | Base | Links | Scrambled | TinyStories | Links − scrambled | Interval | Net of control | Interval |
|---|---:|---:|---:|---:|---:|---|---:|---|
| Same word, both trained | 0.516 | 0.586 | 0.574 | 0.515 | +0.012 | +0.006 to +0.017 | +0.010 | +0.002 to +0.018 |
| Same word, both trained, never read together in the links arm | 0.514 | 0.586 | 0.575 | 0.515 | +0.012 | +0.006 to +0.017 | +0.010 | +0.000 to +0.018 |
| Same word, both held out | 0.502 | 0.527 | 0.524 | 0.505 | +0.003 | -0.008 to +0.014 | +0.000 | -0.016 to +0.015 |
| רוּחַ alone, both trained | 0.515 | 0.596 | 0.583 | 0.518 | +0.013 | +0.007 to +0.020 | +0.012 | +0.002 to +0.020 |
| רוּחַ alone, both held out | 0.501 | 0.527 | 0.529 | 0.505 | -0.002 | -0.016 to +0.012 | -0.004 | -0.025 to +0.014 |
| The six other words, both trained | 0.526 | 0.560 | 0.556 | 0.515 | +0.004 | -0.005 to +0.015 | +0.002 | -0.008 to +0.015 |
| The six other words, both held out | 0.529 | 0.550 | 0.536 | 0.525 | +0.013 | -0.010 to +0.036 | +0.010 | -0.012 to +0.032 |
| OpenBible to New Testament, seven-word verse trained | 0.678 | 0.776 | 0.766 | 0.663 | +0.010 | -0.004 to +0.025 | +0.008 | -0.006 to +0.024 |
| OpenBible to New Testament, held-out Old Testament verse (the New Testament verse may be trained) | 0.657 | 0.771 | 0.765 | 0.683 | +0.006 | -0.023 to +0.039 | +0.004 | -0.029 to +0.038 |
| Control: both trained, not linked | 0.524 | 0.577 | 0.575 | 0.529 | | | | |
| Control: both held out, not linked | 0.542 | 0.568 | 0.565 | 0.549 | | | | |

Sanity check: LoRA does not touch the word embeddings, so at layer 0 the arms should agree. Largest links − scrambled there: 0.0000.

- links: 341,787 tokens, 44.3 minutes, mean logged loss over the last quarter 0.541, stop note: None
- scrambled: 342,198 tokens, 18.3 minutes, mean logged loss over the last quarter 0.399, stop note: None
- tinystories: 340,031 tokens, 31.2 minutes, mean logged loss over the last quarter 1.446, stop note: None

### Second training run

Rule set before seed 2 was trained. On 'Same word, both trained': seed 2's links − scrambled keeps seed 1's sign and reaches at least 0.005. The two same-arm differences (links seed 1 − seed 2, scrambled seed 1 − seed 2) hold only training-run noise: about 0.002 or less means seed 1's gap is several times that noise; 0.005 or more means it is near noise.

| Contrast | Same word, both trained | Same word, both held out | OpenBible to New Testament, seven-word verse trained |
|---|---|---|---|
| Seed 1: links − scrambled | +0.012 (+0.006 to +0.017) | +0.003 (-0.008 to +0.014) | +0.010 (-0.004 to +0.025) |
| Seed 2: links − scrambled | +0.002 (-0.004 to +0.008) | +0.001 (-0.014 to +0.012) | +0.015 (+0.003 to +0.029) |
| Links 1 − scrambled 2 | +0.011 (+0.005 to +0.017) | +0.004 (-0.008 to +0.017) | +0.008 (-0.007 to +0.022) |
| Links 2 − scrambled 1 | +0.002 (-0.004 to +0.009) | -0.001 (-0.014 to +0.012) | +0.017 (+0.004 to +0.030) |
| Links: seed 1 − seed 2 (noise only) | +0.009 (+0.002 to +0.015) | +0.004 (-0.009 to +0.017) | -0.007 (-0.021 to +0.004) |
| Scrambled: seed 1 − seed 2 (noise only) | -0.001 (-0.006 to +0.005) | +0.001 (-0.010 to +0.011) | -0.001 (-0.015 to +0.013) |

Against the rule: seed 2's gap is +0.002 against seed 1's +0.012, so it does not repeat. The larger same-arm difference is 0.009: 0.005 or more, so seed 1's gap is near noise.

- links, seed 2: 341,787 tokens, 26.8 minutes, mean logged loss over the last quarter 0.448, stop note: None
- scrambled, seed 2: 342,198 tokens, 22.7 minutes, mean logged loss over the last quarter 0.376, stop note: None

