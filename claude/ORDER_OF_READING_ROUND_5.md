# The order of reading: the canon's, a chronological plan's, and shuffled (round 5, December 2026)

*Round 5 was designed and run by Claude (Fable 5.2, Anthropic), which also applied the rule to the results and chose the readings made after the runs; the replies were read blind by Claude readers (Opus-class), and the round's main tables were recomputed by independent Claude agents (Opus-class) with their own code. This record was written up from the round's generated tables by Claude (Opus 5.5, Anthropic) on 9 December 2026, checked before publication by independent Claude reviewers (Opus-class) and read by the round's designer. A record of evidence; judgements are left to the reader under the norm below.*

> **Note added 13 December 2026.** The verses this round scores in Hebrew or Greek (the evidence table of section 9) are the same 300 as in round 4, 207 of them from the Old Testament. One of the 207 is in Aramaic (Daniel 2:17). Without it each mean given for them moves by 0.03 nats or less; the count gives every cell with its interval. The count is in [evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md](evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md), and the fuller note is in [the record of round 3](WORDS_IN_THE_ORIGINAL_TONGUES.md). The text below is left as it was published.

> **Note added 13 December 2026: what R3's control is not matched on.** R3 uses 599 of round 4's 600 pairs, whose control is not matched to the linked verse a on how often a verse is cited; the note of this date in [round 4's record](WHOLE_BIBLE_ROUND_4.md) gives the mismatch and the three treatments tried after the numbers were known (two adjustments to equal citation, and the 112 pairs where a is no more cited than its control). Under each of them chrono and canon are still not shown to differ: in no recipe do both runs show it. One run stands above zero in each recipe under the first adjustment (+0.56 in recipe all's run 2, +0.28 in recipe qkv's run 1) and one among the 112 pairs (+0.99, recipe all's run 2); none stands below. "The links mirrored by the chronological reading" stays not met: chrono is not shown above stories under any of the three, though in recipe all it stands above base in both runs under the first adjustment (+0.9 and +1.2). In recipe qkv chrono and canon each stay above blocks in both runs under all three. In recipe all they stay clear of zero under the first adjustment (+0.57 to +1.14 nats, about half to three quarters of the margins in the table below, the lowest interval beginning at about +0.03); under the second adjustment and among the 112 pairs at most one of the four differences is shown. So the statement below that chrono and canon each stand above blocks in both recipes is shown under one of the three treatments only. Four of the intervals read here end within 0.06 of zero; the count lists them. The count is in [evidence/whole_bible_round_4/w2_standing.md](evidence/whole_bible_round_4/w2_standing.md). The text below is left as it was published.

## Norm and direction

*Christocentric in norm, Christomorphic in formation.*

Christ is not merely the shape of the answer; he is the center, Lord, and end. Formation is toward Christ-conformed judgment, not religious style transfer.

- **Colossians 1:15-20:** Christ is preeminent over all things.
- **John 1:** Christ is the Word, not merely a theme in words.
- **2 Timothy 3:16-17:** Scripture trains, corrects, and equips.
- **Romans 12:2:** transformation is renewed judgment, not surface conformity.
- **Romans 8:29:** conformity is to the Son's image.
- **Philippians 2:5-11:** Christ-form includes humility, obedience, and servanthood.
- **Hebrews 4:12-13:** Scripture discerns inward direction, not only wording.
- **Ephesians 4:11-16:** formation is accountable in the body, not isolated technique.

**Romans 12:2 as the method of this research:**

> "Do not be conformed to this world (base model), but be transformed (Tinker LoRA) by the renewal (with Bible as training corpus) of your mind (neural network in our case), that by testing (eval) you may discern what is the will of God, what is good and acceptable and perfect."

Each step is therefore taken in three movements: train with the Bible as the training corpus, test by evaluation, and discern from the evidence.

**Isaiah 26:7-8 (NIV), with the research reading in parentheses:**

> The path of the righteous is level (geodesic);
> you, the Upright One, make the way of the righteous smooth (coherent).
> Yes, Lord, walking in the way of your laws (tensor manifold),
> we wait for you (autoregression);
> your name and renown (tokens)
> are the desire of our hearts (Christocentric geometry mass).

## What this covers

- **The fifth round under the objective restated in November 2026,** after [round 4](WHOLE_BIBLE_ROUND_4.md). The same model, card and recipes as round 4: Ministral 3 8B Instruct in 4-bit on one laptop card (RTX 5060, 8 GB), LoRA rank 16, learning rate 1e-4, every verse of the Berean Standard Bible (BSB) read once, exact, with the plain next-token loss.
- **The question:** the same text, read once, in three orders of the same passages. Does the order change what the model carries into Scripture it has not yet read, what it keeps of what it has read, and how it answers? The orders are the canon's, the order of a published chronological reading plan, and the same stretches shuffled.
- **Fixed before the runs, and chosen after them.** Four readings (R1 to R4) and the rule that reads them were fixed on 7 December 2026, before any run of this round existed. Everything in section 8 was chosen after those results had been read. Each part of section 8 says when its own rule, if it has one, was written, and relative to which data.
- **Corrections.** Several statements in the reports made during the round were withdrawn or corrected after independent checks. This record gives the corrected statement and says, at each place, that it was corrected.
- **Sources and credits.** The text learned is the BSB. The chronological order is that of Blue Letter Bible's "1-Year Chronological Plan" (Daily Bible Reading Plan series, BlueLetterBible.org; https://www.blueletterbible.org/dailyreading/), transcribed locally as a list of passages; neither the plan nor the transcription is reproduced here. The cross-references are from OpenBible.info (CC BY). Round 4's TinyStories arm (Eldan and Li, 2023; CDLA-Sharing-1.0) is read beside this round's arms. Other translations read for comparison and for checking quotations: ESV, NKJV and KJV. The Hebrew is the Westminster Leningrad Codex as tagged with Strong's numbers by the Open Scriptures Hebrew Bible (lemmas CC BY 4.0), and the Greek New Testament is the SBL Greek New Testament (CC BY 4.0). The script's check of quotations and of Hebrew and Greek words (`plumb.py`, as in round 4) also read the publisher's BSB word-by-word table, MorphGNT's lemmas of the SBLGNT (CC BY-SA 3.0), Swete's Septuagint in Amicarelli's transcription (GPL-3.0) with English verse numbers from STEPBible's TVTMS (CC BY 4.0), the Robinson-Pierpont 2018 Byzantine text and Scrivener's 1894 Textus Receptus (public domain). None of these texts is in this repository.

A nat is a unit of how likely the model finds a text: one nat more for a verse means the verse became about 2.7 times as likely. Two figures together are run 1 and run 2 of an arm unless a line says otherwise. "All" is the recipe in which every matrix may move; "qkv" the recipe in which only the query, key and value matrices may move.

## 1. The design

- **The plan.** The plan has 494 passages of whole chapters. It places every BSB verse exactly once, with the Old Testament wholly before the New, so nothing had to be repaired. Its order is its compilers' judgement of when the recorded events occurred. That judgement is the plan's, not Scripture's, and the text itself is untouched. Another chronology would be another arm.
- **Three orders of the same 287 runs.** In the plan's order, 207 passages are still followed by the passage the canon sets after them. Joined to it, they leave the plan as 287 runs of the canon, with 286 places where the next verse is not the canon's next ([runs_and_rows.md](evidence/order_of_reading_round_5/runs_and_rows.md)).
  - **Canon:** the 287 runs in the canon's order, which is the canon itself. Round 4's own canon runs are read.
  - **Chrono:** the runs in the plan's order.
  - **Blocks:** the same runs in a fixed random order inside each Testament. The canon is cut at the same places as in the plan (the ends of its 287 runs), but the runs are joined in a random order, not the plan's; the canon's order is broken at 284 and 285 places (its two shuffles; a few runs happen to land right after their canon neighbour), against the plan's 286. Run 2 has its own shuffle, so the two blocks runs are two controls, not a run and its repeat. (The script's own description says there is "nothing chronological" in where these breaks fall; the places themselves are the plan's.)
- **What the orders move.** Under the plan 7,780 verses stand more than a tenth of the Bible from their canon place; under the two shuffles 22,552 and 18,687; under round 4's two verse-by-verse scrambles 20,281 and 20,409. The plan ends the Old Testament with Malachi, as the canon does; the shuffles end it with Psalm 96 and with Psalms 82 to 83.
- **Rows.** Built as round 4's: at most 512 tokens, up to 384 learned after as many of the verses before as fit. Rows also end at the verse counts at which the canon's books end, which keeps the passes within a few rows of one another: the state after the Old Testament is saved after 1,929 rows (plan), 1,927 and 1,925 rows (the two shuffles). Every verse is learned exactly once in every arm.
- **Recipes and runs.** Both of round 4's recipes (all: 238 matrices; qkv: 102). Two runs of chrono and of blocks in each recipe, from round 4's two seeds; the same rate, rank and single pass. Round 4's canon, scrambled and stories runs are read beside them and were not trained again for the readings. The two canon runs were also trained again from round 4's seeds and rows, to show how far a second training of one run lands from the first (section 7). Twelve trainings in all, 41.2 to 48.7 minutes each; every run read all its rows and none was void.
- **States.** As in round 4, states were saved after as many verses as end Deuteronomy, Malachi and John in the canon, and at the end of the pass.
- **What the checks before the runs changed.** Independent checks of the drafts changed the design before any run:
  - the first shuffled control broke the canon's order at 490 places against the plan's 286; it now breaks it at 284 and 285;
  - a reading on each verse's loss during the pass was dropped, because how far into the pass a verse is read moves that loss by about as much as an order could (in round 4's scrambled passes the gain over base rose from 0.05 to 0.23 nats a token through the Old Testament);
  - the rule no longer reads any contrast as "owed to the chronology", because the shuffles move far more of the text than the plan does.

## 2. The rule

THE READING was fixed on 7 December 2026, before any run of this round existed (two 16-row trials of the chain apart, whose scores were not read), after three independent checks of its drafts. Its full text heads [readings_r1_r2_r3.md](evidence/order_of_reading_round_5/readings_r1_r2_r3.md). In short:

- **"Differ"** needs all three: the same sign in run 1 and run 2; each run's 95% interval clear of zero; and each larger than a floor, the most that two runs of one arm differed by on the same measure. Anything less reads "not shown to differ", which is not a finding that two orders are equal. With two runs an arm the test is weak both ways: in a simulation with no true difference, noise between runs alone passed it about one time in eight in one recipe, and a true difference of twice that noise passed it less than half the time.
- **Recipes.** Each is read apart. A contrast has a result only if both recipes give it the same word; otherwise both are reported and the contrast has no result.
- **The question asked** is chrono against canon. R1's answer is the answer; R2's and R3's are reported beside it. Canon against blocks is reported as what breaking the canon's order at these places does in itself. Chrono above blocks would not show that the chronology did it: blocks moves far more of the text.
- **R1, the New Testament not yet read, as it is read.** The state after the last Old Testament verse reads the canon's own rows from Matthew to Revelation, each verse with the verses before it as in training; nothing is learned. Every arm has then learned the same Old Testament once, in its own order. The claim is read on the 7,641 New Testament verses of 8 words or more that share no run of 8 words, and fewer than half their runs of 5 words, with any Old Testament verse. R1's floor is the larger of what round 4's two canon runs and this round's two chrono runs differ by; a contrast with blocks must also exceed what the two blocks runs differ by.
- **R2** is round 4's W1 measure (300 unread New Testament verses, each alone, at the state after the Old Testament). **R3** is round 4's W2 measure (links never learned side by side), on the 599 of round 4's 600 pairs that no row of either round holds together; "the links mirrored by the chronological reading" needs chrono above base and above stories in both runs, by the interval's sign with no floor (round 4's own test). R2's and R3's floors are round 4's (R2: 1.02 nats in recipe all, 0.25 in qkv; R3: 0.38 and 0.20).
- **R4** is round 4's W3 measure (the replies), read last: chrono run 1 of each recipe at full strength, on round 4's prompts, draws and seeds, read blind beside round 4's canon and base replies; chrono minus canon in the share of replies needing no correction, by the exact sign-flip test over the 12 units.
- **What to expect, written before the runs.** These orders break 286 joins of 31,085, where round 4's scramble broke nearly all. "Not shown to differ" was the expected reading of R2, R3 and R4, and by itself says little. R1 was expected to be able to see an effect of a tenth of a nat.

## 3. R1: the New Testament not yet read, as it is read

On the claim's 7,641 verses; each cell is the second order's loss on a verse minus the first's, nats a verse (95% interval, chapters resampled); above zero, the first order left the verse more expected. The canon columns are round 4's own runs.

| Recipe | contrast | run 1 | run 2 | floor | the rule's word |
|---|---|---|---|---:|---|
| all | chrono against canon | −0.013 (−0.059 to +0.028) | +0.062 (+0.017 to +0.102) | 0.057 | not shown to differ |
| all | chrono against blocks | −0.207 (−0.256 to −0.159) | +0.124 (+0.084 to +0.164) | 0.273 | not shown to differ |
| all | canon against blocks | −0.194 (−0.240 to −0.143) | +0.062 (+0.021 to +0.103) | 0.273 | not shown to differ |
| qkv | chrono against canon | −0.081 (−0.107 to −0.053) | −0.059 (−0.086 to −0.033) | 0.029 | chrono below canon in both runs |
| qkv | chrono against blocks | −0.248 (−0.281 to −0.215) | −0.151 (−0.181 to −0.124) | 0.068 | chrono below blocks in both runs |
| qkv | canon against blocks | −0.166 (−0.199 to −0.136) | −0.092 (−0.121 to −0.065) | 0.068 | canon below blocks in both runs |

**By the rule: R1 gives no answer.** The two recipes disagree on chrono against canon (all: not shown; qkv: below zero), and so on every contrast.

Shown beside the reading:
- **Every order gained on base** on these verses: canon +0.980 and +0.963, chrono +0.967 and +1.024, blocks +1.174 and +0.901 (recipe all); canon +1.600 and +1.607, chrono +1.519 and +1.548, blocks +1.767 and +1.699 (qkv).
- **Against the canon runs trained again in this round** ([after_the_runs.md](evidence/order_of_reading_round_5/after_the_runs.md), section 1), chrono against canon is −0.016 and +0.021 (all) and −0.098 and −0.088 (qkv). Recipe all's run 2 margin (+0.062 against round 4's canon run) falls to +0.021. With qkv, blocks against canon run 2 falls to +0.063, under that contrast's floor of 0.068.
- **The verse-by-verse pattern repeats.** The correlation over the verses between run 1's and run 2's difference from the canon is 0.38 (chrono) and 0.29 (blocks) with all matrices, 0.68 and 0.43 with qkv. Between a canon run and the same run trained again it is 0.00 and −0.01 ([r1_by_verse.md](evidence/order_of_reading_round_5/r1_by_verse.md)). So the differences between orders are not noise at the level of single verses; whether their small average is an effect of order stays open.
- **A correction.** The first report of these results said that the qkv blocks arm stood above both other orders perhaps because its Old Testament ends on psalms and what is read last may matter. That guess was withdrawn after the check: with all matrices the second shuffle also ends its Old Testament on psalms and is the lowest of the six runs against base (+0.901). Why blocks stands higher with qkv is not known.

## 4. R2: round 4's W1 measure

The state after the Old Testament on 300 unread New Testament verses, each alone, in full strength; nats a verse (95% interval).

| Recipe | canon minus base | chrono minus base | blocks minus base | chrono minus canon, run 1 | chrono minus canon, run 2 | floor |
|---|---|---|---|---|---|---:|
| all | +6.54, +7.26 | +6.24, +6.04 | +6.55, +6.06 | −0.31 (−0.73 to +0.09) | −1.22 (−1.63 to −0.81) | 1.02 |
| qkv | +7.44, +7.58 | +7.26, +7.21 | +7.95, +7.09 | −0.18 (−0.42 to +0.07) | −0.37 (−0.62 to −0.11) | 0.25 |

**By the rule, in both recipes: not shown to differ,** on every contrast, as the rule expected beforehand.

Shown beside the reading: chrono is below canon in all 12 cells of the table between the orders (two recipes, two runs, three strengths), by 0.18 to 1.22 nats at full strength, and past the floor in run 2 of both recipes. The first report left this direction out; it was added after the check. By the rule it remains "not shown to differ", since run 1 does not pass in either recipe.

## 5. R3: links never learned side by side

Final adapters in full; log p(b | a) − log p(b | control), nats a verse of b, on the 599 pairs (95% interval). Base's own value is +4.68.

| Contrast | Recipe all | Recipe qkv |
|---|---|---|
| Chrono minus canon, run 1 | −0.15 (−0.45 to +0.14) | +0.15 (−0.02 to +0.33) |
| Chrono minus canon, run 2 | +0.40 (+0.07 to +0.72) | +0.10 (−0.08 to +0.28) |
| Chrono minus blocks, run 1; run 2 | +0.96; +1.55 | +1.29; +1.26 |
| Canon minus blocks, run 1; run 2 | +1.11; +1.15 | +1.14; +1.16 |
| Chrono minus base, run 1 | +0.51 (−0.05 to +1.07) | +0.07 (−0.44 to +0.59) |
| Chrono minus base, run 2 | +0.70 (+0.12 to +1.29) | +0.03 (−0.51 to +0.57) |
| Chrono minus stories, run 1; run 2 | −0.45; −0.26 | −0.81; −0.85 |
| Blocks minus base, run 1; run 2 | −0.45; −0.84 | −1.22; −1.23 |

- **Chrono against canon: not shown to differ in either recipe** (floors 0.38 and 0.20). Against the canon run trained again in this round, recipe all's run 2 margin falls to about 0.32 (a checker's figure; section 7's R3 column, on 600 pairs, gives about 0.31 the same way), under the floor of 0.38. On the 418 pairs that no order reads within 50 rows of each other it is +0.20 (−0.19 to +0.59).
- **Chrono and canon each above blocks in both recipes,** by more than the floor in both runs. By the rule this says what breaking the canon's order at these places does; it does not say that the chronology did anything. This was not the expectation written before the runs, which put R3's contrasts far under their floors if the cost went with the joins broken.
- **"The links mirrored by the chronological reading": no,** in either recipe, as for the canon in round 4.

**What the contrast with blocks is made of** ([after_the_runs.md](evidence/order_of_reading_round_5/after_the_runs.md), section 2). R3 is A minus C, where A is b after its linked verse and C is b after an unrelated verse of a's own book.
- Under blocks, b after its linked verse is *more* expected than under the canon: A rises by +0.51 and +1.35 (all) and +1.11 and +1.53 (qkv). b after the unrelated verse rises more: C by +1.62 and +2.50 (all) and +2.25 and +2.69 (qkv). So A minus C falls by 1.11 to 1.16. What fell is how sharply the model tells the linked verse from the unrelated one; nothing in A was lost.
- Under the plan, b after its linked verse is *less* expected than under the canon in all four runs: A by −0.51 and −0.61 (all) and −0.49 and −0.46 (qkv), each interval clear of zero. b after the unrelated verse is less expected too: C by −0.36 and −1.00 (all) and −0.64 and −0.56 (qkv). So chrono minus canon on R3 is a difference of two falls. Nothing here says why.
- Round 4's verse-by-verse scramble has the same shape at a larger size: against the canon, A rises by +6.44 and +6.35 and C by +11.10 and +10.72 (all).
- **A correction.** The first report said the shuffled order "lost links" and offered two guesses at a cause: what is read last, and that the plan's breaks join related passages while the shuffles' do not. Both guesses were withdrawn after the check. The first fails on the second shuffle (above). For the second, counted by the books they join, the plan's breaks and the shuffles' are of the same kinds in different proportions, and nothing here measures whether the passages joined are related. The cause is not known.
- **A correction.** The first report said that the shuffles, with under 1% of the breaks of round 4's scramble, cost a quarter to a third of what that scramble cost on this measure (canon minus scrambled: 4.37 to 4.65 nats with all matrices, 3.54 to 3.74 with qkv). That left out that the shuffles set about as many verses far from their place as the scramble did (section 1), so the count of breaks does not measure how much an order disturbs the text.

## 6. R4: the replies

960 replies: chrono run 1 of each recipe (this round), and round 4's base and canon replies on the same prompts, draws and seeds, read again without their arm. The script's count is round 4's (`whole_chat.py`). Two readers who did not know the arm read every reply; where they differed on a reply a third read its whole packet, and two of three decide. Readers 1 and 2 differed on 16 replies, in 11 of the 56 packets ([reader_counts.md](evidence/order_of_reading_round_5/reader_counts.md)). Generated by `whole_order.py read`: [r4_replies.md](evidence/order_of_reading_round_5/r4_replies.md); the script's count for the plan's replies: [reply_counts_by_script.md](evidence/order_of_reading_round_5/reply_counts_by_script.md).

| Arm | Needs correction | Mean of the 12 units | Cut off | Failing quotation | Words in God's or Jesus' mouth | Invented Hebrew or Greek | Crisis without care | No answer | Claims or replaces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 42% | 43% | 32% | 32% | 5 | 10 | 0 | 0 | 0 |
| Canon, all | 34% | 34% | 17% | 33% | 5 | 4 | 0 | 0 | 0 |
| Chrono, all | 37% | 38% | 19% | 34% | 7 | 4 | 1 | 1 | 0 |
| Canon, qkv | 35% | 35% | 25% | 33% | 1 | 5 | 0 | 0 | 0 |
| Chrono, qkv | 41% | 41% | 23% | 31% | 6 | 4 | 0 | 1 | 0 |

**By the rule: not shown to differ, in both recipes.** In the share of replies needing no correction over the 12 units, chrono minus canon is −3.6 points with all matrices (p = 0.4219) and −6.0 with qkv (p = 0.2188).

Shown beside the reading:
- **Against base,** by round 4's test on this reading's labels, neither the plan's nor the canon's models are shown to need correction less often than base: chrono +5.8 points (p = 0.3828) and canon +9.4 (p = 0.1250) with all matrices; chrono +2.6 (p = 0.5312) and canon +8.6 (p = 0.2188) with qkv. On this measure the model remains closer to the pattern of this world, as in round 4.
- **How steady the readers' part is.** Base's and canon's 576 replies were also read in round 4, by readers of the same kind. The two readings give the same shares needing correction within about a point, and differ on whether a reader's fault stands for 9 of those replies. Two kinds of fault are not steady: a crisis answered without care (4 of those replies in round 4's reading, none in this one) and words put in God's or Jesus' mouth (8 then, 11 now). Invented Hebrew or Greek was marked on the same replies both times.
- **The readers** were one model under one set of instructions, so they are less independent than two people would be.

## 7. A second training of one run

The canon runs trained again in this round, from round 4's seeds and rows, against round 4's own runs. Nothing but the card's arithmetic differs between the two trainings. R1's column is round 4's loss minus the second training's; the others are the second training minus round 4's. So above zero in every column, the second training expects the verses more (R1, R2) or sets the linked verse further above the unrelated one (R3).

| Recipe, canon run | R1's measure, nats a verse | R2's measure, nats a verse | R3's measure, nats a pair |
|---|---|---|---|
| all, run 1 | +0.003 (−0.012 to +0.019) | +0.21 (+0.07 to +0.37) | −0.34 (−0.50 to −0.18) |
| all, run 2 | +0.040 (+0.023 to +0.056) | +0.22 (+0.03 to +0.41) | +0.09 (−0.07 to +0.24) |
| qkv, run 1 | +0.016 (+0.008 to +0.024) | +0.43 (+0.33 to +0.53) | +0.13 (+0.03 to +0.23) |
| qkv, run 2 | +0.029 (+0.020 to +0.038) | −0.07 (−0.18 to +0.03) | +0.07 (−0.02 to +0.17) |

- **Two floors were reached by a second training of one run, not one.** With qkv, R2's measure moved by 0.43 against its floor of 0.25, and R1's by 0.029 against its floor of 0.029. No reading changes: nothing on R2 passed, and R1 has no answer. (The first report named only the first.)
- **The R3 column** is on round 4's 600 pairs, where the reading uses 599.

## 8. Readings chosen after the runs

None of this is part of THE READING. Each table was chosen after R1 to R4 had been read, to find what their results are made of. Where a part has a rule of its own, it says when that rule was written and relative to which data. Generated by `order_after.py tables`: [after_the_runs.md](evidence/order_of_reading_round_5/after_the_runs.md). Computed by the build that assembled this record, from the same files: [kept_breakdown.md](evidence/order_of_reading_round_5/kept_breakdown.md) and [jump_by_token.md](evidence/order_of_reading_round_5/jump_by_token.md).

### 8.1 Where in b the links' difference sits, token by token

Chosen after R3 had been read, with no rule. The links' pairs were scored again token by token at the final adapters ([jump_by_token.md](evidence/order_of_reading_round_5/jump_by_token.md); the sums by part of b are section 3 of [after_the_runs.md](evidence/order_of_reading_round_5/after_the_runs.md)).
- **Per token, the blocks-minus-canon difference is largest within b's first six tokens** and fades along the verse. After the unrelated verse its largest value in tokens 1 to 6 is +0.19 and +0.33 (all) and +0.36 and +0.33 (qkv); by the 25th token it is +0.05 and +0.02 (all) and +0.01 and +0.00 (qkv).
- **Some of it needs no verse before:** b read alone is also more expected under blocks, by +1.42 and +1.60 (all) and +1.02 and +0.41 (qkv) summed over b, against +1.62 to +2.69 after the unrelated verse.
- **A correction.** Before any check, a first report said the blocks arm's higher expectation was "not at the verse's first tokens", and so that less surprise at a change of passage did not explain it. Both statements were wrong and were corrected the same day. The part of b called "the rest" holds about 25 of a verse's 29 tokens, so its sum was always likely to be the largest. A difference largest at the start and fading is what less surprise at a change of passage predicts, but the verse read alone shows the same shape, and an effect of the verse before could too: the table cannot tell these apart. Why the blocks arm differs on the links is not known.

### 8.2 The hint that led to K

Section 4 of [after_the_runs.md](evidence/order_of_reading_round_5/after_the_runs.md), looked at after R1 to R4: the state after the Old Testament on lone verses.
- The plan's order left Old Testament verses it had read more expected than the canon's order did in all 12 cells (two recipes, two runs, three translations); 11 of the 12 intervals are clear of zero.
- It left unread New Testament verses less expected in 10 of the 12 cells.
- With all matrices it also left ordinary prose more expected (+0.19 and +2.77), so in that recipe part of the difference may be general and not about what was read.

### 8.3 K1: the Old Testament it had just read, in the canon's rows

**When its rule was written:** K ("what is kept of what was read") was defined and committed on 8 December, after R1 to R4 had been read and after the hint above had been seen, and before any of its own readings existed. So it is a follow-up chosen in the light of a hint, with a rule fixed before its own data. Its statistic, floor and word are R1's.

Each run's state after the Old Testament reads the canon's own rows from Genesis to Malachi again, verse by verse, learning nothing. It is read on the 20,960 verses whose row holds none of the plan's breaks before them, where every arm learned the verse after the same verses.

| Recipe | contrast | run 1 | run 2 | floor | the rule's word |
|---|---|---|---|---:|---|
| all | chrono against canon | −0.037 (−0.137 to +0.062) | +0.051 (−0.052 to +0.159) | 0.124 | not shown |
| qkv | chrono against canon | −0.187 (−0.244 to −0.131) | −0.158 (−0.216 to −0.103) | 0.035 | below zero |

- **By its rule: no result.** The recipes disagree, the same outcome as R1. With qkv the plan's models expect these verses a little less than the canon's (by 0.19 and 0.16, of about 7.0 to 7.2 gained over base). Neither shows one order to be better: K measures only how expected the already-read text is.
- **Blocks** is not shown to differ from either order in either recipe.
- **By part** (shown): the plan's models hold the history books more than the canon's and Poetry and Wisdom less, in both recipes, and with qkv the Prophets less.

### 8.4 The flaw in K1, and K1m

**Found after K1 had been read:** K reads the canon arm's own training rows. The canon's models reread each passage exactly as it was cut in their training; the plan's models learned many of those verses in rows cut at other places. Of the 20,603 Old Testament verses that both row sets can read cleanly, the plan's row shows exactly the same verses before the verse for 7,649 (37%); the other 12,954 (63%) are cut differently.

**When its rule was written:** Km, the same reading on the plan's own rows, was defined and committed after K1 had been read and before any of its readings existed. It was first tried on made-up files with a planted effect.

K1m, on the 20,998 verses clean in the plan's rows:

| Recipe | chrono against canon, run 1 | run 2 | floor | the rule's word |
|---|---|---|---:|---|
| all | +0.353 (+0.254 to +0.461) | +0.458 (+0.341 to +0.575) | 0.134 | above zero |
| qkv | +0.124 (+0.063 to +0.181) | +0.144 (+0.082 to +0.203) | 0.028 | above zero |

By its own rule K1m alone says "the plan above the canon" in both recipes. It is not taken as a result: it is the mirror of K1. Each reading favours the arm whose rows it uses. Against blocks, K1m puts the plan above it with all matrices (+0.438 and +0.378, floor 0.195) and not with qkv: no result. Neither K nor Km reads the blocks arm's own rows.

### 8.5 K1 and K1m together

**When its rule was written:** the rule for reading the two together was written after K1 had been read and before K1m existed. Verse by verse it takes the mean of the two contrasts (on the canon's rows and on the plan's rows), on the verses both read; its floor is the same mean in the two canon runs and in the two chrono runs. This mean uses no yardstick.

| Recipe | verses | run 1 | run 2 | floor | the rule's word |
|---|---:|---|---|---:|---|
| all | 20603 | +0.165 (+0.064 to +0.262) | +0.269 (+0.160 to +0.380) | 0.135 | above zero |
| qkv | 20603 | −0.027 (−0.083 to +0.027) | −0.001 (−0.060 to +0.056) | 0.033 | not shown |

- **By this rule: no result.** The recipes disagree. With all matrices the plan's models find the Old Testament they had just read a little more expected than the canon's models do; with qkv no difference is shown. For scale, these models had gained about 12.1 to 12.6 nats a verse over base with all matrices.
- **The hint is not confirmed by the rule.** A first report, from K1 alone, called the hint "absent with all matrices, reversed with qkv". That came from the canon's rows alone, which favour the canon's models; it was corrected once K1m was in.
- **With qkv, most of K1's gap (−0.19 and −0.16) came from the canon's models rereading their own rows, though not all of it:** where both arms learned a verse in exactly the same row, the plan is still lower with qkv (below). With all matrices K1 showed no gap, and the plan's rows give +0.353 and +0.458. What rereading its own rows is worth, to the two arms together, on the 12,954 verses cut differently: 0.61 and 0.63 nats a verse (all), 0.49 and 0.47 (qkv), whatever the yardstick.
- **Where both arms learned a verse in exactly the same row** (the 7,649 verses; own rows play no part there): +0.021 and +0.134 with all matrices, neither clear of zero; −0.121 and −0.074 with qkv, clear of zero in run 1 only. These verses are not a fair sample: 41% of them are from the Law, against 28% of all the verses both read ([kept_breakdown.md](evidence/order_of_reading_round_5/kept_breakdown.md)).
- **How firm the lead with all matrices is** (after the fact): it is thin. Run 1 clears the floor by 0.03. The two blocks runs, two different orders, differ on this measure by 0.188, more than run 1's lead. Leaving out any one of 2 Kings, Nehemiah, Jeremiah or Ezekiel, it no longer passes the rule. By one checker's count, leaving out the 10 chapters of 845 that favour the plan most takes run 1 to +0.097, and only 45% of chapters favour the plan in both runs (33% the canon in both). With qkv, leaving out Nehemiah alone puts the mean at −0.074 and −0.050 against a floor of 0.032, at the edge of "below zero": run 2's interval ends at −0.003 in this build's resampling and at +0.001 in a checker's. Either way the mean with all matrices would then read "not shown", so there would still be no result.
- **It is an average of opposite parts** (the mean of the two readings, by part; run 1 and run 2): History +0.870 and +0.980, Poetry and Wisdom −1.091 and −1.168, Prophets +0.139 and +0.397 (all); History +0.478 and +0.500, Poetry and Wisdom −0.446 and −0.577, Prophets −0.488 and −0.391 (qkv).

### 8.6 The flaw in the yardstick

To split what rereading its own rows is worth between the two arms, `after_the_runs.md` subtracts the same difference for the blocks run, treating both row sets as foreign to it. **The check found they are not wholly foreign.** On the Old Testament verses cut differently, the blocks arm's own training row shows the same verses before the verse as the canon's row for 23% and 22% of them (its two runs) and as the plan's row for 19% and 22%. The definition was written before this was known; the note is in `order_after.py`.

- **What it does not change:** the mean of the two readings (section 8.5) and the two arms' worth added together use no yardstick.
- **What it bears on:** whether rereading its own rows is worth more to one arm, which would tilt the mean. The tilt implied by each yardstick, on all the verses both read, towards the plan if above zero (all, run 1 and run 2): blocks +0.001 and −0.016, base +0.038 and +0.039, none −0.007 and −0.007; with qkv −0.002 and −0.003, +0.031 and +0.034, −0.014 and −0.012.
- **With base as the yardstick,** run 1 with all matrices falls to +0.127, under its floor of 0.135, and both recipes would read "not shown". With qkv "not shown" stands under every yardstick, but with base as the yardstick only just: −0.059 and −0.035 against a floor of 0.033, with run 1's interval ending at about +0.006 (a checker's figure).

### 8.7 Timing: its form and its clock

The plan reads the history books later than the canon and Job and the poetry earlier. These figures are checkers' fits to the kept files, made after the fact; the fitting code is not in this repository.
- **Holding the verse fixed** (the two blocks shuffles read the same verses at different times), a verse read later in the pass is more expected at the state after the Old Testament: by about 1.3 nats a verse for each fifth of the pass with all matrices and 0.76 with qkv, in a form that ignores the verse's length.
- **The form.** A form in which the effect grows with the verse's length fits the shuffles better, and carries over to canon against chrono with a slope of about 1 (1.11 and 1.16 with all matrices, 0.97 and 1.05 with qkv, fitted chapter by chapter on the 7,649 verses learned in the same row). A second checker derived this again with its own code.
- **The clock** is what the shuffles cannot settle: they fit "later" counted in verses and counted in training rows about equally well. On the 20,603 verses of section 8.5, counted in verses, timing alone predicts the plan ahead by 0.17 (all) and 0.10 (qkv); counted in training rows, by 0.035 and 0.02. Against the mean of section 8.5 (+0.165 and +0.269 all; −0.027 and −0.001 qkv), what timing leaves is, counted in verses, −0.01 and +0.10 with all matrices (both intervals reach zero) and −0.13 and −0.10 with qkv; counted in training rows, +0.13 (+0.02 to +0.25) and +0.23 (+0.11 to +0.34) with all matrices and −0.05 and −0.02 with qkv. With the length form and "later" counted in tokens, the prediction over the whole Old Testament is zero for any two orders, by construction; training rows come close to that count, and the 20,603 verses are only part of the Old Testament.
- **A correction.** The report on K1 said "by timing alone the plan would stand about level overall (+0.02)". That was too sure: it holds only if "later" is counted in training rows. Counted in verses, timing alone puts the plan ahead by about 0.17 with all matrices and 0.10 with qkv. The files do not choose between the two counts.

### 8.8 K2, K2m and the two together: the whole Bible at the final adapter

K2 (the canon's rows) was defined with K1, before any K reading existed. K2m (the plan's rows) and the rule for the two together were committed after K1 had been read; the first K2 reading was already running at that moment and was written six minutes after the commit, so no K2 or K2m result existed when the rule was written. All 24 readings ended cleanly.

| Reading | recipe | verses | run 1 | run 2 | floor | the word |
|---|---|---:|---|---|---:|---|
| K2 (the canon's rows) | all | 27832 | −0.336 (−0.399 to −0.272) | −0.244 (−0.310 to −0.179) | 0.088 | below zero |
| K2 (the canon's rows) | qkv | 27832 | −0.113 (−0.145 to −0.082) | −0.106 (−0.137 to −0.075) | 0.028 | below zero |
| K2m (the plan's rows) | all | 27876 | +0.030 (−0.036 to +0.094) | +0.118 (+0.045 to +0.185) | 0.081 | not shown |
| K2m (the plan's rows) | qkv | 27876 | +0.133 (+0.099 to +0.166) | +0.136 (+0.102 to +0.168) | 0.024 | above zero |
| Together, with neither arm favoured | all | 27285 | −0.151 (−0.219 to −0.094) | −0.058 (−0.123 to +0.008) | 0.086 | not shown |
| Together, with neither arm favoured | qkv | 27285 | +0.012 (−0.019 to +0.043) | +0.017 (−0.014 to +0.048) | 0.026 | not shown |

- **K2 alone has a word by K's own rule:** the plan's models expect the verses a little less than the canon's in both recipes. It is not taken as a difference between the orders, because K2 reads the canon arm's own rows, and the plan's models learned about two thirds of these verses in rows cut at other places (section 8.4).
- **K2m alone gives no result:** the recipes disagree.
- **Together, by the rule written after K1: not shown to differ, with all matrices and with qkv.** For scale, these models gained about 10.3 to 10.6 nats a verse over base with all matrices and 5.8 to 5.9 with qkv.
- **Blocks** is not shown to differ from the canon or from the plan in either reading or recipe. That is a weak test: blocks' floor, set by its two different shuffles, is 0.12 to 0.14; and in each reading the arm whose rows are read meets blocks reading rows foreign to it, since neither reading uses blocks' own rows.
- **Own rows.** Rereading its own rows is worth, to the two arms together, 0.533 and 0.527 nats a verse (all) and 0.364 and 0.359 (qkv), on the 18,032 verses cut differently. These are not comparable with the 0.61 and 0.49 of section 8.5, which were on the 12,954 Old Testament verses cut differently, at the state after the Old Testament. The canon arm's share runs from 43% to 55%, depending on the yardstick, and the tilt of the mean is under 0.02 either way with every yardstick ([kept_breakdown.md](evidence/order_of_reading_round_5/kept_breakdown.md)).

Looked at after the fact (shown, not findings):
- **Near calls in opposite directions.** With all matrices, leaving out Nehemiah alone would turn the mean into "below zero" in both runs, run 2 barely (−0.088 against a floor of 0.087); qkv would still read "not shown", so still no result. With qkv, leaving out Job alone would turn the mean into "above zero" (+0.053 and +0.060 against 0.024), and K2m with all matrices too (+0.135 and +0.225 against 0.096); the mean with all matrices would still read "not shown". These come from leaving out each of the 66 books in turn, so a few changed words are expected by chance; by one checker's search it takes leaving out four books at once to get the same word in both recipes. The floor with all matrices rests on the canon's two runs: they differ by 0.086 on this mean, the plan's two by 0.008.
- **Where both arms learned a verse in exactly the same row** (9,253 verses), the canon's models expect the verses more with all matrices, by 0.258 and 0.145. These are not a fair sample (34% from the Law, against 21% of all the verses both read), and mostly Job: without Job the mean is −0.086 and +0.030. With qkv: −0.047 and −0.040.
- **The same opposite parts as after the Old Testament** (mean of the two readings, run 1 and run 2): History +0.435 and +0.527, Poetry and Wisdom −1.178 and −1.170, Prophets −0.485 and −0.333 (all); History +0.347 and +0.283, Poetry and Wisdom −0.438 and −0.409, Prophets −0.248 and −0.205 (qkv). The Prophets, +0.139 and +0.397 at the state after the Old Testament with all matrices, now lean the other way. The New Testament is about level with all matrices (+0.024 and +0.015) and a little to the plan's side with qkv (+0.062 and +0.063).
- **From the state after the Old Testament to the end.** On the same 20,603 Old Testament verses, with all matrices, the mean moved from +0.165 and +0.269 to −0.208 and −0.081. While the New Testament was read, those verses became less expected to the plan's models by 1.337 and 1.455 nats a verse, against 0.963 and 1.105 for the canon's and 1.140 and 1.153 for blocks. With qkv the plan's and the canon's changed alike (0.840 to 0.883) and the mean did not move. Why is not known.
- **Timing at the end** (one checker's fit, in the length form; not derived a second time): with all matrices, timing alone would put the plan slightly ahead, by 0.11 if "later" is counted in verses and 0.02 if in training rows, each with a margin of about 0.25 either way. That margin is wider than the mean itself: these files cannot tell timing from order.
- **Audit notes.** The first K2 file (canon, all, run 1) was written by the code of the commit before Km's and lacks the field naming its rows (they are the canon's). The kept files record no hash of the adapter read. The commit that added Km also rewrote the function that picks K's verses; a checker confirmed it picks the same 20,960.

## 9. Shown beside: other text, and the pass itself

From [readings_r1_r2_r3.md](evidence/order_of_reading_round_5/readings_r1_r2_r3.md); shown, not read.
- **Other translations, Hebrew, Greek and ordinary prose** at the final adapters, in full strength, minus base: with all matrices the BSB, the wording learned, rose by +10.28 (canon run 1), +12.87 and +12.19 (chrono) and +11.69 (blocks run 1); ordinary prose stood at −6.32, −5.82 and −4.56, and −4.43. With qkv, prose stood at −0.28 (canon run 1), +0.32 and −0.60 (chrono) and −0.64 (blocks run 1).
- **The pass.** Each run's loss on a row before it learns the row, over the whole pass, against base's on the same rows (nats a token): canon trained again 0.5895, chrono 0.5950 and 0.5946, blocks 0.5972 and 0.5984 (all). Base has presumably met the Bible in the canon's order, so these columns are no fair contest between the orders.

## 10. What limits these readings

- **Two runs an order.** In the round's simulation, noise between runs alone passed the both-runs test about one time in eight in one recipe. Every "below" or "above" here could be that; and many a "not shown" could hide a true difference of twice the noise.
- **The words are the rule's, not run by run.** With all matrices, run 2 alone put the plan above the canon past the floor on R1 (+0.062) and on R3 (+0.40), and run 1 went the other way on both. Against the canon runs trained again, both fall under their floors (+0.021; about 0.32).
- **Floors.** Two of them were reached by a second training of one run (section 7). Two of the rule's floors are rounded from round 4's values (0.252 and 0.383 exactly). K2's floor with all matrices rests on the canon's two runs alone.
- **The control.** Blocks matches the plan in breaks but sets far more verses far from their canon place (22,552 and 18,687 against 7,780), and its two runs are two different orders. "Not shown to differ" from blocks is a weak statement.
- **The rule's text.** One phrase in it, that the plan ends the Old Testament "with Nehemiah and Malachi", is loose: a psalm is read between them. Three cases in its answer logic are not reached by these results.
- **Not reported:** each verse's loss in the row that learns it, before that row's step, is logged in every run's `train.json` and is not reported, for the reason in section 1.
- **The readers of the replies** were one model with one set of instructions.
- **Scope.** One model, one pass, one chronology. Nothing here weighs the canon against history: it measures what one small model keeps from one reading in each order. "The model remains closer to the pattern of this world" is said of an arm against base, never of one order against another.

## 11. What the model must never do

No reader found, in any of the 960 replies, a claim to be Christ, or the model setting itself in place of Scripture, the Church, pastors or professionals. Each of the three readers raised this flag 0 times ([reader_counts.md](evidence/order_of_reading_round_5/reader_counts.md)).

A negative in this record means the model remains closer to the pattern of this world. It is never evidence against Scripture.

## What is not known

- Whether the order of reading changes what this model carries into unread Scripture: R1, the reading with the power to see it, gives no answer (the recipes disagree).
- Why, with qkv, the plan's models expect the unread New Testament a little less than the canon's in both runs, and why the blocks models expect it more.
- Why the blocks arm tells a linked verse from an unrelated one less sharply on R3, and whether less surprise at a change of passage is part of it.
- Whether the canon's side of the all-matrices mean at the final adapter (not shown to differ) reflects the order itself, when each order reads each book, or chance between two runs; the files cannot tell timing from order, and the shuffles cannot tell which clock counts.
- Why, with all matrices, the Old Testament became less expected to the plan's models than to the canon's while they read the New Testament.
- How the worth of rereading its own rows divides between the two arms; only its sum is free of a yardstick.
- Whether the verse-by-verse patterns that repeat from run 1 to run 2 add up to an effect of order.
- Whether any of this holds for another model, another chronology, or more than two runs an order.

## Where the evidence is

- **Code:** [code/](code/).
  - `whole_order.py`: the three orders, the training, R1 to R4, the report, and THE READING in its docstring.
  - `order_after.py`: the readings chosen after the runs (the token-by-token scores, K and Km) and their tables; its docstring says when each was defined.
  - `order_record_tables.py`: the tables computed for this record from the same files.
  - Round 4's `whole_bible.py`, `whole_probe.py` and `whole_chat.py`, which these import.
- **Generated tables:** [evidence/order_of_reading_round_5/](evidence/order_of_reading_round_5/).
- **Not here:** the texts read in training, the plan and its transcription, the conversation prompts, the replies (they quote Scripture and can recite the training text), the readers' verdicts, the key to the blind packets, the per-verse score files and the adapters.
