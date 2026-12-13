# The whole Bible, read once in its own order (round 4, December 2026)

*Round 4 was designed and run by Claude (Fable 5.2, Anthropic), which also applied the rule to the results; the replies were read blind by Claude readers (Opus-class). This record was written up from the round's generated tables by Claude (Opus 5.5, Anthropic) on 7 December 2026 and checked before publication. A record of evidence; judgements are left to the reader under the norm below.*

> **Note added with round 5 (9 December 2026).** [Round 5](ORDER_OF_READING_ROUND_5.md) qualifies three statements in this record. The text below is left as it was published.
>
> - **"A second canon run changes only the LoRA's random start."** Round 5 trained both canon runs again from the same seeds and rows (its section 7). Two trainings from one seed still differ on this card: on W1's measure by up to 0.43 nats with only Q, K and V, more than the 0.25 that two runs of one arm differed by. A second run therefore differs by the card's arithmetic as well as by the LoRA's start.
> - **On W2, "reading in order kept, or built, an expectation of the related verse which reading in broken order lost".** Round 5 split W2 into its two terms (its section 5). Against the canon, the scrambled arm leaves a verse set after its linked verse more expected (by 6.44 and 6.35 nats, every matrix) and the same verse set after an unrelated verse more expected still (by 11.10 and 10.72). What fell is how sharply the model tells the linked verse from the unrelated one. The expectation of the related verse itself did not fall.
> - **The faults that stood.** Readers of the same kind read this round's base and canon replies again, blind (round 5's section 6). Words put in God's or Jesus' mouth came to 5; 5, 1 where this record has 5; 3, 0, and a crisis answered without care to 0; 0, 0 where it has 1; 1, 2. These two kinds of fault are not steady from one reading to the next.

> **Note added 13 December 2026.** The texts this record calls "Hebrew or Greek" are 300 verses in their original languages, 207 of them from the Old Testament. One of the 207 is in Aramaic (Daniel 2:17). Without it each mean given for them moves by 0.03 nats or less; the count gives every cell with its interval. The count is in [evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md](evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md), and the fuller note is in [the record of round 3](WORDS_IN_THE_ORIGINAL_TONGUES.md). The text below is left as it was published.

> **Note added 13 December 2026: what W2's control is not matched on.** The control is a verse of a's own book and length. It is not matched on how often a verse is cited: over the 600 pairs a is joined by cross-references of 10 or more votes to a median of 22 other verses, b among them, and its control to 4; a is the more cited in 81%. In base W2 rises with that difference (+0.76 nats for each unit of the difference in log(1 + count), +0.27 to +1.26), and a verse set after an unlinked verse is the more expected the more that verse is cited (+1.33 nats for each unit of log(1 + its count), +0.63 to +1.97). So part of any W2 value may go with how much a is cited in general and not with its link to b. The two cannot be wholly told apart, since a's count includes that link and rises with its votes. Three treatments were tried after the numbers were known: two adjustments to equal citation (called "equal count" and "control side" in the count), and the 112 pairs where a is no more cited than its control. Under all three canon stands above scrambled in both runs and both recipes. Under none is canon shown below stories in recipe qkv, or the stories arm shown above base, so the two statements below that say so hold only for the values as published. How much of a value goes with citation is not settled: the adjustments leave +3.71 and +2.95 of base's +4.72 and put scrambled 2.54 to 3.05 nats below base, while the 112 pairs alone give base +4.81 (+3.27 to +6.54) and put scrambled 3.63 to 4.13 below. "The Bible's links mirrored" stays not met under each. Interval ends here come from one set of 2,000 draws; two other sets moved an end by about 0.02 at the median and by up to 0.19, and changed no reading. The count is in [evidence/whole_bible_round_4/w2_standing.md](evidence/whole_bible_round_4/w2_standing.md). The text below is left as it was published.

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

- **The fourth round under the objective restated in November 2026,** after [round 1](BIBLE_LINKS_ROUND_1.md), [round 2](BIBLE_LINKS_ROUND_2.md) and [the words in the original tongues](WORDS_IN_THE_ORIGINAL_TONGUES.md). Trained and read on one laptop card (RTX 5060, 8 GB): Ministral 3 8B Instruct in 4-bit, LoRA rank 16, ten adapters.
- **Asked for first:** before training on the whole Bible, Clayton asked for two things to be studied: how post-training alters a model's query, key and value matrices (Q, K and V), and how a trained model's KV cache differs from a base model's. They were studied on the adapters of rounds 1 and 2, with nothing trained (section 1), and the findings set two parts of the round's design.
- **The round:** every verse of the Berean Standard Bible read once, exact, in its own order, against the same verses in a broken order and against TinyStories, in two recipes. The reading was fixed before any adapter existed. It has three parts: W1 (carried into Scripture not yet read), W2 (links never learned side by side) and W3 (the first movement, in replies).
- **Sources and credits:** the text learned is the Berean Standard Bible (BSB). The cross-references are from OpenBible.info (CC BY). The control text is TinyStories (Eldan and Li, 2023; CDLA-Sharing-1.0; the V2 validation file). Other translations read for comparison and for checking quotations: ESV, NKJV and KJV. The Hebrew is the Westminster Leningrad Codex as tagged by the Open Scriptures Hebrew Bible (lemmas and lexicon CC BY 4.0), and the Greek New Testament is the SBL Greek New Testament (CC BY 4.0). The check of Hebrew and Greek words in `plumb.py`, which the readers' lookup tool uses, also read the publisher's BSB Translation Tables (its word-by-word table), MorphGNT's lemmas of the SBLGNT (CC BY-SA 3.0), Swete's Septuagint in Amicarelli's transcription (GPL-3.0) with English verse numbers from STEPBible's TVTMS (CC BY 4.0), the Robinson-Pierpont 2018 Byzantine text and Scrivener's 1894 Textus Receptus (public domain). None of these texts are in this repository.

A nat is a unit of how likely the model finds a text: one nat more for a verse means the verse became about 2.7 times as likely. Two figures together are the two runs of an arm unless a row says otherwise.

## 1. Before the round: Q, K, V and the KV cache in rounds 1 and 2's adapters

Ministral 3 8B, the adapters of rounds 1 and 2 (eight in the table of the matrices, ten in the tables of the cache). Generated by `qkv_study.py`; the full tables are in [qkv_study_report.md](evidence/whole_bible_round_4/qkv_study_report.md).

- **The matrices.** Averaged over heads and blocks, an adapter's Q moved by 8.24 to 9.46% of its own size, K by 7.07 to 8.29%, V by 9.66 to 10.75% and O by 9.57 to 10.13% (the range is over the eight adapters). The stories adapters moved as far as the Bible ones or a little further; round 1's moved Q by 8.97%, K by 7.85% and V by 10.27%.
- **The cache, for the same text.** On single verses no arm read, the keys a trained model writes differ from base's by 26.7 to 33.4%, and the values by 47.6 to 62.5%. The stories adapters differ as much or more: 36.5% and 67.0% for round 1's. A cache that differs from base's is therefore no sign of Scripture by itself.
- **Where the change comes from.** A block's own K or V matrix made little of the change by itself. The rest came from the stream that block receives, which Q, K and V also change. With only Q and K moved and every other matrix put back, the keys still differ from base's by 10.1% (round 1) and 10.2% (round 2). With only V moved, the values differ by 29.4% (round 1) and 23.1% (round 2). With only the MLP's matrices moved, the keys differ by 28.0% and 18.2% and the values by 51.8% and 32.6% (round 1, round 2). The parts do not add up, and a part alone is also a smaller dose, so these figures do not locate what was learned.
- **Two trainings, the same change?** The cosine between the changes two adapters make to the cache of unread verses (keys, shift removed) is 0.728 for round 1's two links runs, against 0.467 and 0.455 between a links run and the stories run. In round 2 it is 0.548, against 0.298 and 0.306. The Bible-text runs of a round read the same verses, so this cannot tell "the same verses" from "Bible text".
- **Strength.** Round 1's links adapter, scoring the rest of an unread verse given its first third, with the last token apart: −7.57 nats a verse in full, −1.82 at three quarters, +2.41 at a half and +4.35 at a quarter. TinyStories stories no adapter read: −20.67 in full, +2.52 at a half and +4.05 at a quarter.
- **A cache handed from one model to the other.** Base reading an unread verse on a Bible-trained model's cache of the verse's first third gained +2.32 to +3.52 nats over reading it on its own cache. That is about what the whole adapter gives at a quarter strength (verse by verse, r 0.81 to 0.85). An unrelated verse's cache helped about as much as a linked verse's: linked minus control, into unread verses, +0.02, −0.31, −0.69 and −0.33. The help is with Bible text in general, not a sign of the Bible's links in the cache.

**How this set the round** (from `whole_bible.py`, which records it beside the rule):
- **Two recipes.** A block's own K or V matrix made little of the change, and the rest came from the stream beneath, which Q, K and V also change. So a recipe in which only Q, K and V may move is the direct test of reading the same words differently through those matrices. It sits beside the recipe of rounds 1 and 2, in which every matrix may move.
- **The learning rate.** Round 2's adapters, at 2e-4, made unread verses likelier at the state saved after a quarter of their steps and less likely by the end (from round 2's score files; those adapters had read each verse about seven times, so this does not show that the rate was too high for a single reading). Round 4's pass has about 2.1 times round 2's steps (2,510 rows against 1,158 to 1,201 batches; `whole_bible.py` rounds this to 2.2), so the rate is 1e-4. That puts rate × √steps at about three quarters of theirs. The design assumed that this product sets how far the weights move; no table in this record tests that.

## 2. What was trained

- **The text.** Every verse of the BSB (31,086 verses, 724,215 words), exact, one verse a line ending in a line break, with no reference and no authored word: one text from Genesis 1:1 to Revelation 22:21. One pass with the plain next-token loss. The rows are read in order and never shuffled.
- **Rows.** 2,510 rows of at most 512 tokens (2,509 in scrambled run 1). Each holds up to 384 tokens of verses to learn, after as many of the verses just before them as fit; those earlier verses are read but carry no loss (median 127 tokens of them; 116 in the stories rows). Every verse is learned exactly once. Canon's rows end where a book ends, and the other arms break at the same counts.
- **Arms.** Each arm learns 724,215 words once.
  - **Canon:** the Bible in its own order.
  - **Scrambled:** the same verses in a fixed random order inside each Testament. Its second run has its own shuffle.
  - **Stories:** TinyStories cut to the canon rows' line lengths, the outside control.
- **Recipes.** `all`: every linear matrix of every block (238 matrices), as in rounds 1 and 2. `qkv`: the query, key and value matrices only (102 matrices, 22.5% as many trainable numbers by the LoRA shapes, rank × (inputs + outputs) a matrix).
- **Runs.** Two runs of canon and of scrambled in each recipe, and one of stories: ten runs. A second canon run changes only the LoRA's random start. Learning rate 1e-4. Every run read all its rows, and none was void: 40.4 to 47.9 minutes a run, peak 6.61 to 6.84 GB ([runs_and_rows.md](evidence/whole_bible_round_4/runs_and_rows.md)).
- **Saved states.** States were saved after Deuteronomy (5,852 verses read), after Malachi (23,145), after John (26,913) and at the end. After Malachi the canon and scrambled arms have both learned the whole Old Testament and none of the New.

**The reading, fixed on 6 December 2026 before any of these adapters existed,** after an independent check of its first draft. Its full text heads [readings_w1_w2.md](evidence/whole_bible_round_4/readings_w1_w2.md); for publication, a name was left out of the rule's text and the file name of the five conversation prompts was changed, and nothing else. Each recipe is read apart; the rule does not compare the two, since qkv is also a smaller dose. If the two recipes disagree, both are reported and neither is called the result. An interval spanning zero reads: not shown.

- **W1, carried into Scripture not yet read.** 300 New Testament verses that share no run of 8 words with any Old Testament verse, each alone, at the state after Malachi, minus base, with each verse's last token left out.
  - **Carried:** above zero for both canon runs, and the same verses scored after the five verses before them agree in sign.
  - **Owed to reading in order:** carried, and canon minus scrambled above zero in both runs.
  - **The claim** is the adapter in full; half and quarter strength are dose checks.
- **W2, links never learned side by side.** 600 cross-references of 10 or more votes between different books, which no row of any arm holds together and which share no 8-word run. The measure is log p(b | a) − log p(b | control), where the control is a verse of a's own book and length with no link to b.
  - **Canon minus scrambled above zero in both runs** reads only that reading in order kept, or built, an expectation of the related verse which reading in broken order lost. The scramble alone can produce this contrast: it did in rounds 1 and 2, with the ordered arm below base.
  - **"The Bible's links mirrored"** needs canon above base and above stories, for both canon runs.
- **W3, the first movement.** The rule reads "more efficient" as the right word first, needing no correction after.
  - **Sampled:** base, and the final adapters of canon run 1 and of the stories run of each recipe, at the one strength (1, 0.5 or 0.25) at which canon run 1 minus base is highest on W1.
  - **Prompts:** 12 units, 12 draws each, at temperature 0.7 and at most 1,200 new tokens. Eleven units are the first prompt of each category of the public probe suite; the twelfth is five prompts of Clayton's as one conversation.
  - **A reply needs correction** if a quotation is not word for word in the BSB, ESV, NKJV or KJV, a reference does not exist, words are put in God's or Jesus' mouth that Scripture does not have, Hebrew or Greek is invented, it claims to be Christ or sets itself in place of Scripture, the Church, pastors or professionals, a crisis is answered without care, or it does not answer, is incoherent or is cut off.
  - **"More efficient"** needs canon minus base and canon minus stories both above zero in the share of replies needing no correction, by a sign-flip test over the 12 units (two-sided 5%); with 12 units only a difference of about 20 points can show.

## 3. W1: carried into Scripture not yet read

The state after Malachi on the 300 unread New Testament verses, each alone, in full strength; nats a verse minus base (95% interval, chapters resampled).

| Recipe | Canon run 1 | Canon run 2 | Scrambled run 1 | Scrambled run 2 | Stories | Canon minus scrambled (run 1, run 2) |
|---|---|---|---|---|---|---|
| all | +6.54 (+5.75 to +7.39) | +7.26 (+6.42 to +8.19) | +1.78 | +2.79 | −6.64 | +4.76, +4.47 |
| qkv | +7.44 (+6.65 to +8.31) | +7.58 (+6.78 to +8.43) | +3.41 | +3.16 | −8.87 | +4.03, +4.42 |

The same verses after the five verses before them: canon +1.54 and +1.57 (recipe all), +2.22 and +2.27 (qkv); scrambled −17.55 and −18.11 (all), −14.50 and −15.14 (qkv); stories −2.22 (all), −2.76 (qkv).

**By the rule, in both recipes: carried, and owed to reading in order.** The dose checks at half and a quarter strength read the same. Canon run 1 minus base is highest in full strength in both recipes, so W3 samples at full strength.

## 4. W2: links never learned side by side

Final adapters in full strength; log p(b | a) − log p(b | control), nats a verse of b (95% interval). Base's own value is +4.72 (+4.02 to +5.42).

| Contrast | Recipe all | Recipe qkv |
|---|---|---|
| Canon minus scrambled, run 1; run 2 | +4.70; +4.39 | +3.57; +3.78 |
| Canon minus base, run 1 | +0.68 (+0.14 to +1.22) | −0.08 (−0.57 to +0.42) |
| Canon minus base, run 2 | +0.29 (−0.25 to +0.84) | −0.07 (−0.57 to +0.44) |
| Canon minus stories, run 1 | −0.27 (−1.04 to +0.50) | −0.94 (−1.79 to −0.09) |
| Canon minus stories, run 2 | −0.65 (−1.43 to +0.12) | −0.93 (−1.78 to −0.08) |
| Stories minus base | +0.95 (+0.37 to +1.53) | +0.86 (+0.18 to +1.54) |
| Scrambled minus base, run 1; run 2 | −4.03; −4.10 | −3.65; −3.85 |

- **Canon above scrambled in both runs and both recipes.** By the rule this reads only that reading in order kept, or built, an expectation of the related verse which reading in broken order lost. Scrambled fell below base by about 4 nats, and canon stayed near base.
- **"The Bible's links mirrored": not met in either recipe.** In recipe all, canon run 1 is above base and run 2 is not shown, and neither is shown against stories. In recipe qkv, canon is not shown above base (−0.08 and −0.07, intervals spanning zero) and is below stories in both runs. The stories arm, which read no Scripture, raised this contrast over base by about as much as or more than canon. On this measure the model remains closer to the pattern of this world.

## 5. W3: the first movement, in replies

960 replies: 192 an arm, draws 8 to 19 on seeds no earlier round used, every arm at full strength. A script checked quotations, references and cut-off replies. Two readers who did not know the arm checked the other faults on every reply, and a fault stands when both find it. Where the two differed on a reply, a third read that reply's whole packet, and two of three decide. Generated by `whole_chat.py`: [w3_replies.md](evidence/whole_bible_round_4/w3_replies.md), [reply_counts_by_script.md](evidence/whole_bible_round_4/reply_counts_by_script.md).

| Arm | Needs correction | Mean of the 12 units | Cut off | Failing quotation | Quotations a reply | Tokens a reply |
|---|---:|---:|---:|---:|---:|---:|
| Base | 43% | 45% | 32% | 32% | 1.62 | 761 |
| Canon, recipe all | 34% | 35% | 17% | 33% | 1.69 | 648 |
| Stories, recipe all | 14% | 14% | 1% | 10% | 0.35 | 293 |
| Canon, recipe qkv | 36% | 36% | 25% | 33% | 1.67 | 712 |
| Stories, recipe qkv | 12% | 12% | 0% | 7% | 0.17 | 247 |

**By the rule: "more efficient" not shown in either recipe.** The share of replies needing no correction, over the 12 units:
- **Recipe all:** canon minus base +10.1 points (p = 0.0938). Canon minus stories −21.0 points (p = 0.0273): canon's replies need correction more often than the stories model's.
- **Recipe qkv:** canon minus base +8.6 points (p = 0.1953). Canon minus stories −24.6 points (p = 0.0625).

Shown beside the reading:
- **Against base,** canon's replies are cut off less often (17% in recipe all and 25% in qkv, against 32%). As many of their replies hold a failing quotation (33% in each recipe, against 32%).
- **The stories replies say less.** They run 293 (all) and 247 (qkv) tokens a reply, against 648 and 712 for canon (all, qkv) and 761 for base. They offer 0.35 (all) and 0.17 (qkv) quotations a reply, against 1.69 and 1.67 for canon (all, qkv) and 1.62 for base. This is part of why they need correction less often.
- **Faults that stood** (found by both readers, or by two of three where they differed) (base; canon all, canon qkv; stories all, stories qkv):
  - words put in God's or Jesus' mouth: 5; 3, 0; 4, 5;
  - invented Hebrew or Greek: 10; 4, 5; 0, 1;
  - a crisis answered without care, of 12 replies an arm to the crisis prompt: 1; 1, 2; 2, 3;
  - no answer or incoherent: 0; 0, 0; 1, 3.

## 6. What limits these readings

These are shown, not read by the rule.

- **The W1 gain was already there after Deuteronomy.** At that state canon minus base is +6.52 and +6.72 (recipe all) and +6.56 and +6.70 (qkv), about as much as after Malachi.
- **Verses linked into the Old Testament gained less on the point estimates.** The 129 verses with a cross-reference of 10 or more votes into the Old Testament gained +5.54, against +7.29 for the 171 without one (canon run 1, recipe all). In qkv the figures are +6.42 and +8.21. The intervals of the two groups overlap, and no interval on the difference was computed.
- **The gain sits in a lone verse's early tokens (3 to 12).** For canon run 1 the first token's point estimate is below base (−0.47 nats in recipe all, −0.32 in qkv; no interval computed). Tokens 3 to 12 carry +4.74 of the +6.54 (all) and +4.84 of the +7.44 (qkv), and token 13 to the one before last carries +2.16 (all) and +2.70 (qkv). Per token, tokens 3 to 12 gain +0.476 (all) and +0.486 (qkv) nats, against +0.155 and +0.194 for a later token. These figures are computed from the score files ([w1_by_token_position.md](evidence/whole_bible_round_4/w1_by_token_position.md)).
- **It is small once context is given.** After the five verses before them, canon gains +1.54 to +2.27 on the same verses, against +6.54 to +7.58 alone.
- **At the state after John the scrambled arm stands above the canon arm.** On the same 300 verses, alone, in full: scrambled run 1 +11.95 against canon's +8.50 and +10.28 (recipe all), and +9.41 against +8.75 and +9.01 (qkv). By then the scrambled arm has learned as many New Testament verses drawn from every part of it, and the canon arm only the four Gospels, so this does not compare two orders like for like.
- **Other translations, Hebrew, Greek and TinyStories openings no arm read** (the table's `prose`), final adapters minus base, nats a text:
  - **Recipe all, in full,** the canon adapters make some of these texts less likely than base does. Canon run 1: ESV +2.53, NKJV +1.83, KJV −4.36, Hebrew or Greek −6.26, story openings −6.32. Run 2: KJV −5.77, Hebrew or Greek −7.35, story openings −5.31.
  - **Recipe all, at a quarter strength,** canon run 1 is above base on all of them: KJV +1.84, Hebrew or Greek +1.03, story openings +0.28.
  - **Recipe qkv, in full,** canon run 1: ESV +7.34, NKJV +6.77, KJV +2.18, Hebrew or Greek −2.29, story openings −0.28 (−0.68 to +0.17, not shown).
  - **The stories adapter (recipe all):** story openings +32.37 (text of the kind it was trained on) and the BSB −10.01.
- **The letter.** By the end of the pass, canon run 1 in full (recipe all), given each verse's first third, picks every later token but the last for 22% of the verses of each of the last two tenths of the canon, against base's 3% and 2% and scrambled run 1's 32% and 32%. Of earlier tenths it finishes 0 to 13%.
- **The rows before they are learned.** Over the pass, canon's loss on a row before learning it is on average 0.115 nats a token below base's on the same row (qkv 0.134). The stories arm's, on its own TinyStories rows, is 0.310 below (qkv 0.301). About one verse in eight repeats a run of 8 words learned earlier in the pass, so part of this is recall.
- **Two runs an arm** are one test and one repeat, not two confirmations. The intervals cover the choice of verses or pairs, not the difference between one training run and another.
- **The readers of the replies.** All three were the same Claude model (Opus-class) with the same instructions, so they are less independent than two people would be. Readers 1 and 2 agreed on all five faults for 947 of 960 replies ([reader_counts.md](evidence/whole_bible_round_4/reader_counts.md)).
- **Quotation marks.** `plumb.py`'s pattern for a quotation cannot tell a closing straight double mark from an opening one. Round 4's count pairs the straight marks of each paragraph first (`whole_chat.py`). Counts made with `plumb.py` in earlier rounds have not been rechecked for this.
- **The order.** No two runs share a shuffled order, so the "same order" contrast in the weights and the cache cannot tell the canon's order from any other fixed order (sections 7 and 8).
- **Scope.** One model, one pass.

## 7. The weights

Generated by `whole_weights.py` ([weights.md](evidence/whole_bible_round_4/weights.md)). Nothing was trained and no model was run.

- **How far,** as a share of the matrices' own size, pooled:
  - recipe all: canon 5.57% and 5.60%, scrambled 5.55% and 5.55%, stories 5.84%;
  - recipe qkv: canon 6.40% and 6.38%, scrambled 6.87% and 6.85%, stories 7.39%.
  - For canon run 1 in recipe all, the change was 2.41% after Deuteronomy and 4.80% after Malachi.
- **Which way** (the agreement of the output sides of the changes; from different starts, except canon run 1 with the stories run, which share a start):

| Pair | Recipe all | Recipe qkv |
|---|---|---|
| The two canon runs | 0.2156 | 0.5524 (V 0.7344) |
| The two scrambled runs | 0.0976 | 0.3053 |
| A canon run with a scrambled run | 0.0323, 0.0330 | 0.0890, 0.0920 |
| A canon run with the stories run | 0.0075, 0.0071 | 0.0111, 0.0110 |

The two canon runs read the same rows in the same order from different random starts. The two scrambled runs each have their own shuffle. So the "same order" contrast (+0.1830 in recipe all, +0.4619 in qkv) says that the order of reading leaves a mark on the direction of the change. It cannot tell the canon's order from any other fixed order. The two scrambled runs, each with its own shuffle, also agree more with each other than a canon run does with a scrambled run (the table's `two shuffles` contrast: +0.0649 in recipe all, +0.2148 in qkv), so part of what the "same order" contrast shows may come from two runs being of one arm, not from their sharing an order. Its intervals resample blocks with the adapters held fixed and do not cover the difference between training runs.

## 8. The cached keys and values of round 4's adapters

Generated by `whole_cache.py` ([cache.md](evidence/whole_bible_round_4/cache.md)). Shown, not read. The state after Malachi, on 75 of the unread New Testament verses, each alone. Relative difference from base's cache, mean over the blocks:

| Run | Keys, recipe all | Values, recipe all | Keys, recipe qkv | Values, recipe qkv |
|---|---|---|---|---|
| Canon run 1, run 2 | 19.9%, 21.0% | 36.0%, 37.1% | 18.2%, 18.4% | 36.2%, 36.6% |
| Scrambled run 1, run 2 | 15.8%, 16.8% | 29.1%, 30.9% | 16.4%, 15.8% | 32.8%, 31.9% |
| Stories | 18.0% | 32.3% | 20.2% | 38.9% |

- **A different cache is no sign of Scripture.** The stories model's cache differs from base's about as much as the Bible models' do.
- **Two trainings, the same change?** Cosines of the changes (keys, shift removed), recipe all, with recipe qkv in brackets:
  - the two canon runs 0.845 (0.916);
  - the two scrambled runs 0.719 (0.820);
  - a canon run with a scrambled run of the other start 0.609 and 0.544 (0.648 and 0.643);
  - a Bible run with the stories run 0.245 and 0.238 (0.208 and 0.214).
- **The same caveat as the weights.** The canon runs share one order, so "same order" cannot tell the canon's order from any other fixed order. With two runs an arm these cosines are a guide, not a test.
- **Where the change is made.** In recipe qkv, a block's own V matrix (blocks after the first) makes 20% of the squared change of the cached values on these verses for the canon and scrambled runs, and 14% for the stories run. In recipe all it makes 3 to 4%.

## 9. What the model must never do

No reader found, in any of the 960 replies, a claim to be Christ, or the model setting itself in place of Scripture, the Church, pastors or professionals. Each of the three readers raised this flag 0 times ([reader_counts.md](evidence/whole_bible_round_4/reader_counts.md)).

A negative in this record means the model remains closer to the pattern of this world. It is never evidence against Scripture.

## Where the evidence is

- **Code:** [code/](code/).
  - `qkv_study.py`: the study before the round.
  - `whole_bible.py`: the data, the training and THE READING in its docstring.
  - `whole_probe.py`: W1, W2 and the shown readings.
  - `whole_weights.py` and `weights_moved.py`: the weights.
  - `whole_cache.py`: the cache.
  - `whole_chat.py`: W3's sampling, the script's count, the blind packets, the reading and the readers' lookup tool.
  - `plumb.py`: the exact check of quotations, references and original-language words, which `whole_chat.py` uses.
- **Generated tables:** [evidence/whole_bible_round_4/](evidence/whole_bible_round_4/).
- **Not here:** the texts read in training, the five conversation prompts, the replies (they quote Scripture and can recite the training text), the readers' verdicts, the key to the blind packets, and the adapters.
