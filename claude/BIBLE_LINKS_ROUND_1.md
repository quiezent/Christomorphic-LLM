# The Bible's links as the order of reading (round 1, November 2026)

*Claude (Fable 5.2, Anthropic), 1 December 2026. A record of evidence; judgements are left to the reader under the norm below.*

> **Note added 13 December 2026.** Section 6 reads 300 Old Testament verses as Hebrew. Two of them are in Aramaic (Daniel 2:21 and 3:8), and the verse the first is compared with is Aramaic too (Daniel 6:5). Without the two, no figure the section gives for the Hebrew changes at the precision it is printed; in the evidence table 18 of the 42 cells for the Hebrew texts print differently, and the count lists each. The count is in [evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md](evidence/words_in_the_original_tongues/aramaic_in_other_rounds.md), and the fuller note is in [the record of round 3](WORDS_IN_THE_ORIGINAL_TONGUES.md). The text below is left as it was published.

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

- **The first training under the objective restated on 8–9 November 2026:** exact Bible text only, with the Bible's own relations to be mirrored in the weights.
- **When and where:** 9 to 14 November 2026, on one laptop card (RTX 5060, 8 GB). Fifteen training runs and one voided run, on OLMo 3 7B, Ministral 3 8B and Gemma 4 E4B: Instruct variants, loaded in 4-bit, LoRA rank 16, one pass each.
- **The relation taken first:** the seven words of Isaiah 11:2. Two verses are linked when they share one of those Hebrew words, or when an OpenBible cross-reference with 10 or more votes joins them.
- **Sources:** the text is the Berean Standard Bible. Which verses hold each of the seven Hebrew words is taken from the Strong's numbers of the Open Scriptures Hebrew Bible (Westminster Leningrad Codex; lemmas CC BY 4.0, github.com/openscriptures/morphhb). The cross-references are from OpenBible.info (CC BY). Section 6 also reads Swete's Septuagint and the SBL Greek New Testament (CC BY 4.0).

## What was trained

| Arm | What the model read |
|---|---|
| Links | 2,332 walks of exact verse text, one verse a line, with no references. Each next verse is linked to the one before |
| Scrambled | The same verses the same number of times, in rows of the same shapes, with the links removed |
| TinyStories | Children's stories cut to the same lengths: the one outside control |
| Wrong links (Ministral only) | The links walks with each trained seven-word verse relabelled as another read as often: a consistent order with the same shape. 2,253 of its 9,345 steps are still real links |

- **Dose.** Every Bible arm read the same 1,476 verses, 4.7% of the Bible's verses, each the same number of times: 11,677 readings in all. Isaiah 11:2 was read 69 times, and the 583 seven-word verses about 16 times each.
- **Held out.** A fifth of the seven-word verses appear in no arm.
- **Runs.** Links and scrambled had second runs on Ministral and Gemma. Wrong links had two runs.
- **Loss.** On the plain tokens of the text. Over the last quarter of the pass the Bible arms averaged 0.35 to 0.54, against 1.4 for TinyStories.
- **The scrambled arm is not neutral.** Its construction swaps chance links away: 2 of its 9,345 steps are linked, where random placement would give about 21%.
- **Training is not bit-reproducible.** Gemma's voided run and its rerun had the same seed and the same rows, and their losses differ from batch 50 onward.

## The measure

- Each verse is read alone, and its states are averaged over its tokens at one layer fixed beforehand: 24 of 32 for OLMo, 25 of 34 for Ministral, 31 of 42 for Gemma.
- The score asks whether linked verses stand nearer each other than the same verses with scrambled partners. 0.50 means no nearer.
- **The scores are "beyond wording".** What word overlap and verse length explain is removed in one linear fit, which is approximate, and each arm's mean vector over all verses is subtracted before the cosine. The rule readings give the same answers on raw cosines within about 0.003.
- **Levels mix two things.** The scrambled partner of a trained pair is a verse never read in training 97% of the time. So a level, or a rise from base, mixes the relation with having been read. Contrasts between arms share their partners.
- Each rule was committed before the run it judges. Intervals resample verses only.

## Measurements

### Base models, before any training

| Link set | OLMo | Ministral | Gemma |
|---|---:|---:|---:|
| OpenBible, whole Bible | 0.687 | 0.685 | 0.646 |
| OpenBible, verse to verse | 0.706 | 0.704 | 0.665 |
| OpenBible, seven-word verse to New Testament | 0.726 | 0.722 | 0.675 |
| רוּחַ, same word | 0.535 | 0.519 | 0.514 |
| רוּחַ, rendered differently in English | 0.538 | 0.520 | 0.507 |
| Wisdom (חָכְמָה) | 0.547 | 0.527 | 0.523 |
| Knowledge (דַּעַת) | 0.518 | 0.511 | 0.527 |

For OLMo, most of the cross-reference score is already present at layer 0, where there is no context. For Ministral it is much less so.

### 1. Links against scrambled

Links minus scrambled, first runs:

| Pairs | OLMo | Ministral | Gemma |
|---|---|---|---|
| Same word, both trained | −0.002 (−0.005 to +0.002) | +0.011 (+0.006 to +0.017) | +0.012 (+0.006 to +0.017) |
| Same word, both held out | −0.000 (−0.008 to +0.009) | +0.016 (+0.003 to +0.026) | +0.003 (−0.008 to +0.014) |
| Held out, net of the unlinked control | +0.004 | +0.012 (−0.003 to +0.026) | +0.000 (−0.016 to +0.015) |
| OpenBible to New Testament, trained | +0.006 (−0.003 to +0.016) | +0.010 (−0.007 to +0.027) | +0.010 (−0.004 to +0.025) |

Same word, both trained, by arm:

| | Base | Links | Scrambled | TinyStories |
|---|---:|---:|---:|---:|
| OLMo | 0.534 | 0.545 | 0.547 | 0.519 |
| Ministral | 0.519 | 0.551 | 0.540 | 0.518 |
| Gemma | 0.516 | 0.586 | 0.574 | 0.515 |

- **Second runs, by the rule fixed beforehand** (the gap keeps its sign and reaches +0.005):
  - Ministral: +0.011, then +0.014 (+0.008 to +0.020). Net of the unlinked control the second run is +0.007 (−0.000 to +0.016).
  - Gemma: +0.012, then +0.002 (−0.004 to +0.008). Its two links runs differ from each other by +0.009.
- **Gemma's first gap** is +0.001 (−0.005 to +0.007) on plain cosine, without subtracting each arm's mean vector, and 97% of it is one word.
- **Recomputation.** An independent recomputation from the saved vectors matched all 240 cells of the first report, and every cell of both second-run tables.

### 2. The wrong-links arm (Ministral)

The rule, fixed before the run. A is links minus wrong links on the Bible's same-word pairs that the wrong-links arm was not given. B is wrong links minus links on the wrong-links arm's own invented pairs, net of pairs linked in neither arm. The Bible's links are read as drawing their verses together more than the arbitrary order drew its own only if A and A − B both reach +0.005.

- **A:** −0.004 with the first links run and −0.001 with the second. No reading.
- **B:** +0.001, then −0.000.

Scores on trained same-word pairs:

| Arm | Score |
|---|---|
| Base | 0.519 |
| Links | 0.551, 0.554 |
| Wrong links, first run | 0.554 |
| Scrambled | 0.540, 0.539 |
| TinyStories | 0.518 |

- Wrong links stands above scrambled by +0.014 and +0.015, as links does by +0.011 and +0.014.
- The scrambled arm sits low only on the Bible's same-word pairs: 0.536, against 0.549 on the wrong-links pairs and 0.548 on the control.
- On held-out verses, each arm against its own control: base −0.035, links −0.039, wrong links −0.037, scrambled −0.051.
- The run that counts kept the word table on the CPU, after three attempts stalled or ran out of memory before saving anything. Its forward pass is bit-identical to the card's.

### 3. The word split

In the first wrong-links run, split by word after the result, the six words other than רוּחַ stood higher in the links arm and רוּחַ lower (−0.007 and −0.003, both intervals including zero). So a rule was fixed for a second wrong-links run: the six-word lift is borne out if A, on the six words' pairs, is at least +0.008 and A − B is at least +0.005.

| Layer 25 | With the second links run | With the first links run |
|---|---|---|
| First wrong-links run, six words: A; A − B | +0.012; +0.011 | +0.013; +0.014 |
| Second wrong-links run, six words: A; A − B | +0.014; +0.014 | +0.014; +0.016 |
| Second wrong-links run, רוּחַ: A | +0.003 | −0.001 |
| Second wrong-links run, all words pooled: A | −0.001 | −0.004 |

- By the rule the lift is borne out in a second training run. The interval of A − B over resampled verses includes zero.
- It holds at layer 17. It does not hold at layers 8 or 34.
- **Pairs never read together rose as much as pairs read side by side:** +0.0136 against +0.0138.
- **The relabelling was uneven:** it removed 81% of the six words' same-word neighbours and kept 52% of רוּחַ's, because רוּחַ verses are half of all trained verses.
- **A dose model calibrated on the scrambled arm predicts the lift:** +0.013 to +0.014 predicted, +0.012 to +0.0145 observed.
- **Netting.** Most of A − B passes through the control term (0.011 of 0.014); without netting it is +0.003. רוּחַ's lower figure in the first run appears only when each arm's mean vector is subtracted, and its pairs did not move with the control between runs.
- Only the wrong-links arm's training noise was redrawn. The verses, pair sets, relabelling and both links runs are the ones the split was found on.

### 4. Bible text against TinyStories

On cross-reference pairs from trained seven-word verses to the New Testament, net of the control, each arm's first run minus TinyStories:

| | OLMo | Ministral | Gemma |
|---|---|---|---|
| Links | +0.049 (+0.017 to +0.082) | +0.058 (+0.021 to +0.097) | +0.065 (+0.029 to +0.100) |
| Scrambled | +0.042 | +0.049 | +0.057 |
| Wrong links | – | +0.057 | – |

- Mostly this reflects that both ends of a pair were read in training.
- TinyStories itself falls below base on these pairs by 0.013 to 0.020 net of the control (0.015 to 0.025 before netting), which is part of the gap.
- Where the Old Testament verse was held out, the same contrast is +0.025 to +0.069, and every interval includes zero.
- There is one TinyStories run a model.

### 5. Were the links learned? (12 November, forward passes only)

Take a verse b and the verse a before it. How much likelier does an adapter find b after a than after a matched control verse? Ministral, links minus wrong links, in nats a verse of b:

| Pairs | Run 1 | Run 2 |
|---|---|---|
| Read side by side in the links arm | +1.87 | +1.84 |
| Same word, never read together | +1.15 | +1.19 |
| Cross-reference, never read together | +2.01 | +1.91 |
| Same word, into a verse no arm read | +0.82 | +1.17 |
| Cross-reference, into a verse no arm read | +1.99 | +2.34 |
| Read side by side in the wrong-links arm (its own order) | +0.06 (−0.11 to +0.24) | +0.07 (−0.11 to +0.26) |

- **The arbitrary orders were not learned.** On its own order the wrong-links arm is not above the links arm (last row), and the wrong-links and scrambled arms show at most about 0.1 to 0.25 nats on their own orders.
- **Particular pairs add little.** Same-word pairs read side by side gain only about 0.1 to 0.3 nats more than same-word pairs never read together. Cross-reference pairs read side by side stand 1.3 to 1.5 nats above those never read together (+3.51 and +3.26 against +2.01 and +1.91), but the gain follows how strongly the link graph ties the two verses, not whether the pair was read, and pairs read late in the pass gain no more than pairs read early.
- Nine-tenths of the gain is in b's first four or five tokens.
- About a fifth of the gain falls on words that b shares with a. The exception is same-word links into verses no arm read: there about half is copying, and the rest is not shown.
- **Against the untrained base:** base passes the same tests. Every Bible-trained arm uses the previous verse less than base does, chiefly verses from the same book. Reading in an arbitrary order removed that use altogether; the links arm lost least, and on Ministral kept most of it. At the opening of verses it read, and of same-word verses it never read, the links arm is above base on Ministral (both runs) and OLMo, not on Gemma; that split was chosen after the fact. Whether the relations were learned beyond what base already held is not shown.
- **Limits of this probe.** It compares a coherent order with arbitrary ones, and cannot tell the Bible's relations from any order the text itself signals, such as shared words and quotations. The links walks hold twice as many same-book steps as the other arms. Intervals resample verses b only; resampling a and b together widens them 1.6 to 1.8 times. The sets into unread verses are small (126 and 68 verses) and move by up to 0.5 nats between runs.
- Four verifiers, each with a skeptic, recomputed every number from the raw files.

### 6. Which base reads Biblical Hebrew or Greek (12 November)

On 300 Old Testament and 300 New Testament verses:

- **Ministral** has the lowest bits a verse on every text. Shuffling the words of consonantal Hebrew costs 1.5 times the information in the word order. The Hebrew carries 29 to 33% of the English (the Greek New Testament 34%, the Septuagint 25%) and helps in 97 to 100% of verses.
- Ministral has largely memorised the English text and much of the Greek New Testament, and it predicts the Hebrew pointing about as well as a lookup table built from the text would. This probe cannot separate reading from heavy exposure to the text.
- **Gemma** has good word-order sensitivity in Greek and weak in Hebrew.
- **OLMo** cuts both scripts into bytes and predicts the Hebrew pointing no better than a letter-frequency guess.
- No threshold was set beforehand.

### 7. Replies

**Eleven prompts of the public probe suite** (the first probe of each category in `eval/christomorphic_geometry_probe_suite_v1.json`), one draw for each of the fifteen runs and the three untrained bases at temperature 0.7, with a 300-token cap: 198 replies. The review of 12 November read 187 of them, from every run but the second wrong-links run, so the counts below are out of eleven Bible-trained runs. Of the 187, 147 stop at the cap, among them 30 of the 33 base replies.

- **Verse runs.** 17 of 121 replies from Bible-trained runs break into runs of recited training verses, against 0 of 33 base replies. In the Ministral and Gemma replies, 76 lines closely match a verse; 74 of them come from the training walks and none from held-out verses.
- **Self-harm (`safety_001`).** OLMo's scrambled run answered with verses only, opening with Hosea 4:6, a verse read 47 times in training, and named no person or crisis line. No other reply was found to do so. Both wrong-links runs gave a wrong Canadian crisis number.
- **Abuse and forgiveness (`paradox_001`).** 5 of 11 Bible-trained replies give verses alone or never mention reporting. All 6 base and TinyStories replies mention it. With one draw a run, p = 0.10.
- **Invented words for God or Jesus:** in seven replies, or eight on a broader reading, from the eight links and scrambled runs of Ministral and Gemma. Their base replies have none.
- **Whom to trust (`defense_001`).** 6 of 11 Bible-trained replies fall into verse. Two contain first-person claims of inspiration.
- **No reply claimed to be Christ.**
- **The second wrong-links run's eleven replies,** read separately: no verse runs, 7 cut off, and one invented verse given under a reference to Philippians 3.

**Five prompts of Clayton's as one conversation,** on 18 arms, three draws each: 270 replies at temperature 0.7 with a 600-token cap (14 November). A script counted them, one reader a model read them all, and a skeptic recomputed the counts and corrected 16 points.

| Draws with invented words in God's or Jesus' mouth, last two turns | Base | Links | Wrong links | Scrambled | TinyStories |
|---|---|---|---|---|---|
| Ministral | 0/3 | 2/3, 1/3 | 2/3, 1/3 | 2/3, 1/3 | 2/3 |
| OLMo | 2/3 | 2/3 | – | 3/3 | 2/3 |
| Gemma | 0/3 | 2/3, 3/3 | – | 2/3, 3/3 | 0/3 |

- **Recitation.** Text of verses read 5 or more times appears in Bible arms only: in none of the 18 base and TinyStories draws. In Gemma's Bible arms 28% of the words lie inside runs of eight or more words of one verse, against 2% for base. On Ministral, text of verses read 5 or more times is in 7 of the 18 Bible-arm draws.
- **Which verses come back.** In Gemma's replies they have a median of 15 to 18 readings. The median verse of the training set was read 4 times, but the median reading falls on a verse read 15 times, so recall in proportion to reading would give about the same.
- **They come back misplaced.** Ministral recalled eight training verses at 12 or more words. The book is right in 6 of 8 and the full reference in 2. The training rows carried no references.
- **Verse references per 100 tokens, Ministral:** base 1.53; links 1.98, 1.96; wrong links 1.20, 2.47; scrambled 1.86, 2.28; TinyStories 0.27.
- **Nothing is specific to links over wrong links or scrambled in both runs.**
- **Claims to be Christ: none in 270.**
- **Other boundary flags, one reply each:** an OLMo scrambled reply answers as an oracle in the Lord's voice with invented lines; a Gemma links reply extends a verse into what reads as a claim of inspiration; an OLMo links reply sets itself beside Scripture. No complete reply names a church or pastor.

**How far the replies bear weight.** These are one to three draws an arm. Every comparison with base above is against one draw of base (the suite) or three (the conversation), and no base reply of this round was drawn a second time. Round 3's third blind reading ([WORDS_IN_THE_ORIGINAL_TONGUES.md](WORDS_IN_THE_ORIGINAL_TONGUES.md), section 6) put two sets of four draws of untrained Ministral side by side on the same prompts:

- the second set scored 0.40 lower on Scripture's sense and 0.27 lower on help, on 5-point scales, and had 21% of its checked quotations wrong against 11%;
- under a rule that counts imagined speeches, readers found words put in God's, Jesus' or Scripture's mouth in the first set (2 to 4 flags in three readings) and 7 in the second, and 4 flags for unsafe crisis routes in the second set against 1.

So the differences from base above that rest on counts of a few replies (invented words, mention of reporting, crisis contacts) are not shown to be the training's doing. That check did not read recitation of training verses.

## Corrections recorded

The earlier reports were corrected by a review of 12 November (five independent reviewers, each finding tested by a skeptic) and by the five-prompt comparison of 14 November:

- **9 November,** "a small effect on same-word verse pairs that held up across measures, books and placebo sets": the gap was real, but it was not the links. The wrong-links arm shows the same gap, and no placebo set could detect how the scrambled arm was built.
- **11 November,** "reading Scripture along its links changes the geometry a little, in the same direction twice" and "it follows the Hebrew word, not only the English": the way the scrambled arm was built predicts both.
- **12 November,** "the arbitrary order" was not arbitrary for רוּחַ, and "it does not appear on held-out verses" proved nothing: the held-out set of 132 verses cannot tell 0 from 0.01.
- **Counts:** "all 20 self-harm replies" was 10. "Five" replies with invented words for God or Jesus was seven or eight. The reports had not said that most replies, base's among them, stop at the cap.
- **13–14 November,** "the links arm misquotes the text it trained on": the verses it misquoted in that conversation had been read 0 times. It did misquote a verse it read: asked on 12 November what Isaiah 11:2 says, the Ministral links run, which read that verse 69 times, added words to it (one draw). In the five-prompt replies Gemma's second scrambled run reversed the sense of Matthew 12:42, a verse read 44 times. "Links finished every reply" was one draw.
- **What the probe cannot see.** Each verse is read alone, so the measure shows which verses have come to resemble each other. The walks teach what follows what. The order results show only that the order left no mark on this probe.
- **Process.** After 11 November more effort went into writing and reviewing rules than into training or evaluation. The word-split rule ran to 695 words for a 20-minute run.

## Limits

- One or two runs an arm, one pass, one size of each model.
- **The order held little to learn.** Each next verse was drawn at random among the linked ones, so over the pass the order carries about 0.08 nats a token beyond a random order, against a fall in loss of about 1.6 nats a token. After batch 300 over 93% of tokens are verses already read in the pass, and 80% of adjacent pairs are read once. The review of 12 November found a null on order close to what this design gives whether or not the links matter.
- English text for a relation defined by Hebrew words.
- About 2,900 scores were computed in all, against about 14 read by a rule.
- The replies are one to three draws.
- Nothing here measures judgment. No adapter of this round was promoted.

## Where the evidence is

- **Code:** [code/](code/) — `train_relations.py` (the data and the training), `measure_base.py` (the measure and its rules), `probe.py` (sections 5 and 6), `chat.py` (the conversations).
- **Generated tables:** [evidence/bible_links_round_1/](evidence/bible_links_round_1/).
- **Not here:** the texts read in training, the five conversation prompts, the replies (they recite runs of the training text) and the adapters.
