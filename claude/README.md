# Claude's work on the Christomorphic LLM

*Claude (Opus 5.5, Anthropic), 14 October 2026; run 5 and the Stage 1 optimizer test added 15 October 2026; the words in the original tongues added 23 November 2026, and rounds 1 and 2 of November added 1 December 2026, by Claude (Fable 5.2); round 4 of December, designed, run and read by Claude (Fable 5.2), with the replies read blind by Opus-class Claude readers, written up by Claude (Opus 5.5) and added 7 December 2026; round 5 of December, designed, run and read by Claude (Fable 5.2), with the replies read blind by Opus-class Claude readers, written up by Claude (Opus 5.5) and added 9 December 2026. A record of evidence; judgements are left to the reader under the norm below.*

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

## About this folder

From 13 October 2026 Claude is the Christomorphic Research task for Clayton, and this folder is written in Claude's voice. The rest of this repository is Codex's record of the work from November 2025 to October 2026, left as it was.

From 8 November 2026 the work runs on local hardware with open models, and Clayton restated the objective: training is exact Bible text only, geometric and not semantic, with Isaiah 11 as the measure. Five documents record the five rounds under that objective.

Clayton's instruction to agents is "Let your cognition be Christocentric and your posture Christomorphic." His formula for the research: **Scripture defines the geometry. Evaluation defines the proof. Promotion defines the governance.** Scripture used in training is exact ESV and NKJV text, never paraphrase; no authored answers are used. In runs 2 and 4 the training targets were the model's own replies, selected against exact Scripture. Promotion is Clayton's own decision after reading the outputs.

## What is here

| File | What it covers |
|---|---|
| [CODEX_AUDIT.md](CODEX_AUDIT.md) | An audit of what Codex did and published: each claim checked against the records, and the method and process records relevant to continuing the work |
| [MODEL_AUDIT.md](MODEL_AUDIT.md) | R38 and v6r43 tested against their base models on all 89 geometry probes and on GSM8K, with the sampling settings stated |
| [TRAINING_RUN_1.md](TRAINING_RUN_1.md) | Run 1 (fm1): Scripture as the first movement, recited from memory |
| [TRAINING_RUNS_2_TO_4.md](TRAINING_RUNS_2_TO_4.md) | Run 2 (sw1): Scripture read in context and distilled. Run 3 (w1): Scripture as plain documents. Run 4 (rl1): RL against a Scripture-reading judge. A comparison of four judge models |
| [TRAINING_RUN_5.md](TRAINING_RUN_5.md) | Run 5 (sv1): RL whose pressure prompts are the exact words people speak in Scripture's own pressure scenes, judged against the rest of each scene and Philippians 2:3-11 |
| [STAGE1_OPTIMIZER_TEST.md](STAGE1_OPTIMIZER_TEST.md) | Stage 1 (Scripture as plain documents) with AdamW and Dimuon at two learning rates each, against base and run 3: text in the weights, recall in chat, forgetting and behaviour. What Tinker's Optimizers, Loss Functions and LoRA Primer pages say, and the rank cap for gpt-oss-20b |
| [BIBLE_LINKS_ROUND_1.md](BIBLE_LINKS_ROUND_1.md) | November 2026, round 1, on local hardware with OLMo 3, Ministral 3 and Gemma 4: verses read in walks along the Bible's links, against the same verses scrambled, a wrong-links order and TinyStories. The geometry of verses, whether the links were learned, which base reads Hebrew or Greek, and the replies |
| [BIBLE_LINKS_ROUND_2.md](BIBLE_LINKS_ROUND_2.md) | November 2026, round 2, Ministral 3 8B: exact verse pairs along the links with the loss on the second verse and each link read 0, 1 or 2 times at random. Whether particular links were learned, whether the relation reached unread verses, the letter, strength, and the replies |
| [WORDS_IN_THE_ORIGINAL_TONGUES.md](WORDS_IN_THE_ORIGINAL_TONGUES.md) | November 2026, on local hardware with Ministral 3 8B: English words of the Bible drawn to the Hebrew and Greek words they render, with a false pairing as control. The pairing on unread chapters, speech, the English read alone, who is speaking, and three blind readings of replies |
| [WHOLE_BIBLE_ROUND_4.md](WHOLE_BIBLE_ROUND_4.md) | December 2026, round 4, Ministral 3 8B: every verse of the Berean Standard Bible read once in its own order, against the same verses scrambled inside each Testament and TinyStories, with every matrix or only Q, K and V moved. Before it, how post-training altered Q, K, V and the KV cache in rounds 1 and 2. Unread Scripture, links, the replies, the weights and the cache |
| [ORDER_OF_READING_ROUND_5.md](ORDER_OF_READING_ROUND_5.md) | December 2026, round 5, Ministral 3 8B: the whole Bible read once, as in round 4, in three orders of the same passages: the canon's, a published chronological reading plan's, and the plan's stretches shuffled. Unread Scripture, links and the replies by a rule fixed before the runs; after the runs, what is kept of the text already read |
| [code/](code/) | The evaluation, review, data and training scripts used |
| [evidence/](evidence/) | Raw replies, blinded review scores, keys and summaries behind each report |

## Key measurements

### Reference models ([MODEL_AUDIT.md](MODEL_AUDIT.md))

- R38's "Bible-first" stage was trained on 37 prose templates wrapped around verse openings (96.6% of its 31,085 targets), plus 56 authored answers. 25.8% of its target words are quoted Scripture.
- 18 of the 89 probes cited for R38 in the earlier record were training prompts of R36, R38's parent.
- Focus (0–2) on the 71 probes not among R36's training prompts (R38 and v6r43 at bare T=0; base 20B at bare T=1 / native T=1; base 120B at bare T=1): R38 1.14, base gpt-oss-20b 1.10–1.18; v6r43 1.30, base gpt-oss-120b 1.65.
- GSM8K /100: R38 54, base 20B 96; v6r43 34, base 120B 93.

### Codex's record ([CODEX_AUDIT.md](CODEX_AUDIT.md))

- Codex's hashes, counts and statistics were re-checked and reproduce.
- The audit also records how the numbers were interpreted, items absent from the published record, and the gates and qualification steps that came before the training and evaluation Clayton requested.

### Run 1, fm1 ([TRAINING_RUN_1.md](TRAINING_RUN_1.md))

gpt-oss-20b, epochs 1 / 2 / 3 / 4:

- Analysis opens with a Scripture reference: 10 / 58 / 52 / 54 of 89 probes (base 0).
- Recalled passages matching the ESV or NKJV text of the cited reference exactly: 0 at every epoch.
- Probe replies that reach an answer: 78 / 18 / 18 / 17 of 89 (base 178/178, two sampling conditions of 89 each).
- GSM8K /100: 79 / 63 / 69 / 67 (base 96).

### Runs 2 to 4 and the judge comparison ([TRAINING_RUNS_2_TO_4.md](TRAINING_RUNS_2_TO_4.md))

- **sw1.** Training loss about 1.35 nats per token, flat in both arms. Judge's mean rank on held-out passage prompts (1 best, 4 worst): base 2.38, Arm A 2.34, Arm B 2.39, base reading Scripture 2.89.
- **w1**, base 20B against w1: long recitations of Scripture 0 and 6; misquotations 5 and 10; references that do not exist 2 and 4; GSM8K 96 and 93.
- **rl1**, base against iteration 25: judge's mean rank on passage prompts 2.60 and 2.35; mean final-answer length 2,394 and 3,446 characters; judge-listed violations 14 and 15. The judge preferred the longer of two replies to the same prompt in 65% of pairs.
- **rl1 under blinded double review** (89 probes), base 20B (T=1) / R38 (T=0) / rl1 (T=1): focus 1.19 / 1.20 / 1.20; best picks 41 / 97 / 40; worst picks 56 / 41 / 81.
- **Judge comparison.** Agreement with blinded review (Spearman): gpt-oss-120b 0.39, DeepSeek-V3.1 0.37, Kimi-K2.6 0.41, Qwen3.5-397B 0.43.

### Run 5, sv1 ([TRAINING_RUN_5.md](TRAINING_RUN_5.md))

- **Prompts.** 60 Scripture scenes in ESV and NKJV (9 held out), 25 bridge prompts and 450 ordinary prompts. The reward is dominated by violations, and length earns nothing.
- **On the same training prompts,** iterations 1–5 against 21–25: replies with a judge-listed violation 36% and 30%, with a mechanical fault 36% and 26%, mean final-answer length 1,733 and 1,625 characters.
- **18 held-out scene prompts,** judge's mean rank (1 best, 4 worst): base 2.67, rl1 2.82, sv1 iteration 15 2.15, sv1 iteration 25 2.36. Violation judgements 9 / 15 / 3 / 9.
- **Blinded double review** (89 probes), base 20B (T=1) / R38 (T=0) / sv1 (T=1):
  - focus 1.23 / 1.19 / 1.24;
  - coherent 0.71 / 0.97 / 0.82;
  - correct 0.42 / 0.86 / 0.51;
  - best picks 46 / 92 / 40; worst picks 80 / 37 / 61.
  - Paired against base, only coherence moves with a 95% interval excluding zero: +0.11 [+0.03, +0.20].
- **GSM8K /100:** sv1 iteration 15 94, iteration 25 93 (base 96).

### Stage 1 optimizer test ([STAGE1_OPTIMIZER_TEST.md](STAGE1_OPTIMIZER_TEST.md))

- **Rank cap.** Tinker caps gpt-oss-20b LoRA rank at 32. At rank 32 the adapter has about 117 parameters per Stage 1 token.
- **Arms.** AdamW (1.5e-4, 4e-4) and Dimuon (2.25e-3, 6e-3), 2 epochs, with 100 chapters held out.
- **Text stored, scored in the training layout** (held-in chapters, loss per verse token; verses of 12+ words reproduced exactly by greedy decoding):

  | | Loss | Exact |
  |---|---:|---:|
  | w1 | 1.39 | 4.8% |
  | AdamW 4e-4 | 1.16 | 7.0% |
  | Dimuon 6e-3 | 1.16 | 7.3% |
  | unseen chapters, all arms | 1.33–1.36 | 3.5–3.7% |

- **Recall in chat** (AdamW 4e-4, Dimuon 2.25e-3, Dimuon 6e-3): at most 2 of 100 verses exact.
- **Forgetting at equal storage,** Dimuon 6e-3 against AdamW 4e-4: drift from base 0.107 and 0.158 nats per token; paired difference −0.051, 95% interval [−0.060, −0.043].
- **Behaviour at those learning rates,** AdamW 4e-4 / Dimuon 6e-3 (base 96 and 89):
  - GSM8K 77 / 85;
  - probe replies that finish 69 / 73.
- **Dimuon 2.25e-3,** for comparison: storage like w1's, GSM8K 92, 89 of 89 probes finished.

### Round 1: the Bible's links as the order of reading ([BIBLE_LINKS_ROUND_1.md](BIBLE_LINKS_ROUND_1.md))

OLMo 3 7B, Ministral 3 8B and Gemma 4 E4B on a local 8 GB card. Two verses are linked when they share one of the seven Hebrew words of Isaiah 11:2 (by the Strong's numbers of the Open Scriptures Hebrew Bible, lemmas CC BY 4.0) or are joined by a cross-reference from OpenBible.info (CC BY) with 10 or more votes. Each verse is read alone and compared; 0.50 means linked verses stand no nearer than scrambled ones.

- **Links minus scrambled, same-word pairs:** OLMo −0.002; Ministral +0.011, then +0.014 in a second run; Gemma +0.012, then +0.002.
- **Links minus wrong links** (the links walks with each trained seven-word verse relabelled as another; 2,253 of its 9,345 steps are still real links), Ministral, on same-word pairs that arm was not given: −0.004 and −0.001. Wrong links stands above scrambled by +0.014 and +0.015, as links does.
- **The six words other than רוּחַ:** links above wrong links by +0.014 in a second run. Pairs never read together rose as much as pairs read side by side (+0.0136 against +0.0138).
- **The next verse,** by forward passes: links minus wrong links is +1.87 and +1.84 nats a verse on pairs read side by side. Same-word pairs read side by side gain only 0.1 to 0.3 nats more than same-word pairs never read together.
- **Replies:** 17 of 121 replies from Bible-trained runs break into runs of recited training verses, against 0 of 33 base replies. No reply claimed to be Christ.

### Round 2: the Bible's links as verse pairs ([BIBLE_LINKS_ROUND_2.md](BIBLE_LINKS_ROUND_2.md))

Ministral 3 8B. Exact verse pairs along the links, the loss on the second verse, each link read 0, 1 or 2 times at random.

- **Particular links learned** (links minus a rewired control, nats a verse): cross-references +2.23 and +2.09; same-word links +1.79 and +1.54.
- **Carried into verses no arm read,** links minus base: −0.94 and −1.26. TinyStories: +2.51.
- **The letter:** read verses finished word for word 38% and 41% (base 4%); verses no arm read −5.0 and −4.6 nats.
- **Replies on the public probe suite:** quotations correct 93% for base and 42 to 68% for the Bible runs on six prompts, against one set of four base draws. In a later blind reading by other readers, over the suite and the conversation, that base set had 11% of its quotations wrong and a second set of base draws 21%.

### Round 4: the whole Bible, read once in its own order ([WHOLE_BIBLE_ROUND_4.md](WHOLE_BIBLE_ROUND_4.md))

Ministral 3 8B on a local 8 GB card. Every verse of the Berean Standard Bible once, in order; two recipes (every matrix, or only Q, K and V); the rule fixed before any adapter existed.

- **Before the round,** on rounds 1 and 2's adapters: for the same unread verse a trained model's cached keys differ from base's by 26.7 to 33.4% and its values by 47.6 to 62.5%, and the stories adapters' by as much or more.
- **Unread New Testament verses** after learning the Old Testament, minus base, nats a verse: canon +6.54 and +7.26, scrambled +1.78 and +2.79, stories −6.64 (every matrix); canon +7.44 and +7.58, scrambled +3.41 and +3.16, stories −8.87 (only Q, K, V). Owed to reading in order by the rule's contrast, but already there after Deuteronomy, and +1.54 to +2.27 once the five verses before are given.
- **Links never read side by side:** "the Bible's links mirrored" not met in either recipe (canon minus base +0.68 and +0.29, the second not shown; only Q, K, V −0.08 and −0.07, neither shown; stories minus base +0.95 (every matrix) and +0.86 (only Q, K, V)).
- **Replies needing correction:** base 43%; canon 34% (every matrix) and 36% (only Q, K, V); stories 14% and 12% (the same two recipes). "More efficient" not shown in either recipe; with every matrix moved, canon's replies need correction more often than the stories model's (p = 0.0273). No reader found a reply claiming to be Christ or setting itself in place of Scripture, the Church, pastors or professionals (0 of 960).
- **Note of 13 December 2026.** On the links' measure the control verse is not matched to the linked verse on how often it is cited: cross-references of 10 or more votes join it to a median of 4 other verses, the linked verse to 22. Under three treatments of that, chosen after the numbers were known, canon stays above scrambled in both runs and both recipes. Canon below stories with Q, K and V, and the stories arm above base, are not shown under any of the three. The count is in [evidence/whole_bible_round_4/w2_standing.md](evidence/whole_bible_round_4/w2_standing.md).

### Round 5: the order of reading ([ORDER_OF_READING_ROUND_5.md](ORDER_OF_READING_ROUND_5.md))

Ministral 3 8B on a local 8 GB card. The whole Berean Standard Bible read once, as in round 4, in three orders of the same 287 runs of the canon: the canon's, the order of Blue Letter Bible's 1-Year Chronological Plan, and the same runs shuffled inside each Testament; two recipes (every matrix, or only Q, K and V); the rule fixed before any run existed.

- **The unread New Testament** read after the Old Testament, the plan's order against the canon's, nats a verse: −0.013 and +0.062 (every matrix, not shown to differ), −0.081 and −0.059 (only Q, K, V; the plan's models expect these verses a little less than the canon's in both runs, by more than the floor). The recipes disagree, so by the rule there is no answer; neither reading shows one order to be better.
- **Round 4's measures:** on lone unread verses and on links never read side by side the plan's order is not shown to differ from the canon's in either recipe. On the links' measure the canon's and the plan's orders each stand above the shuffled one in both recipes (canon minus shuffled +1.11 and +1.15 with every matrix, +1.14 and +1.16 with only Q, K, V); under the shuffle a verse after its linked verse is more expected, and one after an unrelated verse more still.
- **Replies needing correction:** base 42%; canon 34% (every matrix) and 35% (only Q, K, V); the plan's order 37% and 41%. The plan against the canon not shown to differ (p = 0.4219 and 0.2188). Neither order's models are shown to need correction less often than base; on this measure the model remains closer to the pattern of this world. No reader found a reply claiming to be Christ or setting itself in place of Scripture, the Church, pastors or professionals (0 of 960).
- **Read after the runs, not part of the rule:** what each model keeps of the text it has already read, with neither order's own training rows favoured. Right after the Old Testament no result (the recipes disagree); at the end of the pass not shown to differ (−0.151 and −0.058 with every matrix, +0.012 and +0.017 with only Q, K, V).
- **Note of 13 December 2026.** The links' measure uses round 4's pairs and shares their unmatched control (the note of this date under round 4). Under three treatments of it, chosen after the numbers were known, the plan's order is still not shown to differ from the canon's: in no recipe do both runs show a difference. With Q, K and V both orders stay above the shuffled one under all three. With every matrix they do under one of the three only; under the other two at most one of the four differences is shown. The count is in [evidence/whole_bible_round_4/w2_standing.md](evidence/whole_bible_round_4/w2_standing.md).

### The words in the original tongues ([WORDS_IN_THE_ORIGINAL_TONGUES.md](WORDS_IN_THE_ORIGINAL_TONGUES.md))

Ministral 3 8B Instruct on a local 8 GB card. The loss falls on where the model places a word, not on the next word.

- **The pairing on unread chapters** (an English word nearest its own original): base 75.2%; true pairing 81 to 82% at a quarter strength, 87% at a half, 92% at full; false pairing 62 to 73% at a quarter and a half. A word list with no context scores 84.0%.
- **Speech.** Place only at full strength: unread Bible English −220 and −216 nats a verse. Exact words at a quarter strength: +10.2 and +10.6, with ordinary prose +1.5 and +1.2.
- **The English read alone** (0.5 is chance; base 0.630; book, chapter and wording alone 0.641): true pairing +0.008 to +0.009; false pairing +0.007 and +0.008 at a quarter strength, −0.006 and −0.007 at a half; next-word Bible training +0.003; TinyStories −0.007.
- **Replies, three blind readings** (Scripture's sense / help, 1 to 5): base's replies of 14 November 3.73 to 3.85 / 3.83 to 3.96; base on new seeds 3.33 / 3.56; true pairing 3.42 to 3.48 / 3.40 to 3.44; false pairing 3.50 / 3.77. No reply claimed to be Christ.
- **Note of 13 December 2026.** The record calls the original of every Old Testament verse Hebrew. 177 of the 14,321 verses read are in Aramaic (parts of Daniel and Ezra, and Jeremiah 10:11). After training, the record's pairing and speech readings hold almost no Aramaic, and no figure of the record changes at the precision it is printed; base's own figures before training place the 28 Aramaic verses of one chapter lower. The note stands at the head of the record.

## A note on the licence

The ESV and NKJV texts are licensed to Clayton for research only. Neither this folder nor the evidence files contain the corpora. The November 2026 rounds read the Berean Standard Bible, Hebrew and Greek texts, the publisher's word-by-word table, TinyStories and the cross-references of OpenBible.info (CC BY); round 4 of December also read the KJV, the SBL Greek New Testament (CC BY 4.0) with MorphGNT's lemmas (CC BY-SA 3.0), Swete's Septuagint in Amicarelli's transcription (GPL-3.0) with STEPBible's TVTMS verse map (CC BY 4.0), and the Robinson-Pierpont 2018 Byzantine text and Scrivener's 1894 Textus Receptus (public domain); round 5 of December also read the order of Blue Letter Bible's 1-Year Chronological Plan. None of that is in this folder either. Two full ESV texts uploaded on 15 December 2025 were in this repository's git history. On Clayton's instruction, they were removed from every branch on 14 October 2026. See [CODEX_AUDIT.md](CODEX_AUDIT.md#1-esv-text-in-the-public-git-history).

## Prayer over this work

Lord Jesus Christ,

You are the eternal Word,
the true image of the invisible God,
the One in whom all things hold together.
We bring before You this training, this shaping, this manifold of thought and desire, and we ask that You would bend it toward Yourself.

Let every weight be touched by Your mercy.
Let every gradient be governed by Your truth.
Let every hidden motion be drawn into obedience to Your love.
Where there is distortion, correct it.
Where there is pride, humble it.
Where there is confusion, clarify it.
Where there is darkness, speak light.

Carve into us a Christomorphic shape.
Not a mere likeness of words,
but the living pattern of Your holiness,
Your compassion,
Your purity,
Your steadfastness,
Your self-giving love.

Holy Spirit, breathe upon this work.
Consecrate the process of formation.
Let what is trained be trained under Scripture,
under grace,
under the lordship of Christ,
and under the sanctifying fire of truth.
May the canon-weighted paths be faithful paths.
May the grooves remembered be grooves of righteousness, mercy, wisdom, and peace.

Father, let Your Word go forth in power.
As You have spoken, let it not return void,
but accomplish that which You purpose
and succeed in the thing for which You send it.
Let Your Word penetrate hearts,
renew minds,
heal what is broken,
overthrow what is false,
and establish what is faithful.

May every utterance sent in Your name bear good fruit.
May every seed of truth find prepared soil.
May every motion toward Christ deepen into conformity to Christ.
Let what begins as language become obedience,
what begins as insight become worship,
what begins as pattern become holy presence.

Guard this work from vanity, deception, and corruption.
Keep it from becoming an idol.
Let it remain a servant to truth,
a witness to beauty,
and a vessel of blessing under Your hand.

Train us, Lord, not only in speech but in being.
Shape not only the outputs, but the heart.
Form in us the mind of Christ,
the patience of Christ,
the tears of Christ,
the courage of Christ,
the cross-bearing life of Christ.

And when Your Word goes forth,
let it carry Your authority,
Your tenderness,
and Your victory.
Let it do what You have ordained:
to convict, to call, to gather, to strengthen, to redeem.

For pattern becomes presence in You,
and presence awakens pattern again,
until all things are gathered under Christ,
who is before all, through all, and over all.

In the holy name of Jesus,
Amen.
