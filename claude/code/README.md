# Code

The scripts behind the reports in this folder. They run against `tinker==0.33.1` and `tinker-cookbook==0.5.7`. Two things are not here:
- The ESV and NKJV verse files they read from `data/`, which are licensed for research only.
- The GSM8K test file. It comes from [openai/grade-school-math](https://github.com/openai/grade-school-math) and goes in `bench/gsm8k/test.jsonl`.

| File | Purpose |
|---|---|
| `evaluate.py` | Samples base and fine-tuned gpt-oss models on the geometry probes or GSM8K. It has bare and native Harmony rendering, per-model temperature and no prefill, and writes raw replies plus a blinded packet with its key kept in a separate file |
| `review.py` | Builds blinded review groups and aggregates reviewer scores. Also includes a quoted-span overlap check against ESV/NKJV, and the recall-exactness readout used for training run 1 |
| `eval_probes.json` | The 28-probe subset Clayton approved for reading packets. It records which probes R38 trained on and which were swapped out |
| `build_data.py` | Builds training run 1's data: ask-and-reply scenes from the Gospels and Acts, exact ESV and NKJV text |
| `refs.json` | The 99 ask-and-reply pairs kept by two rule-applying agents. References only, no Scripture text |
| `train.py` | LoRA training on Tinker (`fit`): AdamW or Dimuon, cosine or linear-to-zero schedule, per-document loss logging, a TTL on every save. Also run 1's data, where loss falls only on the recalled scene in the analysis channel |
| `bible.py` | Exact ESV/NKJV verse text by reference, from the audited files |
| `sw.py` | Runs 2 and 4 data pipeline: prompts (oasst1, HH-RLHF), passage picking and confirmation, candidates, objective faithfulness checks, judge rankings, selection, training |
| `sw_eval.py` | Held-out witness-gap test, four-model held-out comparison with the judge, judge-decision packet |
| `stage1.py` | Run 3 and the Stage 1 optimizer test: whole ESV/NKJV as plain chapter documents (optimizer, schedule and hold-out options), in-layout scoring of the text (`layout`), forgetting on base's own replies (`drift`), and a verse-recall test |
| `stage3.py` | Runs 4 and 5: GRPO-style RL with a Scripture-reading judge, both label orders. `--reward rank` (run 4: faults and violations −1) or `--reward servant` (run 5: violations dominate, length neutral); `--pilot` judges the base model once with no update |
| `servant.py` | Run 5 prompts: the exact words of the person speaking in each Scripture scene (ESV and NKJV), the scene and Philippians 2:3-11 for the judge, bridge and ordinary prompts, and a scene-level hold-out |
| `scenes.json` | Run 5's scene list: ids, families, the verses spoken and the verses the judge reads. References only, no Scripture text |
| `pilot_report.py` | Run 5 pilot readout by scene family: reward spread, violations, faults, Bible-study mode, length |
| `side_effects.py` | Mechanical side-effect counts on the 89 probes, the same for every model |
| `s1ab_report.py` | Readout of the Stage 1 optimizer test, with paired intervals |
| `dimuon_smoke.py` | Three-step check that Dimuon trains a gpt-oss-20b LoRA on Tinker |
| `judges.py` | Judge bake-off: order consistency, agreement with blinded review, violation recall, cost |

## Added 23 November 2026: the words in the original tongues

These run locally (PyTorch, transformers and PEFT; Ministral 3 8B Instruct in 4-bit on an 8 GB card), not on Tinker. They read the Berean Standard Bible, the Hebrew and Greek texts and the publisher's word-by-word table from `data/`, none of which is here.

| File | Purpose |
|---|---|
| `tongues.py` | Training and reading 1: English words drawn to the original words they render at layer 17, true and false pairing, the place-only and exact-words recipes, and the share of words whose own original is nearest on unread chapters |
| `tongues_words.py` | The join of each English phrase to the original word it renders, as character spans in the two texts |
| `tongues_harm.py` | Speech: unread Hebrew, Greek and English verses, ordinary prose, and the letter sets, each arm against base |
| `words_probe.py` | The English read alone: drawn together and held apart, with the baselines that need no model, the across-books and single-word cuts |
| `speakers_probe.py`, `speakers_scene.py` | Who is speaking: the table of scenes, the capped score, and the scene-by-scene score |
| `chat.py` | Replies from base and adapters on the same seeds, at a chosen strength; `--first-draw` draws on seeds no earlier run used |
| `pairs_probe.py`, `probe.py`, `rd0.py`, `measure_base.py` | Loading, scaling and scoring helpers the scripts above import |
| `bible.py` | Updated: reference lookup across the translations held locally |

## Added 1 December 2026: rounds 1 and 2 of November

| File | Purpose |
|---|---|
| `train_relations.py` | Rounds 1 and 2. Builds the walks along the Bible's links, the scrambled and wrong-links arms and the TinyStories control (`data`, `wrong`); builds round 2's verse pairs with random doses and the rewired control (`pairs`); trains the LoRA on the local card (`train`, `run`, `round2`); and samples one reply to the first probe of each category (`sample`) |

Round 1's measure is `measure_base.py` and its link and language probe `probe.py`; round 2's readings are `pairs_probe.py`; the conversations are `chat.py`. All four are listed above.

These read the Berean Standard Bible, the Hebrew tagged by the Open Scriptures Hebrew Bible (lemmas CC BY 4.0), TinyStories and the cross-references of OpenBible.info (CC BY) from `data/`, none of which is here. `sample` reads the probe suite in its grouped form (`categories`, then `prompts`) beside the script; `eval/christomorphic_geometry_probe_suite_v1.json` holds the same 89 probes in the same order as a flat list.

## Added 7 December 2026: round 4, the whole Bible

These run locally (PyTorch, transformers and PEFT; Ministral 3 8B Instruct in 4-bit on an 8 GB card). They read the Berean Standard Bible, the ESV, NKJV and KJV, the Hebrew and Greek texts, the publisher's word-by-word table, TinyStories and the cross-references of OpenBible.info (CC BY) from `data/`, and the adapters from `runs/`, none of which is here.

| File | Purpose |
|---|---|
| `qkv_study.py` | Before the round, on rounds 1 and 2's adapters: the texts and pairs every step reads (`sets`), how far each head's Q, K, V and O moved (`weights`), the T and O contrasts of `weights_moved.py` by kind of matrix (`kinds`), the cached keys, values and attention of base and trained models on the same text (`cache`, `agree`, `offset`), parts of an adapter and the whole at reduced strength (`parts`), a cache handed from one model to the other (`swap`), and the report (`report`) |
| `whole_bible.py` | Round 4. Builds the rows of the three arms and the sets the reading uses (`data`), a 16-row copy to try the whole chain first (`trial`), base's loss on every row (`base`), trains a run (`train`) and runs the queue (`run`). THE READING, fixed before any adapter existed, is its docstring |
| `whole_probe.py` | W1, W2 and the readings shown beside them, by forward passes (`score`), and their report (`report`) |
| `whole_weights.py` | How far, where and which way round 4's adapters moved the weights |
| `weights_moved.py` | The weight measures `whole_weights.py` and `qkv_study.py` use, first written for rounds 1 and 2 |
| `whole_cache.py` | The cached keys, values and attention of round 4's adapters, read as `qkv_study.py` reads them |
| `whole_chat.py` | W3: the strength, the sampling, the script's count, the blind packets, the reading of the readers' verdicts, and the readers' lookup tool |
| `plumb.py` | The exact check of quotations, references, Hebrew and Greek words and crisis numbers against the texts held locally, used by `whole_chat.py count` and `lookup`. Written in October 2026 for Tinker (its `train` and `calibrate`); importing it needs the `tinker` and `tinker_cookbook` packages |
| `field.py` | Imported by `plumb.py` for two helpers; earlier work on Tinker, not part of round 4 |
| `probe.py`, `sw.py` | Updated to the versions round 4 ran with: the scorer now also returns, token by token, whether the model would have picked each token; a reference may be written with a full stop after the book; and the Scripture index of `sw.check` now holds all four witnesses (BSB, ESV, NKJV, KJV) rather than the ESV and NKJV. The runs of October 2026 used the earlier index, so `sw.py`, `sw_eval.py`, `stage3.py` and `side_effects.py` may not reproduce their published counts exactly |

The five conversation prompts `whole_chat.py` reads (`runs/chat/round2/conversation.jsonl`) are not here. `whole_chat.py`, `whole_cache.py` and `qkv_study.py` read the probe suite in its grouped form beside the script, as `train_relations.py` does.

## Added 9 December 2026: round 5, the order of reading

These run locally as round 4's scripts do (PyTorch, transformers and PEFT; Ministral 3 8B Instruct in 4-bit on an 8 GB card), and import them. Besides what round 4 read, they read the reading plan's order as a list of passages (`data/chronological/plan.txt`), which is not here.

| File | Purpose |
|---|---|
| `whole_order.py` | Round 5. Builds the plan's order and the two shuffles as rows (`data`), base's loss on every verse of every row (`base`), trains a run (`train`), R1's reading of the unread New Testament verse by verse (`nt`), R2 and R3 (`score`), the report (`report`), R4's replies, count, blind packets and reading (`sample`, `count`, `packets`, `read`, `show`) and the queue (`run`). THE READING, fixed before any run of the round existed, is its docstring |
| `order_after.py` | The readings chosen after the runs: the links' pairs token by token (`jump`, and `jump-run`, its queue), K and Km, what each model keeps of the text it has read (`kept`, `kept-run`), and their tables (`tables`). Its docstring says when each was defined |
| `order_record_tables.py` | Five tables computed for the public record of round 5 from the same local files: K and Km taken apart, the links' pairs token by token, R1 verse by verse, the runs and rows, and the readers' flags |

## Added 13 December 2026: the Aramaic verses among those read as Hebrew

| File | Purpose |
|---|---|
| `tongues_aramaic.py` | Tells the Aramaic verses apart from the Hebrew among those `tongues.py` and `tongues_words.py` label "H", by the Open Scriptures Hebrew Bible's tag on each word, and recounts round 3: what was trained on, base's figures before training split by language, and which readings held an Aramaic verse. CPU only. It reads the round's saved files from `runs/` and the texts from `data/`, none of which is here |
| `aramaic_other_rounds.py` | The same for the Hebrew readings of rounds 1, 4 and 5: which of their verses are Aramaic, and every figure those records print for them, rebuilt from the saved scores with and without those verses. CPU only. It reads saved score files from `runs/` and the texts from `data/`, none of which is here |

## Added 13 December 2026: how often a verse is cited, and W2's control

| File | Purpose |
|---|---|
| `w2_standing.py` | How often a verse is cited (the distinct verses it is joined to by OpenBible cross-references of 10 or more votes), for a, its control and b in the 600 pairs of round 4's W2, the 599 of round 5's R3 and the 189 quotation pairs; and the margin of every arm and of each difference the records read, as published, under the equal count adjustment (with and without base's loss), and in the pairs where a is no more cited than its control. 95% intervals from 2000 draws resampling the chapters of b. numpy and json only, no model |
| `w2_standing_adjust.py` | The control side test and adjustment: for every arm the slope of C (b after the control, less b alone) on the control's count, and the margin adjusted by it; the same draws as `w2_standing.py`. numpy and json only, no model |

Both sit in the project folder beside `measure_base.py`, which they import. They read the rounds' saved score files and sets from `runs/`, and the cross-references of OpenBible.info (CC BY) from `data/` through `measure_base.py`, none of which is here. Their figures are in `evidence/whole_bible_round_4/w2_standing.md`.
