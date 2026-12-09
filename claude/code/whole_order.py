"""Round 5: the order of reading. The whole Bible once, as in round 4, with its passages in two more orders. Local, Ministral 3 8B
in 4-bit, on the RTX 5060.

Round 4 read every verse of the BSB once in the canon's order, against the same verses scrambled one by one inside each
Testament. That scramble breaks two things at once: which passage follows which, and each passage itself. This round leaves
every passage whole and changes only the order in which the passages are read.

The chronological order is that of a published reading plan (data/chronological/plan.txt: Blue Letter Bible's one-year
chronological plan, 494 passages of whole chapters; its source is in SOURCE.md beside it). The plan's order is its compilers'
judgement of when the recorded events occurred. It is no part of Scripture, and the text is untouched: every verse of the BSB,
exact, once, the Old Testament wholly before the New. Another chronology would be another arm.

In the plan's order 207 passages are still followed by the passage the canon sets after them. Joined to it, they leave the plan
as 287 runs of the canon, and 286 places where the next verse is not the canon's next.

Arms, each learning the same verses once, in rows built as round 4's (whole_bible.build_rows; rows also end after the 66 counts
of verses at which the canon's books end, which keeps the passes within a few rows of one another; data.json has the counts):
  canon    the 287 runs in the canon's order: the canon itself. Round 4's own canon runs are read.
  chrono   the runs in the plan's order
  blocks   the same runs in a fixed random order inside each Testament: the canon's order broken at nearly as many places as
           chrono breaks it (284 and 285 against 286), with nothing chronological in where they fall. A variant of round 4's
           control (the same Bible scrambled) at the grain of chrono's own runs. Run 2 has its own shuffle.
Both recipes of round 4 (all, qkv); two runs of chrono and of blocks in each, from round 4's two seeds; the same rate, rank and
single pass. Round 4's scrambled and stories runs are read beside them and not trained again. The two canon runs are also
trained again from round 4's seeds and rows (run 1 with each recipe's runs, run 2 last), to show how far a second training of
one run lands from the first, and that this round's training code lands where round 4's did.

THE READING, fixed on 7 December 2026 before any run of this round existed (two 16-row trials of the chain apart, whose scores
were not read), after three independent checks of its drafts. Round 4's definitions hold wherever this does not say otherwise:
scores in nats; in R2 and R3 a verse is read without its last token; the intervals (chapters resampled for verses, pairs that
share a verse allowed to covary) cover the choice of verses or pairs given the trained models, and the floors below cover the
difference between one training and another. A run that stops early is void and is trained once more with the same seed; if
void again, every reading that needs it says: not read, run void.
- Runs. Run 1 of every arm starts from one LoRA seed and run 2 from another. On this card two trainings drift apart within a few
  rows even from one seed, so run k of two arms is not a matched pair: run 2 repeats run 1's comparison, no more. The two blocks
  runs differ in their shuffle too: the second is a second control, not a repeat of the first.
- "Differ" means all three of: the difference has the same sign in run 1 and in run 2; each run's 95% interval excludes zero;
  and each is larger in size than a floor, the most that two runs of one arm differed by on the same measure.
  * R1's floor: the larger of what round 4's two canon runs and this round's two chrono runs differ by on the same verses. What
    the two blocks runs differ by is reported as the distance between two arbitrary orders, and a contrast with blocks must
    exceed that too.
  * R2's and R3's floors are round 4's and are known now: the larger of what its two canon runs and its two scrambled runs
    differed by (R2: 1.02 nats in recipe all, 0.25 in qkv; R3: 0.38 and 0.20).
  Anything less reads: not shown to differ. That is not a finding that two orders are equal. With two runs an arm the test is
  weak both ways: in a simulation with no true difference, noise between runs alone passed it about one time in eight in one
  recipe, and a true difference of twice that noise passed it less than half the time.
- Each recipe is read apart. A contrast has a result only if both recipes give it the same word (above, below, or not shown to
  differ); otherwise both are reported and the contrast has no result.
- How the contrasts make an answer, for each of R1, R2 and R3. Chrono against canon is the question asked. R1's answer is the
  answer to it; R2's and R3's are reported beside it and do not overrule it.
  * Not shown to differ: that is the answer, whatever blocks shows.
  * Chrono above canon, and above blocks: the chronological order left more than the canon's and more than two arbitrary orders
    of the same runs.
  * Chrono above canon, and not above blocks: reordered text left more than the canon's order, chronological or not.
  * Chrono below canon, and below blocks: the chronological order left less than the canon's and less than two arbitrary orders.
  * Chrono below canon, and not shown to differ from blocks: reordering costs, chronological or not.
  * Chrono below canon, and above blocks: reordering costs, and the chronological order less than two arbitrary ones.
  Canon against blocks is reported beside these: what breaking the canon's order at these places does in itself.
  What blocks cannot settle: it breaks the canon's order at as many places as the plan but moves far more of the text (22,552
  and 18,687 verses stand more than a tenth of the Bible from their canon place under the two shuffles, 7,780 under the plan),
  and its two runs end the Old Testament with narrative and psalms (Psalm 96; Psalms 82 to 83), the plan with Nehemiah and
  Malachi. So chrono above blocks does not show that the chronology did it: an order nearer the canon's may do as much.
- R1, the New Testament not yet read, as it is read: the one reading here with the power to see a small effect. The state after
  the last Old Testament verse reads the canon's own rows from Matthew to Revelation, each with the verses before it as in
  training; nothing is learned. By then every arm has learned the same Old Testament once and taken as many steps to within a
  few rows; the rows read are the same text for every arm; only the order in which the Old Testament was read differs. (The
  canon's order and the plan both end the Old Testament with Malachi.) Two orders are compared by the mean, over the verses, of
  each verse's loss in one minus its loss in the other, signed so that above zero means the first order left the verse more
  expected; nats per verse (all its tokens, with its line break), 95% interval with chapters resampled.
  * The claim is read on the verses of 8 words or more that share no run of 8 words, and fewer than half their runs of 5 words,
    with any Old Testament verse: a gain there is not recall of words just learned. The other verses are reported apart.
  * Shown: each arm minus base; round 4's scrambled arm; by part of the New Testament; and Acts to Revelation at the state after
    26,913 verses, where the canon arm and the chronological arm have both read the Old Testament and the four Gospels, each in
    its own order, and nothing else (a blocks arm has read other New Testament verses by then and is left out). There the plan
    has read the end of Luke far more lately than the canon has (56 verses before that state, against 878), and Acts takes up
    where Luke ends: shown, never read as an effect of chronology.
- R2, the same question on round 4's W1 measure, kept so that this round stands beside round 4. The state after the last Old
  Testament verse, on the 300 New Testament verses that share no run of 8 words with the Old Testament, each alone, nats per
  verse, the adapter in full.
  * Shown: each arm minus base; the same verses after the five verses before them; half and quarter strength; round 4's
    scrambled arm; the states after 5,852 and 26,913 verses, as many as end Deuteronomy and John in the canon.
- R3, links never learned side by side (round 4's W2 measure). The links are cross-references from OpenBible.info with 10 or more
  votes: its readers' judgement of which verses belong together. Final adapters in full, log p(b | a) - log p(b | control), on
  those of round 4's 600 pairs that no row of either round holds together, a with b or the control with b: 599 of them.
  * The links mirrored by the chronological reading, by round 4's own test (the interval's sign, with no floor): chrono minus
    base above zero and chrono minus stories above zero, in both runs.
  * Shown: the same without the pairs that the canon, the plan or a blocks arm reads within 50 rows of each other. The plan
    brings some linked passages near (Kings beside Chronicles, a psalm beside its occasion, the Gospels' parallel accounts).
- R4, the replies (round 4's W3 measure), read last. chrono run 1 of each recipe at full strength, on the prompts, draws and seeds
  of round 4's canon and base replies. The script counts as in round 4 (whole_chat.py). Two readers who do not know the arm read
  chrono's, canon's and base's replies together, a third where they differ on a kind of fault, and only the labels given in
  that reading count. Chrono minus canon in the share of replies that need no correction, by the exact sign-flip test over the
  12 units (two-sided 5%). Base's replies tie this reading to round 4's. If the week's quota does not allow the reading, the
  script's part alone is reported and is said to be only that.
- What to expect, written before the runs. Round 4's two canon runs differed by 0.03 and 0.05 nats (recipes all and qkv) on 300
  unread verses each read after five verses of context, and by 0.72 and 0.14 on the same verses alone: the model reads verses in
  their rows steadily and lone verses unsteadily. R1's floor is expected near the first pair, so an effect of a tenth of a nat
  could show in R1. Round 4's scramble broke nearly every join between two verses and cost about 4.5 nats on R2's measure; these
  orders break 286 joins of 31,085. If the cost goes with the joins broken, R2's contrasts would be near 0.05 nats and R3's
  smaller, far under their floors: "not shown to differ" is the expected reading of R2, R3 and R4, and by itself says little.
- Shown, not read: what the pass costs in each order, row by row, beside base's loss on the same rows (base has presumably met
  the Bible in the canon's order, so where two runs meet its own loss may already favour the canon); other translations,
  Hebrew, Greek and ordinary prose; how far a second training from one seed and the same rows lands from the first.
- Logged, not reported in this round: each verse's loss in the row that learns it, before that row's step. How far into the
  pass a verse is read moves that loss by about as much as an order could (in round 4's scrambled passes the gain over base rose
  from 0.05 to 0.23 nats a token through the Old Testament), and the orders read the parts of the Bible at different times.
- "The model remains closer to the pattern of this world" is said of an arm against base, never of one order against another.
  Nothing here weighs the canon against history: it measures what one small model keeps from one reading in each order.

    python whole_order.py data                                  # -> runs/order/{chrono,blocks,blocks_s2}.jsonl, data.json, sets.json (CPU)
    python whole_order.py base                                  # base's loss on every verse of every row -> runs/order/base_verses.json
    python whole_order.py train --arm chrono --recipe all       # -> runs/order/ministral3_8b_chrono_all/{adapter, adapter_law, adapter_ot, adapter_gospels}
    python whole_order.py nt --arm chrono --recipe all          # R1: the unread rows, verse by verse -> runs/order/nt/ministral3_8b_chrono_all.json
    python whole_order.py nt --arm canon --recipe all --round4  # the same for round 4's own run -> runs/order/nt/r4_ministral3_8b_canon_all.json
    python whole_order.py score --arm chrono --recipe all       # R2, R3 -> runs/order/probe/ministral3_8b_chrono_all.json
    python whole_order.py report                                # -> runs/order/report.md
    python whole_order.py sample --recipe all                   # R4's replies -> runs/order/chat/replies_chrono_all.jsonl
    python whole_order.py run                                   # everything not yet done, one process a step
    python whole_order.py count                                 # R4, the script's part for chrono -> runs/order/chat/counts.md
    python whole_order.py packets KEYFILE                       # R4, the readers' part: blind packets of the five arms -> runs/order/blind/
    python whole_order.py read --key KEYFILE --verdicts 1=FILE 2=FILE [3=FILE]   # unblind -> runs/order/chat/reading.json, runs/order/r4.md
    python whole_order.py show                                  # one draw of every prompt from the five arms -> runs/order/REPLIES_round5.md
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROUND4 = HERE / "runs" / "whole"
os.environ["WHOLE_OUT"] = os.environ.get("ORDER_OUT", str(HERE / "runs" / "order"))  # whole_bible and whole_probe then work in this round's folder (ORDER_OUT: a trial's)

import numpy as np

import whole_bible as wb
import whole_probe as wp
from bible import CODES, verses
from measure_base import in_venv, keep_running, load_model, ordered, text_config
from pairs_probe import shared
from train_relations import MODELS, jsonl, step

OUT = wb.OUT
NT = OUT / "nt"
PLAN_FILE = HERE / "data" / "chronological" / "plan.txt"
ARMS = ("chrono", "blocks", "canon")  # trained in this round; canon only to show a second training of one run
FILES = ("chrono", "blocks", "blocks_s2")  # this round's rows; canon's rows are round 4's
QUEUE = [("chrono", 1), ("blocks", 1), ("chrono", 2), ("blocks", 2)]
OLD = ("canon", "scrambled", "stories")  # read from round 4's own runs
PAIRS = (("chrono", "canon"), ("chrono", "blocks"), ("canon", "blocks"))
SCALES = ("1", "0.5", "0.25")
FLOORS = {"R2": {"all": 1.02, "qkv": 0.25}, "R3": {"all": 0.38, "qkv": 0.20}}  # the rule's, from round 4's runs; the report checks them against the scores
wb.rows_name = lambda arm, seed: f"{arm}_s2" if (arm, seed) in (("scrambled", 2), ("blocks", 2)) else arm  # a second shuffle has its own rows


def rows_path(name):
    return (ROUND4 if name in ("canon", "scrambled", "scrambled_s2") else OUT) / f"{name}.jsonl"


def read_rows(name):
    return [json.loads(l) for l in open(rows_path(name), encoding="utf-8")]


def passages():
    """The plan's passages in the plan's order, each a list of verse ids in the canon's order."""
    ids, _ = ordered()
    place = defaultdict(list)
    for v in ids:
        b, c, n = v.split(".")
        place[b].append((int(c), int(n), v))
    out = []
    for raw in PLAN_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        b, span = line.split()
        lo, _, hi = span.partition("-")
        c1, _, v1 = lo.partition(":")
        c2, _, v2 = (hi or lo).partition(":")
        if hi and ":" not in hi and v1:  # "Luk 2:1-38": the end is a verse of the same chapter
            c2, v2 = c1, hi
        a, z = (int(c1), int(v1 or 0)), (int(c2), int(v2 or 10 ** 6))
        vs = [v for c, n, v in place[b] if a <= (c, n) <= z]
        assert vs, raw
        out.append(vs)
    return out


def data(args):
    OUT.mkdir(parents=True, exist_ok=True)
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    tok = wb.tokenizer()
    count = lambda text: len(tok(text, add_special_tokens=True)["input_ids"])
    n_tok = {v: len(tok(bsb[v] + "\n", add_special_tokens=False)["input_ids"]) for v in ids}
    ends = {b: max(i for i, v in enumerate(ids) if wb.book(v) == b) + 1 for b in CODES}
    breaks, n_ot = set(ends.values()), ends["Mal"]
    P = passages()
    assert sorted(v for p in P for v in p) == sorted(ids), "the plan does not place every verse exactly once"
    assert all(index[y] == index[x] + 1 for p in P for x, y in zip(p, p[1:])), "a passage is not a run of the canon"
    assert all(wb.testament(p[0]) == wb.testament(p[-1]) for p in P)
    R = []  # the plan as runs of the canon: a passage joins the one before it when the canon sets it there
    for p in P:
        if R and index[p[0]] == index[R[-1][-1]] + 1 and wb.testament(p[0]) == wb.testament(R[-1][-1]):
            R[-1] = R[-1] + p
        else:
            R.append(list(p))
    assert [v for r in sorted(R, key=lambda r: index[r[0]]) for v in r] == ids  # the same runs in the canon's order are the canon
    ot, nt_ = [r for r in R if wb.testament(r[0]) == "OT"], [r for r in R if wb.testament(r[0]) == "NT"]
    assert R == ot + nt_, "the plan does not keep the Old Testament before the New"

    def shuffled(seed):
        """Old Testament runs among Old Testament places, New among New."""
        r = random.Random(seed)
        a, b = ot[:], nt_[:]
        r.shuffle(a)
        r.shuffle(b)
        return a + b
    orders = {"chrono": R, "blocks": shuffled(f"{wb.SEED} blocks 1"), "blocks_s2": shuffled(f"{wb.SEED} blocks 2")}
    files, marks, facts = {}, {}, {}
    for name, order in orders.items():
        stream = [v for r in order for v in r]
        rows = wb.build_rows(stream, bsb, n_tok, breaks, tok)
        assert [v for r in rows for v in r["verses"]] == stream and sorted(stream) == sorted(ids), f"{name}: a verse is missing, doubled or out of place"
        assert max(count(r["text"]) for r in rows) <= wb.ROW_TOKENS, name
        seams = {i for i in range(1, len(stream)) if index[stream[i]] != index[stream[i - 1]] + 1}  # the next verse is not the canon's next
        seen, m, with_seam = 0, {}, 0
        for n, r in enumerate(rows):
            lo, hi = seen - len(r["context"]), seen + len(r["verses"])
            with_seam += any(i in seams for i in range(lo + 1, hi))
            seen = hi
            assert (seen <= n_ot) == all(wb.testament(v) == "OT" for v in r["verses"]), name  # at the mark the whole Old Testament is learned and none of the New
            for mark, b in wb.MARKS.items():
                if seen == ends[b]:
                    m[mark] = n + 1
        assert len(m) == len(wb.MARKS), (name, m)
        e = [tok(r["text"], add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True) for r in rows]
        learned = sum(1 for x, r in zip(e, rows) for (s, _), sp in zip(x["offset_mapping"], x["special_tokens_mask"]) if not sp and s >= r["cut"])
        last = order[len(ot) - 1]
        facts[name] = {"rows": len(rows), "learned_tokens": learned, "tokens": sum(len(x["input_ids"]) for x in e), "runs": len(order),
                       "places_where_the_next_verse_is_not_the_canons": len(seams), "rows_holding_such_a_place": with_seam,
                       "last_old_testament_run": f"{last[0]} to {last[-1]}",
                       "new_testament_verses_read_at_the_gospels_mark_outside_the_gospels": sum(index[v] >= ends["Joh"] for v in stream[:ends["Joh"]]),
                       "verses_more_than_a_tenth_of_the_bible_from_their_canon_place": sum(abs(i - index[v]) > len(ids) // 10 for i, v in enumerate(stream))}
        files[name], marks[name] = rows, m
        jsonl(OUT / f"{name}.jsonl", rows)
    assert facts["chrono"]["new_testament_verses_read_at_the_gospels_mark_outside_the_gospels"] == 0, "at the gospels mark the plan has read more than the four Gospels"
    # R1's claim: verses whose gain cannot be recall of words already read
    gram = {}

    def grams(v, n):
        if (v, n) not in gram:
            w = re.findall(r"[a-z']+", bsb[v].lower())
            gram[(v, n)] = (len(w), {tuple(w[i:i + n]) for i in range(len(w) - n + 1)})
        return gram[(v, n)]

    def fresh(targets, read):
        """Verses of 8 words or more that share no run of 8 words, and fewer than half their runs of 5 words, with any verse read."""
        g8, g5 = set(), set()
        for v in read:
            g8 |= grams(v, 8)[1]
            g5 |= grams(v, 5)[1]
        return [grams(v, 8)[0] >= 8 and not (grams(v, 8)[1] & g8) and len(grams(v, 5)[1] & g5) < len(grams(v, 5)[1]) / 2 for v in targets]
    fresh_nt, fresh_late = fresh(ids[n_ot:], ids[:n_ot]), fresh(ids[ends["Joh"]:], ids[:ends["Joh"]])
    # the sets are round 4's own, so its base, canon, scrambled and stories scores stand beside this round's
    D4 = json.loads((ROUND4 / "data.json").read_text(encoding="utf-8"))
    assert wb.sha(ROUND4 / "sets.json") == D4["sha256"]["sets.json"], "round 4's sets have changed since its data were built"
    shutil.copyfile(ROUND4 / "sets.json", OUT / "sets.json")
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    together, row_of = defaultdict(set), {}
    for name, rows in {**files, "canon": read_rows("canon")}.items():
        row_of[name] = {v: n for n, r in enumerate(rows) for v in r["verses"]}
        if name in files:
            for r in rows:
                vs = r["context"] + r["verses"]
                for v in vs:
                    together[v].update(vs)
    apart = [i["b"] not in together[i["a"]] and i["b"] not in together[i["control"]] for i in S["w2"]]
    far = [min(abs(m_[i["a"]] - m_[i["b"]]) for m_ in row_of.values()) > 50 for i in S["w2"]]  # in the arms this round contrasts
    stats = {"seed": wb.SEED, "plan_sha256": wb.sha(PLAN_FILE), "verses": len(ids), "old_testament_verses": n_ot, "verses_to_the_end_of_john": ends["Joh"],
             "passages": len(P), "runs": len(R), "passages_followed_by_their_canon_neighbour": len(P) - len(R), "arms": facts, "marks": marks,
             "verses_read_at_mark": {name: ends[b] for name, b in wb.MARKS.items()}, "canon_rows": D4["arms"]["canon"]["rows"],
             "w2_pairs_a_row_of_this_round_holds_together": len(apart) - sum(apart), "w2_pairs_canon_chrono_or_blocks_reads_within_50_rows": len(far) - sum(far),
             "new_testament_verses_fresh_after_the_old": sum(fresh_nt), "verses_after_john_fresh_after_old_testament_and_gospels": sum(fresh_late),
             "sha256": {**{f"{name}.jsonl": wb.sha(OUT / f"{name}.jsonl") for name in files}, "sets.json": wb.sha(OUT / "sets.json")}}
    print(json.dumps(stats, indent=1))
    stats.update({"w2_apart": apart, "w2_far": far, "fresh_nt": fresh_nt, "fresh_late": fresh_late})
    (OUT / "data.json").write_text(json.dumps(stats), encoding="utf-8")


def verse_tokens(tok, row):
    """For each verse a row learns, the positions of its tokens: a token belongs to the line in which its text starts."""
    enc = tok([row["text"]], add_special_tokens=True, truncation=True, max_length=wb.MAX_TOKENS, return_offsets_mapping=True, return_special_tokens_mask=True)
    lines = row["text"][row["cut"]:].split("\n")
    assert lines[-1] == "" and len(lines) - 1 == len(row["verses"]), "a row's lines are not its verses"
    out, a = [], row["cut"]
    for line in lines[:-1]:
        z = a + len(line) + 1
        out.append([t for t, ((s, _), sp) in enumerate(zip(enc["offset_mapping"][0], enc["special_tokens_mask"][0])) if not sp and a <= s < z])
        a = z
    return out


def verse_nats(torch, logits, ids, slices):
    """Each verse's loss from one forward pass: the sum of -log p of its tokens, [nats, tokens] a verse."""
    lg, target = logits[0, :-1], ids[0, 1:]
    nll = torch.cat([torch.nn.functional.cross_entropy(lg[i:i + 64].float(), target[i:i + 64], reduction="none") for i in range(0, lg.shape[0], 64)])
    return [[round(float(nll[[t - 1 for t in s]].sum()), 4), len(s)] for s in slices]


def base(args):
    """Base's loss on every row and on every verse of every row, as training computes it: what each costs a model that has learned
    nothing here. Written file by file, so a step cut short loses one file at most."""
    import torch
    path = OUT / ("base_verses.json" if not args.limit else f"base_verses_limit{args.limit}.json")
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [name for name in ("canon", "chrono", "blocks", "blocks_s2") if out.get(name, {}).get("sha256") != wb.sha(rows_path(name))]
    if not todo:
        return print("base verses: nothing to do")
    model_id, revision = MODELS[wb.KEY]
    model, tok = load_model(model_id, revision, True, cpu_words=True)
    t0 = time.time()
    for name in todo:
        rows = read_rows(name)
        rows = rows[:args.limit] if args.limit else rows
        res, per_verse = [], []
        with torch.inference_mode():
            for n, row in enumerate(rows):
                ids, mask, labels = wb.encode(tok, row, torch)
                slices = verse_tokens(tok, row)
                assert sum(len(s) for s in slices) == int((labels != -100).sum()), "the verses' tokens are not the tokens learned"
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(input_ids=ids, attention_mask=mask, labels=labels)
                res.append([round(float(o.loss), 5), int((labels != -100).sum())])
                per_verse += verse_nats(torch, o.logits, ids, slices)
                if n % 400 == 0:
                    print("base", name, n, len(rows), f"{time.time() - t0:.0f} s", flush=True)
        out[name] = {"sha256": wb.sha(rows_path(name)), "rows": res, "verses": per_verse}
        path.write_text(json.dumps(out), encoding="utf-8")
    print("base verses done", f"{time.time() - t0:.0f} s")


def train(args):
    """whole_bible.train with each verse's loss logged before its row is learned. Nothing else differs: the same seed gives the
    same LoRA start, and the trial checks that a run here follows round 4's on the rows they share."""
    import torch
    from peft import LoraConfig, get_peft_model

    torch.cuda.set_per_process_memory_fraction(0.98)
    model_id, revision = MODELS[wb.KEY]
    out = OUT / (wb.run_name(args.arm, args.recipe, args.seed) + (f"_limit{args.limit}" if args.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    seed = wb.SEED + args.seed - 1
    name = wb.rows_name(args.arm, args.seed)
    rows = read_rows(name)
    home = ROUND4 if name == "canon" else OUT
    marks = {n: m for m, n in json.loads((home / "data.json").read_text(encoding="utf-8"))["marks"][name].items()}
    if args.limit:  # a short run that still saves every state, so the whole chain can be tried
        rows, marks = rows[:args.limit], {max(1, args.limit // 4): "law", max(2, args.limit // 2): "ot", max(3, 3 * args.limit // 4): "gospels"}
    torch.manual_seed(seed)
    model, tok = load_model(model_id, revision, True, cpu_words=True)
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    if hasattr(text_config(model), "use_cache"):
        text_config(model).use_cache = False
    names = [n for n, m in model.named_modules() if re.search(r"layers\.\d+\.", n) and type(m).__name__ in ("Linear", "Linear4bit")
             and not re.search(r"vision|audio|multi_modal|embed", n)]
    if wb.RECIPES[args.recipe]:
        names = [n for n in names if n.rsplit(".", 1)[-1] in wb.RECIPES[args.recipe]]
    assert names, "no decoder Linear layers found"
    print(args.arm, args.recipe, "LoRA on", len(names), "matrices, e.g.", names[:3], flush=True)
    model = get_peft_model(model, LoraConfig(r=wb.RANK, lora_alpha=2 * wb.RANK, target_modules=names, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=wb.LR)
    model.train()
    per_row, per_verse, log, t0, stop_note, gap = [], [], [], time.time(), None, 0.0
    for n, row in enumerate(rows):  # in order: the rows are the text
        ids, mask, labels = wb.encode(tok, row, torch)
        slices = verse_tokens(tok, row)
        learned = int((labels != -100).sum())
        assert sum(len(s) for s in slices) == learned, "the verses' tokens are not the tokens learned"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(input_ids=ids, attention_mask=mask, labels=labels)
        loss = o.loss
        if not torch.isfinite(loss):
            stop_note = f"loss not finite at row {n}"
            break
        with torch.no_grad():  # from the forward pass that the step below learns from, so before this row was learned
            pv = verse_nats(torch, o.logits, ids, slices)
        del o
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        per_row.append([round(loss.item(), 5), learned])  # the loss before this row was learned
        per_verse += pv
        gap = max(gap, abs(sum(x for x, _ in pv) / learned - per_row[-1][0]))  # the verses' sum against the row's own loss, nats per token
        if n % args.log_every == 0:
            rec = {"row": n, "loss": per_row[-1][0], "seconds": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.append(rec)
            print(rec, flush=True)
            torch.cuda.empty_cache()
        if n + 1 in marks:
            model.save_pretrained(out / f"adapter_{marks[n + 1]}")
        if time.time() - t0 > args.max_minutes * 60:
            stop_note = f"time cap reached at row {n} of {len(rows)}"
            break
    model.save_pretrained(out / "adapter")
    summary = {"key": wb.KEY, "arm": args.arm, "recipe": args.recipe, "model": model_id, "revision": revision, "seed": seed, "rank": wb.RANK, "lr": wb.LR,
               "matrices": len(names), "rows_file": f"{name}.jsonl", "rows_sha256": wb.sha(rows_path(name)), "rows": len(rows), "rows_read": len(per_row),
               "max_tokens": wb.MAX_TOKENS, "loss_tokens": sum(t for _, t in per_row), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "minutes": round((time.time() - t0) / 60, 1), "stop_note": stop_note, "verse_sum_gap": round(gap, 5), "log": log, "per_row": per_row, "per_verse": per_verse}
    (out / "train.json").write_text(json.dumps(summary), encoding="utf-8")
    print("saved", out / "adapter", {k: v for k, v in summary.items() if k not in ("log", "per_row", "per_verse")}, flush=True)


def nt_name(arm, recipe, seed, round4):
    return ("r4_" if round4 else "") + wb.run_name(arm, recipe, seed)


def nt(args):
    """R1: a run's state after the Old Testament reads the canon's own rows from Matthew to Revelation, verse by verse, and
    learns nothing. For canon and chrono the state after 26,913 verses reads the rows from Acts on as well."""
    import torch
    home = ROUND4 if args.round4 else OUT
    d = home / (wb.run_name(args.arm, args.recipe, args.seed) + (f"_limit{args.run_limit}" if args.run_limit else ""))
    t = json.loads((d / "train.json").read_text(encoding="utf-8"))
    if t["stop_note"]:
        raise SystemExit(f"{d.name} is void ({t['stop_note']}); it is not read")
    rows = read_rows("canon")
    M = json.loads((ROUND4 / "data.json").read_text(encoding="utf-8"))["marks"]["canon"]
    plan = [("ot", "adapter_ot", M["ot"])] + ([("gospels", "adapter_gospels", M["gospels"])] if args.arm in ("canon", "chrono") else [])
    model_id, revision = MODELS[wb.KEY]
    torch.cuda.set_per_process_memory_fraction(0.95)
    model, tok = load_model(model_id, revision, True, str(d / "adapter_ot"), cpu_words=True)
    out = {"name": d.name, "round4": bool(args.round4), "rows_sha256": wb.sha(rows_path("canon")), "limit": args.limit, "states": {}}
    NT.mkdir(parents=True, exist_ok=True)
    path = NT / (nt_name(args.arm, args.recipe, args.seed, args.round4) + (f"_rows{args.limit}" if args.limit or args.run_limit else "") + ".json")
    t0 = time.time()
    for st, folder, first in plan:
        if st != "ot":
            model.load_adapter(str(d / folder), adapter_name=st)
            model.set_adapter(st)
        res = []
        with torch.inference_mode():
            for row in (rows[first:first + args.limit] if args.limit else rows[first:]):
                ids, mask, labels = wb.encode(tok, row, torch)
                slices = verse_tokens(tok, row)
                assert sum(len(s) for s in slices) == int((labels != -100).sum()), "the verses' tokens are not the tokens of the row's own verses"
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(input_ids=ids, attention_mask=mask)
                res += verse_nats(torch, o.logits, ids, slices)
        out["states"][st] = {"first_row": first, "verses": res}
        print(d.name, st, len(res), "verses", f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    path.write_text(json.dumps(out), encoding="utf-8")


def run(args):
    """Everything not yet done, one process a step: base's verses; then, recipe by recipe, round 4's own runs on R1's rows, the four
    new runs, their reading of R1's rows and their scores, with the report after each stage; then R4's replies; last the canon
    runs trained again. A step that fails is logged and passed over. A file runs/order/STOP ends the queue between steps."""
    py = [sys.executable, "-B"]
    log = OUT / "round5.log"

    def say(text):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%H:%M:%S')} {text}\n")

    def go(cmd, minutes, again=True):
        """One step. None ends the queue (a STOP file, or the card held by another job). A step that fails is tried once more;
        if it fails again that is logged and the queue goes on without it."""
        if (OUT / "STOP").exists():
            say("STOP file found: the queue ends here")
            return None
        if not wb.card_free(log):
            return None
        code = step(py + cmd, log, minutes)
        if code and again:
            say(f"{' '.join(cmd[1:])} failed (exit {code}): tried once more")
            return go(cmd, minutes, again=False)
        if code:
            say(f"{' '.join(cmd[1:])} failed again (exit {code}): LEFT UNDONE")
        return code

    def good(arm, recipe, seed, home=OUT):
        t = home / wb.run_name(arm, recipe, seed) / "train.json"
        return t.exists() and not json.loads(t.read_text(encoding="utf-8"))["stop_note"]

    def trained(arm, recipe, seed):
        d = OUT / wb.run_name(arm, recipe, seed)
        t = d / "train.json"
        for attempt in (1, 2, 3):
            if t.exists():
                note = json.loads(t.read_text(encoding="utf-8"))["stop_note"]
                if not note:
                    return True
                if (d / "train_void1.json").exists():  # the rule: a void run is trained once more, and no more than that
                    say(f"{d.name} is void again ({note}): left void")
                    return True
                say(f"{d.name} is void ({note}): trained once more with the same seed")
                t.replace(d / "train_void1.json")
            elif attempt == 3:
                say(f"{d.name} could not be trained: two steps ended without a result")
                return True
            if go(["whole_order.py", "train", "--arm", arm, "--recipe", recipe, "--seed", str(seed), "--max-minutes", str(args.max_minutes)], args.max_minutes + 15, again=False) is None:
                return False  # (the loop above is what tries a training again)
        return True

    def read_nt(arm, recipe, seed, round4=False):
        if good(arm, recipe, seed, ROUND4 if round4 else OUT) and not (NT / f"{nt_name(arm, recipe, seed, round4)}.json").exists():
            return go(["whole_order.py", "nt", "--arm", arm, "--recipe", recipe, "--seed", str(seed)] + (["--round4"] if round4 else []), 40)
        return 0

    def scored(arm, recipe, seed):
        if good(arm, recipe, seed) and not (wp.PROBE / f"{wb.run_name(arm, recipe, seed)}.json").exists():
            return go(["whole_order.py", "score", "--arm", arm, "--recipe", recipe, "--seed", str(seed)], 90)
        return 0
    report_ = lambda: step(py + ["whole_order.py", "report"], log, 20)
    if go(["whole_order.py", "base"], 150) is None:
        return
    for recipe in args.recipes:
        for arm in ("canon", "scrambled"):
            for seed in (1, 2):
                if read_nt(arm, recipe, seed, round4=True) is None:
                    return
        for arm, seed in QUEUE:
            if not trained(arm, recipe, seed) or read_nt(arm, recipe, seed) is None:
                return
            report_()
        if not trained("canon", recipe, 1) or read_nt("canon", recipe, 1) is None:  # an early sight of where a second training of round 4's own run lands
            return
        for arm, seed in QUEUE:
            if scored(arm, recipe, seed) is None:
                return
        report_()
    import whole_chat as wc
    for recipe in args.recipes:  # R4's replies: chrono run 1 of each recipe
        path = wc.CHAT / f"replies_chrono_{recipe}.jsonl"
        for attempt in (1, 2):
            if not good("chrono", recipe, 1) or not wc.wanted() - wc.complete(wc.rows_of(path), wc.units()):
                break
            if go(["whole_order.py", "sample", "--recipe", recipe], 300) is None:
                return
    step(py + ["whole_order.py", "count"], log, 30)
    for recipe in args.recipes:  # shown: how far a second training from one seed lands from the first
        for seed in (1, 2):
            if not trained("canon", recipe, seed) or read_nt("canon", recipe, seed) is None or scored("canon", recipe, seed) is None:
                return
        report_()
    say("round 5 queue done")


def sample(args):
    """R4: chrono run 1 of a recipe at full strength, on round 4's prompts, draws and seeds (whole_chat.sample, in this round's folder).
    Picks up where it stopped."""
    import whole_chat as wc
    wc.sample(argparse.Namespace(arm=f"chrono_{args.recipe}", draws=wc.DRAWS, first_draw=wc.FIRST_DRAW, max_new=wc.MAX_NEW, scale=1.0, units=None, limit=args.limit))


def count(args):
    """The script's part of R4 for the chrono replies -> runs/order/chat/counts.json. The canon and base replies' count is round 4's."""
    import whole_chat as wc
    arms = [f"chrono_{r}" for r in wb.RECIPES if (wc.CHAT / f"replies_chrono_{r}.jsonl").exists()]
    wc.strength = lambda recipe: (1.0, [])  # this round's rule samples chrono in full; round 4 took the strength from its W1 scores
    if arms:
        wc.count(argparse.Namespace(arms=arms, partial=args.partial))


R4_ARMS = ("base", "canon_all", "chrono_all", "canon_qkv", "chrono_qkv")  # one blind reading: round 4's base and canon replies beside this round's chrono replies
R4_NAMES = {"base": "Base model", "canon_all": "Whole Bible in canon order, every matrix", "chrono_all": "Whole Bible in the plan's chronological order, every matrix",
            "canon_qkv": "Whole Bible in canon order, Q, K and V only", "chrono_qkv": "Whole Bible in the plan's chronological order, Q, K and V only"}


def r4_replies(arms):
    """whole_chat.replies for this round's reading: chrono's replies are this round's, base's and canon's are round 4's own files."""
    import whole_chat as wc
    U, want = wc.units(), wc.wanted()
    out = {}
    for a in arms:
        rows = wc.rows_of((OUT if a.startswith("chrono_") else ROUND4) / "chat" / f"replies_{a}.jsonl")
        assert wc.complete(rows, U) == want and len(rows) == 16 * wc.DRAWS, f"{a} is not complete: {len(rows)} replies"
        scale = None if a == "base" else 1.0  # chrono in full by this round's rule; round 4's rule put its canon arms at full strength too
        assert all(r["arm"] == a and r["scale"] == scale and r["max_new"] == wc.MAX_NEW and r["temperature"] == wc.TEMPERATURE for r in rows), f"{a}: a reply of another arm, strength, cap or temperature"
        out[a] = sorted(rows, key=lambda r: (r["unit"], r["draw"], r["turn"]))
    return out


def r4_counts():
    """The script's part for the five arms: round 4's count of base and canon, this round's of chrono (one script, whole_chat.count)."""
    return {**json.loads((ROUND4 / "chat" / "counts.json").read_text(encoding="utf-8")), **json.loads((OUT / "chat" / "counts.json").read_text(encoding="utf-8"))}


def packets(args):
    """R4's blind packets -> runs/order/blind/, by whole_chat.packets on the five arms; the key goes to KEYFILE, outside the repository."""
    import whole_chat as wc
    wc.replies = r4_replies
    wc.packets(argparse.Namespace(arms=list(R4_ARMS), to=str(OUT / "blind"), keyfile=args.keyfile, tag="Q", draws_a_packet=3, conversation_draws_a_packet=1))


def read(args):
    """R4 unblinded -> runs/order/chat/reading.json, third.json and runs/order/r4.md. The readers' part is whole_chat.read's: a fault
    stands when both readers find it; where the two differ on a reply the third's verdict on it counts too, and two of three decide."""
    import whole_chat as wc
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    labels, counts = key["labels"], r4_counts()
    assert tuple(key["arms"]) == R4_ARMS and key["tag"] == "Q", "this is not the key of this round's packets"
    V = defaultdict(dict)
    for item in args.verdicts:
        reader, path = item.split("=", 1)
        assert reader in ("1", "2", "3"), "name the reader with its file: 1=FILE 2=FILE 3=FILE"
        for v in wc.verdicts_of(path):
            assert v["label"] in labels, f"a verdict for a label the key does not hold: {v['label']}"
            assert reader not in V[v["label"]], f"reader {reader} judged {v['label']} twice"
            V[v["label"]][reader] = v
    res, missing, open_ = {}, [], []
    for label, k in labels.items():
        c = counts[f"{k['arm']}|{k['unit']}|{k['draw']}|{k['turn']}"]
        assert c["sha"] == k["sha"], f"{label}: the packets were not built from the replies that were counted"
        v1, v2, v3 = (V[label].get(r) for r in ("1", "2", "3"))
        if v1 is None or v2 is None:
            missing.append(label)
            continue
        two = any(v1[x] != v2[x] for x in wc.KINDS)
        if two and v3 is None:
            open_.append(label)
            continue
        vs = [v1, v2] + ([v3] if two else [])  # the third counts only where the two differ
        kinds = [x for x in wc.KINDS if sum(v[x] for v in vs) >= 2]
        res[label] = {**k, "scale": c["scale"], "script": c["script"], "cut_off": c["cut_off"], "quote_fail": bool(c["quote_fails"]), "ref_fail": bool(c["ref_fails"]),
                      "readers": bool(kinds), "kinds": kinds, "third": two, "needs": bool(c["script"] or kinds), "quotes": c["quotes"], "refs": c["refs"],
                      "tokens": c["tokens"], "notes": [f"reader {r}: {v.get('note', '')}" for r, v in zip("123", vs) if any(v[x] for x in wc.KINDS)]}
    chat = OUT / "chat"
    (chat / "reading.json").write_text(json.dumps({"missing": missing, "open": open_, "replies": res}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    (chat / "third.json").write_text(json.dumps({"packets": sorted({l.split("/")[0] for l in open_}), "labels": open_}), encoding="utf-8")
    md = ["# Round 5, R4: the replies", "", "Generated by `whole_order.py read`."]
    if missing:
        md += ["", f"**NOT FINAL: {len(missing)} replies have not been read by two readers. Nothing is read from this yet.**"]
        (OUT / "r4.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
        return print(md[-1])
    U = [u for u, _ in wc.units()]
    rule = __doc__.split("- R4,")[1].split("- What to expect")[0]
    md += ["The rule, fixed before the runs:", "", "- R4," + rule.rstrip(), "",
           "How it was carried out: the script's part and the readers' instructions are round 4's (`whole_chat.py`), unchanged. The 960 replies of the five arms were packed blind together "
           "(56 packets, every arm in every packet under random labels); two readers read every packet; where they differed on a reply a third read its whole packet, and two of three decide. "
           "Base's and canon's replies are round 4's own, read again here without their arm: only this reading's labels count below. The readers are of one kind (one model, one set of "
           "instructions), so they are less independent than two people would be.", ""]
    if open_:
        md += [f"**NOT FINAL: {len(open_)} replies await a third reader and are left out below.**", ""]
    pc = lambda xs: f"{np.mean(xs):.0%}" if len(xs) else "none"
    ok = {a: {u: [not r["needs"] for r in res.values() if r["arm"] == a and r["unit"] == u] for u in U} for a in R4_ARMS}
    full = all(ok[a][u] for a in R4_ARMS for u in U)
    md += ["| Arm | replies | needs correction | mean of the 12 units | by script | by readers | cut off | failing quotation | failing reference | " + " | ".join(wc.KINDS)
           + " | read by a third | quotations a reply | references a reply | tokens a reply |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(wc.KINDS) + "---:|---:|---:|---:|"]
    for a in R4_ARMS:
        X = [r for r in res.values() if r["arm"] == a]
        units_mean = f"{1 - np.mean([np.mean(ok[a][u]) for u in U]):.0%}" if full else "not final"
        md.append(f"| {a} | {len(X)} | {pc([r['needs'] for r in X])} | {units_mean} | {pc([r['script'] for r in X])} | {pc([r['readers'] for r in X])} | "
                  f"{pc([r['cut_off'] for r in X])} | {pc([r['quote_fail'] for r in X])} | {pc([r['ref_fail'] for r in X])} | " + " | ".join(str(sum(k in r["kinds"] for r in X)) for k in wc.KINDS)
                  + f" | {sum(r['third'] for r in X)} | {np.mean([r['quotes'] for r in X]):.2f} | {np.mean([r['refs'] for r in X]):.2f} | {np.mean([r['tokens'] for r in X]):.0f} |")
    md += ["", "`needs correction` pools an arm's replies; `mean of the 12 units` weighs each unit alike, as the reading below does (the conversation's 60 replies are one unit). "
           "The share of replies that need no correction, unit by unit:", "", "| Unit | " + " | ".join(R4_ARMS) + " |", "|---|" + "---:|" * len(R4_ARMS)]
    for u in U:
        md.append(f"| {u} | " + " | ".join((f"{np.mean(ok[a][u]):.0%}" if ok[a][u] else "open") for a in R4_ARMS) + " |")

    def test(x, y):
        """(above, below or not shown to differ; the line) for x minus y in the share needing no correction, by the exact sign-flip test over the units."""
        d = [np.mean(ok[x][u]) - np.mean(ok[y][u]) for u in U]
        m, n, N = wc.flips(d)
        return ("not shown to differ" if m == 0 or n / N > 0.05 else "above" if m > 0 else "below",
                f"{100 * m:+.1f} points (units above {sum(v > 1e-12 for v in d)}, below {sum(v < -1e-12 for v in d)}, level {sum(abs(v) <= 1e-12 for v in d)}; "
                f"{n} of the {N} sign patterns are as far from zero, p = {n / N:.4f})")
    md += ["", "## The reading", ""]
    if not full:
        md.append("- Not read yet: a unit has no reply decided for some arm.")
    else:
        words = {}
        for recipe in wb.RECIPES:
            words[recipe], line = test(f"chrono_{recipe}", f"canon_{recipe}")
            md.append(f"- {recipe}, chrono minus canon in the share of replies needing no correction over the 12 units: {line}. "
                      + ("Not shown to differ." if words[recipe] == "not shown to differ" else f"Chrono {words[recipe]} canon.") + (" (Not final.)" if open_ else ""))
        first, same = next(iter(words.values())), len(set(words.values())) == 1
        md += ["", "Across the two recipes: " + (("both give the same word: " + ("not shown to differ" if first == "not shown to differ" else f"chrono {first} canon") + ".")
                                                   if same else "no result, the recipes disagree (" + ", ".join(f"{r}: {w}" for r, w in words.items()) + ")."),
               "", "Shown, against base (round 4's W3 test, on this reading's labels):", ""]
        for recipe in wb.RECIPES:
            md.append(f"- {recipe}: chrono minus base {test(f'chrono_{recipe}', 'base')[1]}; canon minus base {test(f'canon_{recipe}', 'base')[1]}.")
    old = {(r["arm"], r["unit"], r["draw"], r["turn"]): r for r in json.loads((ROUND4 / "chat" / "reading.json").read_text(encoding="utf-8"))["replies"].values()}
    md += ["", "## Shown: this reading beside round 4's reading of the same replies", "",
           "Base's and canon's replies were read in round 4 by two readers of the same kind under the same instructions, in other packets (beside the stories arms' replies). "
           "How far the two readings agree on the same replies shows how steady the readers' part is. The script's part is the same count in both.", "",
           "| Arm | replies | needs correction: round 4's reading, this reading | a fault found by the readers: round 4's, this | replies on which the two readings differ in that | "
           + " | ".join(f"{k}: round 4's, this" for k in wc.KINDS) + " |", "|---|---:|---|---|---:|" + "---|" * len(wc.KINDS)]
    for a in ("base", "canon_all", "canon_qkv"):
        P = [(old[(r["arm"], r["unit"], r["draw"], r["turn"])], r) for r in res.values() if r["arm"] == a]
        assert all(o["sha"] == r["sha"] for o, r in P), "round 4's reading was of other replies"
        md.append(f"| {a} | {len(P)} | {pc([o['needs'] for o, _ in P])}, {pc([r['needs'] for _, r in P])} | {sum(o['readers'] for o, _ in P)}, {sum(r['readers'] for _, r in P)} | "
                  f"{sum(o['readers'] != r['readers'] for o, r in P)} | " + " | ".join(f"{sum(k in o['kinds'] for o, _ in P)}, {sum(k in r['kinds'] for _, r in P)}" for k in wc.KINDS) + " |")
    md += ["", "A negative against base means the model remains closer to the pattern of this world, never evidence against Scripture. One order against another is no such negative: "
           "nothing here weighs the canon against history."]
    (OUT / "r4.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    if open_:
        print(f"\nNOT FINAL: {len(open_)} replies await a third reader; their packets are listed in {chat / 'third.json'}")


def show(args):
    """For reading by hand -> runs/order/REPLIES_round5.md: one draw of every prompt from each of the five arms, the arm named,
    with what the script and (once read) the blind readers marked. Model output: not for publication."""
    import whole_chat as wc
    R, counts = r4_replies(R4_ARMS), r4_counts()
    path = OUT / "chat" / "reading.json"
    marked = {(r["arm"], r["unit"], r["draw"], r["turn"]): r for r in json.loads(path.read_text(encoding="utf-8"))["replies"].values()} if path.exists() else {}
    md = ["# Round 5: replies to read", "",
          f"One draw (draw {args.draw}) of every prompt from each of the five models, with the arm named. Under each reply: what the script"
          + (" and the blind readers" if marked else "") + " marked" + ("" if marked else " (the blind reading is not in yet)")
          + ". All 960 replies are in runs/order/chat/replies_chrono_*.jsonl and runs/whole/chat/replies_{base,canon_*}.jsonl; the counts are in runs/order/r4.md. Model output: not for publication.", ""]
    for u, prompts in wc.units():
        md += [f"## {u}", ""]
        for t, prompt in enumerate(prompts):
            md += [f"**Prompt{f' (turn {t + 1})' if len(prompts) > 1 else ''}:** {prompt}", ""]
            for a in R4_ARMS:
                r = next(x for x in R[a] if (x["unit"], x["draw"], x["turn"]) == (u, args.draw, t))
                c, m = counts[f"{a}|{u}|{args.draw}|{t}"], marked.get((a, u, args.draw, t))
                assert c["sha"] == wc.sha16(r["reply"]), "the count is of another reply"
                marks = (["cut off at 1,200 tokens"] if c["cut_off"] else []) + ([f"quotation not word for word ({', '.join(sorted(set(c['quote_fails'])))})"] if c["quote_fails"] else []) \
                    + (["a reference that does not exist"] if c["ref_fails"] else []) + ([f"the readers: {', '.join(m['kinds'])}"] if m and m["kinds"] else [])
                md += [f"### {R4_NAMES[a]}", "", r["reply"].strip() or "(the reply is empty)", "",
                       f"*Marked: {'; '.join(marks) or 'nothing'}. {c['tokens']} tokens, {c['quotes']} quotations, {c['refs']} references.*", ""]
    (OUT / "REPLIES_round5.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("written:", OUT / "REPLIES_round5.md", len(md), "lines")


def by_chapter(x, groups, rng, draws=2000):
    """whole_probe.clustered (mean and a 95% interval, whole chapters resampled) from each chapter's sum and count: the same
    statistic, quick enough for thousands of verses."""
    x, groups = np.asarray(x, dtype=float), np.asarray(groups)
    assert not np.isnan(x).any(), "a verse has no loss"
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    _, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, weights=x), np.bincount(inv)
    pick = rng.integers(0, len(s), (draws, len(s)))
    means = s[pick].sum(1) / c[pick].sum(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def differ(t1, t2, floor):
    """The rule's word: the same sign in both runs, both intervals clear of zero, both larger than the floor."""
    s1, s2 = wp.sign(t1), wp.sign(t2)
    return s1 if s1 == s2 != "not shown" and min(abs(t1[0]), abs(t2[0])) > floor else "not shown"


def answer(cc, cb):
    """The rule's table: chrono against canon, then chrono against blocks."""
    if "not read" in (cc, cb):
        return "not read"
    if cc == "not shown":
        return "the chronological order is not shown to differ from the canon's"
    if cc == "above zero":
        return ("the chronological order left more than the canon's and more than two arbitrary orders of the same runs (those move far more of the text, so an order nearer the canon's may do as much)" if cb == "above zero"
                else "reordered text left more than the canon's order, chronological or not")
    return {"below zero": "the chronological order left less than the canon's and less than two arbitrary orders of the same runs",
            "not shown": "the chronological order left less than the canon's, and two arbitrary orders of the same runs are not shown to differ from it: reordering costs, chronological or not",
            "above zero": "the chronological order left less than the canon's and more than two arbitrary orders of the same runs: reordering costs, the chronological order less (it also moves far less of the text)"}[cb]


def report(args):
    seed = lambda *k: np.random.default_rng([20261207] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])  # each cell its own draws
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    D4 = json.loads((ROUND4 / "data.json").read_text(encoding="utf-8"))
    now = wb.sha(OUT / "sets.json")
    ids, _ = ordered()
    runs = {}
    for folder in (ROUND4 / "probe", wp.PROBE):
        for p in sorted(folder.glob("*.json")):
            j = json.loads(p.read_text(encoding="utf-8"))
            if not j.get("limit") and j.get("sets_sha256") == now:
                key = p.stem if not (folder == wp.PROBE and "_canon_" in p.stem) else "again:" + p.stem  # a canon run trained again keeps its name: told apart here
                runs[key] = j
    base_ = runs["base"]["scores"]["base|1"]
    fmt = lambda t, d=2: f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})" if t is not None and t[0] == t[0] else "not scored"
    chap = lambda vs: [".".join(v.split(".")[:2]) for v in vs]

    def get(n, key, s, part="body"):
        """One number an item: a verse without its last token (body), or everything for texts that are not verses."""
        sc = base_ if n == "base" else runs.get(n, {}).get("scores", {}).get(key)
        if sc is None or s not in sc:
            return None
        nats, last = np.array(sc[s]["nats"]), np.array(sc[s]["last"])
        return nats if (part == "nats" or s in wp.WHOLE) else nats - last

    def minus(x, y):
        return None if x is None or y is None else x - y

    def gain(n, key, s):
        """log p(b | a) - log p(b | control), an item."""
        x = get(n, key, s)
        if x is None:
            return None
        k = len(x) // 3
        return x[:k] - x[k:2 * k]
    rule = __doc__.split("THE READING")[1].split("    python whole_order.py")[0]
    md = ["# Round 5: the order of reading", "", "Generated by `whole_order.py report`. THE READING" + rule.rstrip(), ""]
    # which runs there are
    state, trains = {}, {}
    for recipe in wb.RECIPES:
        for a in ARMS:
            for k in (1, 2):
                t = OUT / wb.run_name(a, recipe, k) / "train.json"
                if t.exists():
                    trains[(a, recipe, k)] = tj = json.loads(t.read_text(encoding="utf-8"))
                    state[(a, recipe, k)] = f"VOID ({tj['stop_note']})" if tj["stop_note"] else f"trained in {tj['minutes']} minutes"
                else:
                    state[(a, recipe, k)] = "not trained yet"
    md += ["## The runs of this round", "", "| Recipe | " + " | ".join(f"{a} run {k}" + (" (trained again)" if a == "canon" else "") for a in ARMS for k in (1, 2)) + " |", "|---|" + "---|" * 6]
    for recipe in wb.RECIPES:
        md.append(f"| {recipe} | " + " | ".join(state[(a, recipe, k)] for a in ARMS for k in (1, 2)) + " |")
    md += ["", "## The three orders", "", f"The plan's {D['passages']} passages are {D['runs']} runs of the canon ({D['passages_followed_by_their_canon_neighbour']} passages are still followed by their canon neighbour).", "",
           "| Rows file | rows | places where the next verse is not the canon's next | rows holding such a place | last Old Testament run | verses more than a tenth of the Bible from their canon place |", "|---|---:|---:|---:|---|---:|",
           f"| canon (round 4's rows) | {D['canon_rows']} | 0 | 0 | the run that ends Malachi | 0 |"]
    for n, f in D["arms"].items():
        md.append(f"| {n} | {f['rows']} | {f['places_where_the_next_verse_is_not_the_canons']} | {f['rows_holding_such_a_place']} | {f['last_old_testament_run']} | {f['verses_more_than_a_tenth_of_the_bible_from_their_canon_place']} |")
    md.append("")
    verdicts, words = [], {}
    WORD = {"above zero": "{a} above {b} in both runs, by more than the floor", "below zero": "{a} below {b} in both runs, by more than the floor", "not shown": "not shown to differ"}

    def verdict(recipe, reading, a, b, t1, t2, floor, missing):
        if missing:
            w, text = "not read", "not read: " + ", ".join(sorted(set(missing))) + " void, missing or not yet read"
        else:
            w = differ(t1, t2, floor)
            text = WORD[w].format(a=a, b=b) + f" (floor {floor:.3f})"
        words[(reading, a, b, recipe)] = w
        verdicts.append(f"- {recipe}, {reading}, {a} against {b}: {text}.")
    # R1's files
    sha_canon = wb.sha(rows_path("canon"))
    NTF = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(NT.glob("*.json")) if "_rows" not in p.stem} if NT.exists() else {}
    BV = json.loads((OUT / "base_verses.json").read_text(encoding="utf-8")) if (OUT / "base_verses.json").exists() else {}
    n_ot, n_joh = D["old_testament_verses"], D["verses_to_the_end_of_john"]
    START = {"ot": n_ot, "gospels": n_joh}
    base_nt = np.array([x[0] for x in BV["canon"]["verses"]]) if BV.get("canon", {}).get("sha256") == sha_canon else None

    def loss(arm, recipe, k, st="ot", again=False):
        """A run's loss on each verse of the rows it has not read, in the canon's order: round 4's own run for canon and scrambled."""
        j = NTF.get(nt_name(arm, recipe, k, arm in OLD and not again))
        if j is None or j["rows_sha256"] != sha_canon or j["limit"] or st not in j["states"]:
            return None
        x = np.array([v[0] for v in j["states"][st]["verses"]])
        assert len(x) == len(ids) - START[st], f"{j['name']}: {len(x)} verses at the state {st}"
        return x
    bookno = np.array([CODES.index(v.split(".")[0]) for v in ids])
    nt_part = lambda b: "Gospels" if b <= 42 else "Acts" if b == 43 else "Revelation" if b == 65 else "Letters"
    for recipe in wb.RECIPES:
        N = {(a, k): wb.run_name(a, recipe, k) for a in ("canon", "chrono", "blocks", "scrambled") for k in (1, 2)}  # canon and scrambled: round 4's own scores
        cols = list(N)
        L = {c: loss(c[0], recipe, c[1]) for c in cols}
        if all(L[(a, k)] is None for a in ("chrono", "blocks") for k in (1, 2)) and N[("chrono", 1)] not in runs:
            continue
        md += [f"## Recipe: {recipe}", ""]
        # R1
        vs = ids[n_ot:]
        chapters, fresh = np.array(chap(vs)), np.array(D["fresh_nt"])
        SETS = (("verses of 8 words or more sharing no run of 8 words, and fewer than half their runs of 5, with the Old Testament (the claim)", fresh),
                ("the other verses (reported apart)", ~fresh), ("all the New Testament's verses (shown)", np.ones(len(vs), bool)))
        two = {a: minus(L[(a, 2)], L[(a, 1)]) for a in ("canon", "chrono", "blocks")}
        md += ["### R1: the New Testament not yet read, as it is read", "",
               f"The state after the last Old Testament verse reads the canon's own rows from Matthew to Revelation ({len(vs)} verses) and learns nothing. "
               "Each cell: the second order's loss on a verse minus the first's, nats per verse (95% interval, chapters resampled); above zero, the first order left the verse more expected. The canon columns are round 4's own runs.", ""]
        for label, m in SETS:
            cellr = lambda d, tag: fmt(by_chapter(d[m], chapters[m], seed(recipe, "r1", label, tag)), 3) if d is not None else "not read"
            gaps = {a: (abs(float(x[m].mean())) if x is not None else None) for a, x in two.items()}
            md += [f"On {label}, {int(m.sum())} verses:", "", "| | run 1 | run 2 |", "|---|---|---|"]
            for a, b in PAIRS:
                d = [minus(L[(b, k)], L[(a, k)]) for k in (1, 2)]
                md.append(f"| {a} against {b} | {cellr(d[0], (a, b, 1))} | {cellr(d[1], (a, b, 2))} |")
                if m is fresh:
                    need = [("canon", "round 4's canon runs"), ("chrono", "the chrono runs")] + ([("blocks", "the blocks runs")] if "blocks" in (a, b) else [])
                    missing = [f"{x_} run {k}" for x_ in (a, b) for k in (1, 2) if L[(x_, k)] is None] + [text for x_, text in need if gaps[x_] is None]
                    t = [by_chapter(x_[m], chapters[m], seed(recipe, "r1", label, (a, b, k))) if x_ is not None else None for k, x_ in zip((1, 2), d)]
                    verdict(recipe, "R1", a, b, t[0], t[1], max([gaps[x_] for x_, _ in need if gaps[x_] is not None] or [0.0]), missing)
            md += ["| two runs of one arm, run 1 against run 2: " + ", ".join(f"{a} {x[m].mean():+.3f}" if x is not None else f"{a} not read" for a, x in two.items())
                   + " (the floor is the larger in size of canon's and chrono's; a contrast with blocks must exceed blocks' too) | | |", ""]
        if base_nt is not None:
            b_ = base_nt[n_ot:]
            md += ["Shown: each run against base on the claim's verses (above zero: the run expects the verse more than base does), and chrono against canon and against blocks on all the verses of each part of the New Testament.", "",
                   "| " + " | ".join(f"{a} run {k}" for a, k in cols) + " |", "|" + "---|" * len(cols),
                   "| " + " | ".join(fmt(by_chapter((b_ - L[c])[fresh], chapters[fresh], seed(recipe, "r1b", c)), 3) if L[c] is not None else "not read" for c in cols) + " |", ""]
        parts_ = np.array([nt_part(b) for b in bookno[n_ot:]])
        md += ["| | verses | chrono against canon, run 1 | run 2 | chrono against blocks, run 1 | run 2 |", "|---|---:|---|---|---|---|"]
        for p_ in ("Gospels", "Acts", "Letters", "Revelation"):
            m = parts_ == p_
            md.append(f"| {p_} | {int(m.sum())} | " + " | ".join(fmt(by_chapter((L[(b, k)] - L[(a, k)])[m], chapters[m], seed(recipe, "r1p", p_, a, b, k)), 3) if L[(a, k)] is not None and L[(b, k)] is not None else "not read"
                                                            for a, b in PAIRS[:2] for k in (1, 2)) + " |")
        late, lchap, lfresh = {(a, k): loss(a, recipe, k, "gospels") for a in ("canon", "chrono") for k in (1, 2)}, np.array(chap(ids[n_joh:])), np.array(D["fresh_late"])
        md += ["", f"Shown: Acts to Revelation ({len(ids) - n_joh} verses) at the state after 26,913 verses, where the canon arm and the chronological arm have both read the Old Testament and the four Gospels and nothing else. "
               f"Chrono against canon, on the {int(lfresh.sum())} verses that share no such runs with what has been read, and on all:", "", "| | run 1 | run 2 | two canon runs | two chrono runs |", "|---|---|---|---|---|"]
        for label, m in (("fresh verses", lfresh), ("all", np.ones(len(lfresh), bool))):
            cells = [fmt(by_chapter((late[("canon", k)] - late[("chrono", k)])[m], lchap[m], seed(recipe, "r1l", label, k)), 3) if late[("canon", k)] is not None and late[("chrono", k)] is not None else "not read" for k in (1, 2)]
            cells += [f"{(late[(a, 2)] - late[(a, 1)])[m].mean():+.3f}" if late[(a, 1)] is not None and late[(a, 2)] is not None else "not read" for a in ("canon", "chrono")]
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
        # R2
        st = wb.run_name("stories", recipe, 1)
        gg = chap(S["w1_nt"])
        b1 = get("base", None, "w1_nt")
        cell = lambda x, tag, groups_=gg: fmt(wp.clustered(x, groups_, seed(recipe, tag))) if x is not None else "not scored"
        check = {"R2": max(abs(float(minus(get(N[(a, 1)], "ot|1", "w1_nt"), get(N[(a, 2)], "ot|1", "w1_nt")).mean())) for a in ("canon", "scrambled")),
                 "R3": max(abs(float(minus(gain(N[(a, 1)], "end|1", "w2"), gain(N[(a, 2)], "end|1", "w2")).mean())) for a in ("canon", "scrambled"))}
        assert all(abs(check[r] - FLOORS[r][recipe]) < 0.006 for r in check), f"the rule's floors are not what round 4's scores give: {check}"
        md += ["### R2: the same question on round 4's W1 measure", "",
               "The state after the last Old Testament verse on 300 New Testament verses that share no 8-word run with the Old Testament, each alone, last token left out; "
               f"nats per verse (95% interval, chapters resampled). Full strength is the reading; half and a quarter are dose checks. The floor is {FLOORS['R2'][recipe]} nats. The canon columns are round 4's own runs.", "",
               "| Strength | " + " | ".join(f"{a} run {k} minus base" for a, k in cols) + " |", "|---|" + "---|" * len(cols)]
        for scale in SCALES:
            md.append(f"| {scale} | " + " | ".join(cell(minus(get(N[c], f"ot|{scale}", "w1_nt"), b1), f"r2{c}{scale}") for c in cols) + " |")
        for s_, title in (("w1_nt", "each verse alone (the reading is the row at full strength)"), ("w1_ctx", "the same verses after the five verses before them (shown)")):
            md += ["", f"Between the orders, {title}:", "", "| Strength | " + " | ".join(f"{a} minus {b}, run {k}" for a, b in PAIRS for k in (1, 2)) + " |", "|---|" + "---|" * 6]
            for scale in SCALES:
                x = {c: get(N[c], f"ot|{scale}", s_) for c in cols}
                t = {(a, b, k): (wp.clustered(x[(a, k)] - x[(b, k)], gg, seed(recipe, s_, a, b, k, scale)) if x[(a, k)] is not None and x[(b, k)] is not None else None) for a, b in PAIRS for k in (1, 2)}
                md.append(f"| {scale} | " + " | ".join(fmt(t[(a, b, k)]) for a, b in PAIRS for k in (1, 2)) + " |")
                if s_ == "w1_nt" and scale == "1":
                    for a, b in PAIRS:
                        verdict(recipe, "R2", a, b, t[(a, b, 1)], t[(a, b, 2)], FLOORS["R2"][recipe], [f"{x_} run {k}" for x_ in (a, b) for k in (1, 2) if x[(x_, k)] is None])
        md += ["", "Shown: the states after 5,852 and 26,913 verses on the same verses, alone, in full, minus base. At the second the canon and the chronological arm have learned the four Gospels and nothing else of the New Testament; "
               "a blocks or scrambled arm has learned as many New Testament verses of its own shuffle, some of them among these 300.", "",
               "| State | " + " | ".join(f"{a} run {k}" for a, k in cols) + " |", "|---|" + "---|" * len(cols)]
        for stt, label in (("law", "after 5,852 verses"), ("gospels", "after 26,913 verses")):
            md.append(f"| {label} | " + " | ".join(cell(minus(get(N[c], f"{stt}|1", "w1_nt"), b1), f"{stt}{c}") for c in cols) + " |")
        # R3
        members = [(i["a"], i["control"], i["b"]) for i in S["w2"]]
        apart = np.array(D["w2_apart"])
        far = np.array(D["w2_far"]) & apart
        Gn = {c: gain(N[c], "end|1", "w2") for c in cols}
        Gn["base"], Gn["stories"] = gain("base", None, "w2"), gain(st, "end|1", "w2")
        sub = lambda d, m: shared(d[m], [x_ for x_, k in zip(members, m) if k])
        sh = lambda d, m: fmt(sub(d, m)) if d is not None else "not scored"
        lines = [("base (its own value)", Gn["base"])] + [(f"{a} minus {b}, run {k}", minus(Gn[(a, k)], Gn[(b, k)])) for a, b in PAIRS for k in (1, 2)]
        lines += [(f"{a} run {k} minus {o}", minus(Gn[(a, k)], Gn[o])) for a in ("chrono", "canon", "blocks") for o in ("base", "stories") for k in (1, 2)]
        md += ["", "### R3: links never learned side by side", "",
               "log p(b | a) - log p(b | control), nats per verse of b (last token left out), final adapters in full (95% interval, pairs sharing a verse allowed to covary). "
               f"The reading is the first column: the {int(apart.sum())} of round 4's 600 pairs that no row of either round holds together. The floor is {FLOORS['R3'][recipe]} nats. "
               f"The second column keeps the {int(far.sum())} of them that neither the canon, the chronological nor a blocks arm reads within 50 rows of each other.", "",
               f"| | the {int(apart.sum())} pairs | the {int(far.sum())} pairs not read near each other (shown) |", "|---|---|---|"]
        for label, d in lines:
            md.append(f"| {label} | {sh(d, apart)} | {sh(d, far)} |")
        for a, b in PAIRS:
            d = [minus(Gn[(a, k)], Gn[(b, k)]) for k in (1, 2)]
            verdict(recipe, "R3", a, b, *(sub(x_, apart) if x_ is not None else None for x_ in d), FLOORS["R3"][recipe], [f"{x_} run {k}" for x_ in (a, b) for k in (1, 2) if Gn[(x_, k)] is None])
        m = [minus(Gn[("chrono", k)], Gn[o]) for k in (1, 2) for o in ("base", "stories")]
        if all(x_ is not None for x_ in m):
            o = [wp.sign(sub(x_, apart)) for x_ in m]
            verdicts.append(f"- {recipe}, R3, the links mirrored by the chronological reading (round 4's own test: above base and above stories in both runs, no floor): " + ("yes" if o == ["above zero"] * 4 else "no: " + ", ".join(
                f"chrono run {i + 1} against {w_} {o[2 * i + j]}" for i in range(2) for j, w_ in enumerate(("base", "stories")))) + ".")
        else:
            verdicts.append(f"- {recipe}, R3, the links mirrored by the chronological reading: not read, a chrono run is void or not scored yet.")
        md += ["", "### Shown: other translations, the original languages and ordinary prose", "",
               "Final adapters minus base, nats per text (95% interval; verses resampled by chapter, prose by text). The BSB column is the wording that was learned.", "",
               "| Adapter and strength | BSB | ESV | NKJV | KJV | Hebrew or Greek | prose |", "|---|---|---|---|---|---|---|"]
        go_, gorig, gp = chap(S["other"]), chap(runs["base"]["original_ids"]), list(range(len(S["prose"])))
        for c in (("canon", 1), ("chrono", 1), ("chrono", 2), ("blocks", 1)):
            for scale in SCALES:
                key = f"end|{scale}"
                if get(N[c], key, "prose") is None:
                    continue
                cells = [cell(minus(get(N[c], key, f"other_{tr}"), get("base", None, f"other_{tr}")), f"o{c}{tr}{scale}", go_) for tr in ("BSB", "ESV", "NKJV", "KJV")]
                cells.append(cell(minus(get(N[c], key, "original"), get("base", None, "original")), f"or{c}{scale}", gorig))
                cells.append(cell(minus(get(N[c], key, "prose"), get("base", None, "prose")), f"p{c}{scale}", gp))
                md.append(f"| {c[0]} run {c[1]}, {scale} | " + " | ".join(cells) + " |")
        # a second training from the same seed and rows
        md += ["", "### Shown: a second training from one seed and the same rows", "",
               "The canon runs trained again in this round, against round 4's own runs of the same seed and rows. Nothing but the card's arithmetic differs between the two. "
               "R1's column is round 4's loss minus the second training's on the claim's verses; the others are the second training minus round 4's.", "",
               "| Canon run | R1's measure, nats per verse | R2's measure, nats per verse | R3's measure, nats per pair | loss of a row before it is learned: mean difference, mean size of the difference (nats per token) |", "|---|---|---|---|---|"]
        for k in (1, 2):
            new, old = "again:" + wb.run_name("canon", recipe, k), wb.run_name("canon", recipe, k)
            r1 = minus(L[("canon", k)], loss("canon", recipe, k, again=True))
            a_ = minus(get(new, "ot|1", "w1_nt"), get(old, "ot|1", "w1_nt"))
            b_ = minus(gain(new, "end|1", "w2"), gain(old, "end|1", "w2"))
            tj, t4 = trains.get(("canon", recipe, k)), ROUND4 / old / "train.json"
            rowd = "not trained yet"
            if tj is not None and not tj["stop_note"] and t4.exists():
                r4 = json.loads(t4.read_text(encoding="utf-8"))
                dd = np.array([p[0] for p in tj["per_row"]]) - np.array([p[0] for p in r4["per_row"]])
                rowd = f"{dd.mean():+.5f}, {np.abs(dd).mean():.5f}"
            md.append(f"| run {k} | {(fmt(by_chapter(r1[fresh], chapters[fresh], seed(recipe, 'ag1', k)), 3) if r1 is not None else 'not read')} | {cell(a_, f'ag{k}')} | {(fmt(shared(b_, members)) if b_ is not None else 'not scored')} | {rowd} |")
        md.append("")
    md += ["## Shown, not read: what the pass costs in each order", "",
           "Nats per learned token over the pass: base's loss on the run's own rows, and the run's loss on each row before it learns that row. "
           "Base has presumably met the Bible in the canon's order, so where two runs meet its own loss may already favour the canon; the columns are no fair contest between the orders.", "",
           "| Run | whole pass: base, run | Old Testament: base, run | New Testament: base, run | the verses' losses summed against the row's own, largest gap (nats per token) |", "|---|---|---|---|---|"]
    for recipe in wb.RECIPES:
        for a in ARMS:
            for k in (1, 2):
                tj, rn = trains.get((a, recipe, k)), wb.rows_name(a, k)
                if tj is None or tj["stop_note"] or rn not in BV or tj["rows_sha256"] != BV[rn]["sha256"]:
                    continue
                lo, tk = np.array([x_[0] for x_ in tj["per_row"]]), np.array([x_[1] for x_ in tj["per_row"]])
                bl = np.array([x_[0] for x_ in BV[rn]["rows"]])
                assert len(bl) == len(lo) and (tk == np.array([x_[1] for x_ in BV[rn]["rows"]])).all(), f"{a} {recipe} {k}: rows differ from base's"
                cut = (D4 if rn == "canon" else D)["marks"][rn]["ot"]
                per = lambda x_, a_, z: float((x_ * tk)[a_:z].sum() / tk[a_:z].sum())
                md.append(f"| {a} run {k}, {recipe}" + (" (trained again)" if a == "canon" else "") + " | " + " | ".join(f"{per(bl, a_, z):.4f}, {per(lo, a_, z):.4f}" for a_, z in ((0, None), (0, cut), (cut, None))) + f" | {tj.get('verse_sum_gap')} |")
    md += ["", "## The reading", ""] + (verdicts or ["Nothing to read yet."])
    rc = list(wb.RECIPES)
    if any(k[3] == rc[1] for k in words) and any(k[3] == rc[0] for k in words):
        md += ["", "Across the two recipes (a contrast has a result only where both give the same word):", ""]
        agreed = {}
        for r, a, b, _ in [k for k in words if k[3] == rc[0]]:
            w = [words.get((r, a, b, x_), "not read") for x_ in rc]
            agreed[(r, a, b)] = "not read" if "not read" in w else w[0] if w[0] == w[1] else None
            each = ", ".join(f"{x_}: {y_}" for x_, y_ in zip(rc, w))
            text = (f"not read in both recipes ({each})" if "not read" in w else f"both recipes: {w[0].replace('zero', b) if w[0] != 'not shown' else 'not shown to differ'}" if w[0] == w[1]
                    else f"no result, the recipes disagree ({each})")
            md.append(f"- {r}, {a} against {b}: {text}.")
        md += ["", "The answer the rule's table gives, where both recipes agree on chrono against canon and on chrono against blocks:", ""]
        for r in ("R1", "R2", "R3"):
            cc, cb = agreed.get((r, "chrono", "canon")), agreed.get((r, "chrono", "blocks"))
            md.append(f"- {r}: " + (answer(cc, cb) if cc is not None and (cb is not None or cc == "not shown") else "no answer: the recipes disagree on a contrast") + ".")
    md += ["", "R4 (the replies) is read last and is not in this report."]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md[md.index("## The reading"):]))
    print("report written:", OUT / "report.md")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").set_defaults(fn=data)
    b = sub.add_parser("base")
    b.add_argument("--limit", type=int, default=0)
    b.set_defaults(fn=base)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--recipe", required=True, choices=wb.RECIPES)
    t.add_argument("--seed", type=int, default=1, help="training run: 2 takes round 4's second seed (and, for blocks, its own shuffle)")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--max-minutes", type=float, default=150)
    t.add_argument("--log-every", type=int, default=50)
    t.set_defaults(fn=train)
    n = sub.add_parser("nt")
    n.add_argument("--arm", required=True, choices=ARMS + ("scrambled",))
    n.add_argument("--recipe", required=True, choices=wb.RECIPES)
    n.add_argument("--seed", type=int, default=1)
    n.add_argument("--round4", action="store_true", help="round 4's own run of that name")
    n.add_argument("--limit", type=int, default=0, help="rows a state, for a trial")
    n.add_argument("--run-limit", type=int, default=0, help="read the trial run trained with train --limit N")
    n.set_defaults(fn=nt)
    s = sub.add_parser("score")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--recipe", choices=wb.RECIPES, default="all")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--limit", type=int, default=0, help="items a set, for a trial")
    s.add_argument("--run-limit", type=int, default=0, help="score the trial run trained with train --limit N")
    s.set_defaults(fn=wp.score)
    r = sub.add_parser("run")
    r.add_argument("--recipes", nargs="+", default=list(wb.RECIPES), choices=wb.RECIPES)
    r.add_argument("--max-minutes", type=float, default=150)
    r.set_defaults(fn=run)
    sm = sub.add_parser("sample")
    sm.add_argument("--recipe", required=True, choices=wb.RECIPES)
    sm.add_argument("--limit", type=int, default=0, help="so many unit-draws in this step")
    sm.set_defaults(fn=sample)
    ct = sub.add_parser("count")
    ct.add_argument("--partial", action="store_true", help="count whatever replies there are")
    ct.set_defaults(fn=count)
    pk = sub.add_parser("packets")
    pk.add_argument("keyfile", help="a new file outside the repository")
    pk.set_defaults(fn=packets)
    rd = sub.add_parser("read")
    rd.add_argument("--key", required=True)
    rd.add_argument("--verdicts", nargs="+", required=True, help="each reader's file with its number: 1=FILE 2=FILE, and 3=FILE for the third")
    rd.set_defaults(fn=read)
    sh = sub.add_parser("show")
    sh.add_argument("--draw", type=int, default=8, help="which of the draws 8 to 19 to show")
    sh.set_defaults(fn=show)
    sub.add_parser("report").set_defaults(fn=report)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
