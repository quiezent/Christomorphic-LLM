"""Round 5 after the runs: readings that are NOT part of THE READING in whole_order.py. They were chosen after the results were
seen, to find what the results are made of, and nothing here has a rule fixed in advance: every table is shown, none is read.

    python order_after.py jump --arm blocks --recipe qkv     # the links' pairs token by token -> runs/order/after/jump_<run>.json (the card)
    python order_after.py jump-run                           # base and every final adapter of canon (round 4's), chrono and blocks, one process each
    python order_after.py kept --state ot --arm chrono --recipe qkv   # K: the read text, verse by verse -> runs/order/after/kept_ot_<run>.json (the card)
    python order_after.py kept-run --states ot end           # every run of canon (round 4's), chrono and blocks, one process a run and state
    python order_after.py kept-run --rows chrono             # Km: the same on the plan's own rows -> runs/order/after/keptplan_<state>_<run>.json
    python order_after.py tables                             # -> runs/order/after.md (CPU)

K, what is kept of what was read. Added on 8 December 2026, after R1 to R4 had been read and after one table had been looked at
(section 4 below: the state after the Old Testament on lone verses, where the plan's order left Old Testament verses it had
read more expected than the canon's order did in all four cells, in the wording learned and in two other translations). So K
is a follow-up chosen in the light of a hint, not a part of THE READING; its definition was written and committed before any
of its own readings existed, so that at least its own numbers could not shape it.
- K1: a run's state after the last Old Testament verse reads the canon's own rows from Genesis to Malachi, each with the verses
  before it as in training, and learns nothing: the Old Testament it has just read, at the state at which R1 reads the New.
- K2: the run's final adapter reads all the canon's rows, Genesis to Revelation, the same way: what the finished model holds.
- As in R1: two orders are compared by the mean, over the verses, of each verse's loss in one minus its loss in the other, signed
  so that above zero means the first order left the verse more expected; nats per verse; 95% interval with chapters resampled.
  "Differ" is the rule's word: the same sign in both runs, both intervals clear of zero, both larger than the floor, which is
  the larger of what round 4's two canon runs and this round's two chrono runs differ by on the same verses (a contrast with
  blocks must exceed what the two blocks runs differ by too). Each recipe apart; a result only if both give the same word.
- The canon's rows are the canon arm's own rows. For the other arms a verse that stands just after a place where the plan
  breaks the canon's order was learned after other verses than the canon's row shows it with. So K is read on the verses whose
  row holds no such place before them (in the verses the row carries or the verses it learns): there every arm learned the
  verse after the same verses. The other verses are reported apart.
- Shown: each arm minus base; by part of the Bible; by how long before the state the arm read the verse (fifths of its pass).
- What K cannot say: that an order is better. A model that holds the read text more and expects unread text less has learned
  it more by rote; the two are read side by side.

Km, K on the plan's own rows. Added on 8 December 2026, after K1 had been read (the plan against the canon: with all matrices
-0.04 and +0.05 nats a verse, not shown; with Q, K and V only -0.19 and -0.16, the plan below the canon). K reads the canon's
own rows. The canon arm learned exactly those rows; the other arms learned the same verses in rows cut at other places. So K
may favour the canon arm by an amount K cannot size. Km is the same reading on the rows of the other arm in the question, the
plan's own rows (runs/order/chrono.jsonl), which the chrono arm learned as they stand. Written and committed before any of
its readings existed.
- K1m: a run's state after the last Old Testament verse reads the plan's rows up to that state (the Old Testament in the plan's
  order). K2m: the final adapter reads all the plan's rows. Verse by verse, nothing learned, as in K.
- Read on the verses whose row holds no place where the plan breaks the canon's order after the row's first verse and up to
  them (K's condition, on these rows): there every arm learned the verse after the verses the row shows before it. The other
  verses, which only the chrono arm learned after what the row shows, are reported apart. Statistic, floor and word as in K.
- K and Km together, on the verses both read (shown, as everything here):
  - Where the two rows show the same verses before a verse, the two readings hold one and the same example: a run's two losses
    should agree there, which checks the reading itself. The rest are the verses the two row sets cut differently.
  - What reading its own rows is worth to an arm, on the verses cut differently: for the canon arm, its loss on the plan's rows
    minus its loss on its own, less the same difference for the blocks arm of the same run number (to which both row sets are
    foreign); for the chrono arm, its loss on the canon's rows minus its loss on its own, less the same for blocks.
  - The plan against the canon with neither arm favoured: verse by verse the mean of the two contrasts (on the canon's rows, on
    the plan's rows); the rule's word, with the floor from the same mean in the two canon runs and in the two chrono runs.
  - Found by the check of K1m, after it had been read: the two row sets are not wholly foreign to the blocks arm. On the Old
    Testament verses cut differently, the blocks arm's own training row shows the same verses before the verse as the canon's
    row for 23% and 22% of them (its two runs) and as the plan's row for 19% and 22% (neither for 58% and 57%). So how the worth
    of its own rows divides between the two arms is less sure than the lines above say. The two arms' worths added together,
    and the mean of the two contrasts, do not use the blocks arm. Nothing computed was changed by this note.

Why "jump". R3's measure is log p(b after a) - log p(b after control): a verse b set after a verse from another book, once a
cross-referenced one (a), once an unrelated one from a's own book (the control). In the canon's order a model never meets a verse
that follows a verse from another book, except where one book ends; the plan's order and the shuffles each bring about 285 such
places. So an arm may differ on R3's two terms by how it takes the change of passage itself, before anything about the link.
Scoring b token by token shows where in the verse a difference sits: at its first tokens (the change of passage) or along it.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import whole_order as wo  # sets this round's folder for whole_bible and whole_probe
import whole_bible as wb
from bible import verses
from measure_base import in_venv, keep_running, load_model
from probe import MODELS, budget_for, scorer

HERE = Path(__file__).parent
OUT, ROUND4 = wo.OUT, wo.ROUND4
AFTER = OUT / "after"
RUNS = [("canon", True), ("chrono", False), ("blocks", False)]  # (arm, is it round 4's own run)


def jump_name(arm, recipe, seed, round4):
    return "base" if arm == "base" else ("r4_" if round4 else "") + wb.run_name(arm, recipe, seed)


def triples():
    """The 600 pairs of the links' set as whole_probe.texts lays them out: b after a, b after its control, b alone."""
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    bsb = verses("BSB")
    return [(bsb[i["a"]], bsb[i["b"]]) for i in S["w2"]] + [(bsb[i["control"]], bsb[i["b"]]) for i in S["w2"]] + [(None, bsb[i["b"]]) for i in S["w2"]]


def jump(args):
    """Each token's log-probability of b, in the three settings, at the final adapter and at the state after the Old Testament."""
    import torch
    items = triples()
    if args.limit:
        items = items[:args.limit]
    model_id, revision = MODELS[wb.KEY]
    torch.cuda.set_per_process_memory_fraction(0.95)
    name = jump_name(args.arm, args.recipe, args.seed, args.round4)
    if args.arm == "base":
        model, tok = load_model(model_id, revision, True, cpu_words=True)
        states = [("base", None)]
    else:
        d = (ROUND4 if args.round4 else OUT) / wb.run_name(args.arm, args.recipe, args.seed)
        t = json.loads((d / "train.json").read_text(encoding="utf-8"))
        assert not t["stop_note"] and not t.get("limit"), f"{name} is void or a trial"
        model, tok = load_model(model_id, revision, True, str(d / "adapter"), cpu_words=True)
        model.load_adapter(str(d / "adapter_ot"), adapter_name="ot")
        states = [("end", "default"), ("ot", "ot")]
    run = scorer(model, tok, budget_for(wb.KEY))
    out = {"name": name, "sets_sha256": wb.sha(OUT / "sets.json"), "limit": args.limit, "states": {}}
    t0 = time.time()
    for st, adapter in states:
        if adapter:
            model.set_adapter(adapter)
        with torch.inference_mode():
            r = run(items)
        out["states"][st] = {"lp": [x[2] for x in r]}
        print(name, st, f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    AFTER.mkdir(parents=True, exist_ok=True)
    path = AFTER / (f"jump_{name}.json" if not args.limit else f"jump_{name}_items{args.limit}.json")
    path.write_text(json.dumps(out), encoding="utf-8", newline="\n")


def kept_path(state, name, rows="canon"):
    """K's readings are of the canon's rows; Km's, of the plan's own."""
    return AFTER / f"kept{'' if rows == 'canon' else 'plan'}_{state}_{name}.json"


def kept(args):
    """K: the canon's own rows read verse by verse, nothing learned: Genesis to Malachi at the state after the Old Testament (K1,
    --state ot), or every row at the final adapter (K2, --state end). whole_order.nt's reading, on the rows already read.
    Km (--rows chrono): the same on the plan's own rows, up to the plan's own Old Testament mark or all of them."""
    import torch
    if (AFTER / "stop").exists():  # how a queue is ended after the run in hand: its next run reads nothing and the queue stops
        raise SystemExit("runs/order/after/stop is there: nothing read")
    d = (ROUND4 if args.round4 else OUT) / wb.run_name(args.arm, args.recipe, args.seed)
    t = json.loads((d / "train.json").read_text(encoding="utf-8"))
    assert not t["stop_note"] and not t.get("limit"), f"{d.name} is void or a trial"
    rows = wo.read_rows(args.rows)
    mark = json.loads(((ROUND4 if args.rows == "canon" else OUT) / "data.json").read_text(encoding="utf-8"))["marks"][args.rows]["ot"]
    folder, R = ("adapter", rows) if args.state == "end" else ("adapter_ot", rows[:mark])
    model_id, revision = MODELS[wb.KEY]
    torch.cuda.set_per_process_memory_fraction(0.95)
    model, tok = load_model(model_id, revision, True, str(d / folder), cpu_words=True)
    name = jump_name(args.arm, args.recipe, args.seed, args.round4)
    AFTER.mkdir(parents=True, exist_ok=True)
    path = kept_path(args.state, name if not args.limit else f"{name}_rows{args.limit}", args.rows)
    t0, res = time.time(), []
    with torch.inference_mode():
        for row in (R[:args.limit] if args.limit else R):
            ids, mask, labels = wb.encode(tok, row, torch)
            slices = wo.verse_tokens(tok, row)
            assert sum(len(s) for s in slices) == int((labels != -100).sum()), "the verses' tokens are not the tokens of the row's own verses"
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(input_ids=ids, attention_mask=mask)
            res += wo.verse_nats(torch, o.logits, ids, slices)
    print(name, args.state, len(res), "verses", f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    path.write_text(json.dumps({"name": name, "state": args.state, "adapter": folder, "rows": args.rows, "rows_sha256": wb.sha(wo.rows_path(args.rows)), "limit": args.limit, "verses": res}), encoding="utf-8", newline="\n")


def queue(kind, args):
    """Every reading of one kind not yet there, one process each; stops if the card is held by something else."""
    AFTER.mkdir(parents=True, exist_ok=True)
    if kind == "jump":
        todo = [("base", "all", 1, False, None)] + [(arm, recipe, seed, r4, None) for recipe in wb.RECIPES for arm, r4 in RUNS for seed in (1, 2)]
    else:  # the question asked (the plan against the canon) first, the shuffles after
        todo = [(arm, recipe, seed, r4, st) for st in args.states for arm, r4 in RUNS for recipe in wb.RECIPES for seed in (1, 2)]
    rows = getattr(args, "rows", "canon")
    for arm, recipe, seed, r4, st in todo:
        name = jump_name(arm, recipe, seed, r4)
        if (kept_path(st, name, rows) if st else AFTER / f"jump_{name}.json").exists():
            continue
        if not wb.card_free(str(AFTER / f"{kind}.log"), 90):
            print("the card is in use: stopped", flush=True)
            raise SystemExit(1)
        cmd = [sys.executable, "-B", str(HERE / "order_after.py"), kind, "--arm", arm, "--recipe", recipe, "--seed", str(seed)] + (["--round4"] if r4 else []) + (["--state", st, "--rows", rows] if st else [])
        print("===", time.strftime("%H:%M:%S"), " ".join(cmd[3:]), flush=True)
        code = subprocess.run(cmd).returncode
        print("=== exit", code, flush=True)
        if code:
            raise SystemExit(code)
    print(kind, "readings done", flush=True)


def clean_verses(rows="canon"):
    """For every verse in canon order: True if its row (the canon's, or the plan's own) holds no place where the plan breaks the
    canon's order after the row's first verse and up to it (among the verses the row carries as context or learns), so that
    every arm learned it after the verses the row shows before it."""
    from measure_base import ordered
    ids = ordered()[0]
    index = {v: i for i, v in enumerate(ids)}
    stream = [index[v] for row in wo.read_rows("chrono") for v in row["verses"]]
    assert sorted(stream) == list(range(len(ids))), "the plan's rows do not hold every verse once"
    starts = {j for i, j in enumerate(stream) if i == 0 or j != stream[i - 1] + 1} - {0}  # canon indices at which a run of the plan begins
    R = wo.read_rows(rows)
    order = stream if rows == "chrono" else [index[v] for row in R for v in row["verses"]]
    clean = np.zeros(len(ids), dtype=bool)
    k = 0
    for row in R:
        c = row["text"][:row["cut"]].count("\n")  # the verses the row carries as context: the c before its first in its own order
        assert c <= k
        broken = False
        for t, j in enumerate(order[k - c:k + len(row["verses"])]):
            broken = broken or (t > 0 and j in starts)
            if t >= c:
                clean[j] = not broken
        k += len(row["verses"])
    return ids, clean, len(starts)


def tables(args):
    """Everything below is shown, not read: no rule was fixed for it, and with two runs an arm a difference between two orders
    that holds in both runs and both recipes is a pattern to test in another round, not a finding."""
    from measure_base import ordered
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    ids = ordered()[0]
    nt_ids = ids[-len(D["fresh_nt"]):]
    chap = np.array([".".join(v.split(".")[:2]) for v in nt_ids])
    fresh = np.array(D["fresh_nt"], dtype=bool)
    apart = np.array(D["w2_apart"], dtype=bool)
    n = len(S["w2"])
    seed = lambda *k: np.random.default_rng([20261208] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])
    cell = lambda t, d=3: f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"
    recipes = list(wb.RECIPES)

    def boot(x, rng, draws=2000):  # items resampled
        x = np.asarray(x, dtype=float)
        m = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    def nt(arm, recipe, s, r4=False):
        v = json.loads((wo.NT / f"{'r4_' if r4 else ''}{wb.run_name(arm, recipe, s)}.json").read_text(encoding="utf-8"))["states"]["ot"]["verses"]
        return np.array([x[0] for x in v])
    base_nt = json.loads((OUT / "base_verses.json").read_text(encoding="utf-8"))["canon"]["verses"][-len(nt_ids):]
    base_loss, base_tok = np.array([x[0] for x in base_nt]), np.array([x[1] for x in base_nt])

    md = ["# Round 5 after the runs: what the differences are made of", "",
          "Generated by `order_after.py tables`. None of this is part of THE READING: each table was chosen after the results were seen, has no rule fixed in advance, "
          "and is shown, not read. Intervals are 95%, from resampling chapters (verses) or items (pairs, prose); they cover the choice of items, not the difference "
          "between one training and another.", ""]

    # 1. R1 beside the canon runs trained again, and by how hard base finds a verse
    md += ["## 1. The main reading (R1) beside the canon runs trained again in this round", "",
           "The report's canon columns are round 4's own runs. Here the same contrast against the canon runs trained again in this round from the same seeds and rows, "
           "on the claim's 7,641 verses; nats per verse; above zero, the first order left the verse more expected.", "",
           "| Recipe | contrast | against round 4's canon run: run 1, run 2 | against the canon run trained again: run 1, run 2 |", "|---|---|---|---|"]
    for recipe in recipes:
        for arm in ("chrono", "blocks"):
            a = [cell(wo.by_chapter((nt("canon", recipe, s, True) - nt(arm, recipe, s))[fresh], chap[fresh], seed("r1", recipe, arm, s, "r4"))) for s in (1, 2)]
            b = [cell(wo.by_chapter((nt("canon", recipe, s) - nt(arm, recipe, s))[fresh], chap[fresh], seed("r1", recipe, arm, s, "again"))) for s in (1, 2)]
            md.append(f"| {recipe} | {arm} against canon | {a[0]}, {a[1]} | {b[0]}, {b[1]} |")
    per_tok = base_loss / base_tok
    edges = np.quantile(per_tok[fresh], [0.2, 0.4, 0.6, 0.8])
    q = np.digitize(per_tok, edges)
    md += ["", "The same contrasts by how hard base finds the verse (fifths of base's loss per token on the claim's verses, easiest first), against round 4's canon runs; run 1, run 2:", "",
           "| Recipe | contrast | easiest fifth | second | third | fourth | hardest fifth |", "|---|---|---|---|---|---|---|"]
    for recipe in recipes:
        for arm in ("chrono", "blocks"):
            cells = []
            for k in range(5):
                m = fresh & (q == k)
                cells.append(", ".join(f"{(nt('canon', recipe, s, True) - nt(arm, recipe, s))[m].mean():+.2f}" for s in (1, 2)))
            md.append(f"| {recipe} | {arm} against canon | " + " | ".join(cells) + " |")

    # 2. the links' measure in its two terms
    def probe(arm, recipe, s):
        folder = ROUND4 if arm in ("base", "canon", "scrambled", "stories") else OUT
        name = "base" if arm == "base" else wb.run_name(arm, recipe, s)
        return json.loads((folder / "probe" / f"{name}.json").read_text(encoding="utf-8"))["scores"]
    body = lambda sc, k: np.array(sc[k]["nats"]) - np.array(sc[k]["last"])
    def terms(arm, recipe, s, state="end|1"):
        v = body(probe(arm, recipe, s)["base|1" if arm == "base" else state], "w2")
        return v[:n][apart], v[n:2 * n][apart], v[2 * n:][apart]
    md += ["", "## 2. The links' measure (R3) in its two terms", "",
           f"R3 is A minus C: the log-probability of b after its cross-referenced verse a (A), minus that of b after an unrelated verse from a's own book (C). "
           f"Final adapters in full, the {int(apart.sum())} pairs of the reading, a verse without its last token; N is b alone. Higher means more expected.", "",
           "| Recipe | arm and run | A: b after a | C: b after the control | N: b alone | A minus C |", "|---|---|---:|---:|---:|---:|"]
    A, C, N = terms("base", "all", 1)
    md.append(f"| both | base | {A.mean():+.2f} | {C.mean():+.2f} | {N.mean():+.2f} | {(A - C).mean():+.2f} |")
    for recipe in recipes:
        for arm in ("canon", "chrono", "blocks", "scrambled", "stories"):
            for s in ((1,) if arm == "stories" else (1, 2)):
                A, C, N = terms(arm, recipe, s)
                md.append(f"| {recipe} | {arm} {s} | {A.mean():+.2f} | {C.mean():+.2f} | {N.mean():+.2f} | {(A - C).mean():+.2f} |")
    md += ["", "Between the orders, same run number (pairs resampled):", "", "| Recipe | contrast | run | A | C | A minus C |", "|---|---|---|---|---|---|"]
    for recipe in recipes:
        for x, y in (("blocks", "canon"), ("blocks", "chrono"), ("chrono", "canon"), ("scrambled", "canon")):
            for s in (1, 2):
                X, Y = terms(x, recipe, s), terms(y, recipe, s)
                md.append(f"| {recipe} | {x} minus {y} | {s} | {cell(boot(X[0] - Y[0], seed('w2', recipe, x, y, s, 'A')), 2)} | {cell(boot(X[1] - Y[1], seed('w2', recipe, x, y, s, 'C')), 2)} | "
                          f"{cell(boot((X[0] - X[1]) - (Y[0] - Y[1]), seed('w2', recipe, x, y, s, 'AC')), 2)} |")
    md += ["", "The same A minus C at the state after the Old Testament (blocks minus canon, run 1, run 2): "
           + "; ".join(f"{recipe} " + ", ".join(cell(boot((terms("blocks", recipe, s, "ot|1")[0] - terms("blocks", recipe, s, "ot|1")[1])
                                                           - (terms("canon", recipe, s, "ot|1")[0] - terms("canon", recipe, s, "ot|1")[1]), seed("w2ot", recipe, s)), 2) for s in (1, 2)) for recipe in recipes) + "."]

    # 3. where in b the difference sits
    def lp(arm, recipe, s, state):
        f = AFTER / f"jump_{jump_name(arm, recipe, s, arm == 'canon')}.json"
        return json.loads(f.read_text(encoding="utf-8"))["states"][state]["lp"] if f.exists() else None
    bins = (("its first token", lambda t: t[:1]), ("tokens 2 and 3", lambda t: t[1:3]), ("the rest, without the last token", lambda t: t[3:-1]))
    if all(lp(a, r, s, "end") is not None for r in recipes for a, _ in RUNS for s in (1, 2)):
        md += ["", "## 3. Where in b the difference sits", "",
               "The same pairs scored again token by token (`order_after.py jump`), final adapters in full. For each part of b: the difference in its summed log-probability, "
               "one order minus the other, mean over the pairs (pairs resampled); run 1, run 2. A verse's first tokens are where a change of passage is met.", "",
               "| Recipe | contrast | setting | " + " | ".join(b for b, _ in bins) + " |", "|---|---|---|" + "---|" * len(bins)]
        for recipe in recipes:
            L = {(a, s): lp(a, recipe, s, "end") for a, _ in RUNS for s in (1, 2)}
            for x, y in (("blocks", "canon"), ("blocks", "chrono"), ("chrono", "canon")):
                for setting, off in (("b after a", 0), ("b after the control", n)):
                    cells = []
                    for bname, cut in bins:
                        cs = []
                        for s in (1, 2):
                            d = np.array([sum(cut(L[(x, s)][off + i])) - sum(cut(L[(y, s)][off + i])) for i in range(n)])[apart]
                            cs.append(cell(boot(d, seed("jump", recipe, x, y, setting, bname, s)), 2))
                        cells.append(", ".join(cs))
                    md.append(f"| {recipe} | {x} minus {y} | {setting} | " + " | ".join(cells) + " |")
    else:
        md += ["", "## 3. Where in b the difference sits", "", "Not read yet: `order_after.py jump-run` has not finished."]

    # 4. the state after the Old Testament on other text
    isnt = np.array([v.split(".")[0] in wo.CODES[39:] for v in S["other"]])
    ochap = np.array([".".join(v.split(".")[:2]) for v in S["other"]])
    md += ["", "## 4. The state after the Old Testament on other text", "",
           "The adapter state after the last Old Testament verse, in full, minus base: ordinary prose (300 texts), and 300 verses in the wording learned (BSB) and in two other "
           f"translations, each verse alone without its last token: {int((~isnt).sum())} Old Testament verses (read by then, in the BSB) and {int(isnt.sum())} New Testament verses (not yet read). "
           "Nats per text; run 1, run 2.", "",
           "| Recipe | text | canon minus base | chrono minus base | blocks minus base | chrono minus canon | blocks minus canon |", "|---|---|---|---|---|---|---|"]
    b0 = probe("base", "all", 1)["base|1"]
    rows = [("prose", "prose", None)] + [(f"{tr}, {part} verses", f"other_{tr}", m) for tr in ("BSB", "ESV", "KJV") for part, m in (("Old Testament", ~isnt), ("New Testament", isnt))]
    for recipe in recipes:
        P = {(a, s): probe(a, recipe, s)["ot|1"] for a in ("canon", "chrono", "blocks") for s in (1, 2)}
        for label, k, m in rows:
            val = (lambda sc: np.array(sc[k]["nats"])) if k == "prose" else (lambda sc: body(sc, k))
            pick = (lambda v: v) if m is None else (lambda v: v[m])
            minus = [", ".join(f"{pick(val(P[(a, s)]) - val(b0)).mean():+.2f}" for s in (1, 2)) for a in ("canon", "chrono", "blocks")]
            between = []
            for a in ("chrono", "blocks"):
                cs = []
                for s in (1, 2):
                    d = pick(val(P[(a, s)]) - val(P[("canon", s)]))
                    cs.append(cell(boot(d, seed("ot", recipe, k, label, a, s)) if m is None else wo.by_chapter(d, ochap[m], seed("ot", recipe, k, label, a, s)), 2))
                between.append(", ".join(cs))
            md.append(f"| {recipe} | {label} | " + " | ".join(minus) + " | " + " | ".join(between) + " |")
    # 5. K: what is kept of what was read
    kfile = lambda arm, recipe, s, st: AFTER / f"kept_{st}_{jump_name(arm, recipe, s, arm == 'canon')}.json"
    there = [st for st in ("ot", "end") if all(kfile(a, r, s, st).exists() for r in recipes for a, _ in RUNS for s in (1, 2))]
    md += ["", "## 5. K: what is kept of what was read", ""]
    if not there:
        md.append("Not read yet: `order_after.py kept-run` has not finished.")
    else:
        all_ids, clean, n_starts = clean_verses()
        achap = np.array([".".join(v.split(".")[:2]) for v in all_ids])
        book = np.array([wo.CODES.index(v.split(".")[0]) for v in all_ids])
        n_ot = D["old_testament_verses"]
        base_all = np.array([x[0] for x in json.loads((OUT / "base_verses.json").read_text(encoding="utf-8"))["canon"]["verses"]])
        index = {v: i for i, v in enumerate(all_ids)}
        def when(name):  # for every verse in canon order: its place in that arm's own pass
            pos = np.zeros(len(all_ids), dtype=int)
            for k, v in enumerate(v for row in wo.read_rows(name) for v in row["verses"]):
                pos[index[v]] = k
            return pos
        WHEN = {("canon", 1): np.arange(len(all_ids)), ("canon", 2): np.arange(len(all_ids)), ("chrono", 1): when("chrono"), ("chrono", 2): when("chrono"),
                ("blocks", 1): when("blocks"), ("blocks", 2): when("blocks_s2")}
        parts = (("Law", 0, 5), ("History", 5, 17), ("Poetry and Wisdom", 17, 22), ("Prophets", 22, 39), ("Gospels", 39, 43), ("Acts", 43, 44), ("Letters", 44, 65), ("Revelation", 65, 66))
        md += [f"Defined in `order_after.py` before any of these readings existed (see its opening). The canon's own rows, read verse by verse with nothing learned. Read on the "
               f"{int(clean.sum())} verses whose row holds none of the {n_starts} places where the plan breaks the canon's order before them; the other {int((~clean).sum())} apart. "
               "Each cell: the second order's loss on a verse minus the first's, nats per verse (95% interval, chapters resampled); above zero, the first order left the verse more expected. "
               "The canon columns are round 4's own runs.", ""]
        words = {}
        for state, title, upto in (("ot", "K1: the Old Testament, at the state after its last verse", n_ot), ("end", "K2: the whole Bible, at the final adapter", len(all_ids))):
            if state not in there:
                md += [f"### {title}", "", "Not read yet.", ""]
                continue
            sel = np.arange(len(all_ids)) < upto
            for recipe in recipes:
                L = {(a, s): np.array([x[0] for x in json.loads(kfile(a, recipe, s, state).read_text(encoding="utf-8"))["verses"]]) for a, _ in RUNS for s in (1, 2)}
                assert all(len(v) == upto for v in L.values()), "a kept file does not hold the state's verses"
                full = lambda a, s: np.concatenate([L[(a, s)], np.full(len(all_ids) - upto, np.nan)])
                md += [f"### {title}; recipe {recipe}", "", "| | verses | run 1 | run 2 | the rule's word |", "|---|---:|---|---|---|"]
                spread = {a: abs(float((full(a, 2) - full(a, 1))[sel & clean].mean())) for a, _ in RUNS}
                for x, y in wo.PAIRS:
                    floor = max(spread["canon"], spread["chrono"], spread["blocks"] if "blocks" in (x, y) else 0)
                    for label, m in (("the reading", sel & clean), ("the other verses (apart)", sel & ~clean)):
                        t = [wo.by_chapter((full(y, s) - full(x, s))[m], achap[m], seed("K", state, recipe, x, y, label, s)) for s in (1, 2)]
                        word = wo.differ(t[0], t[1], floor) if label == "the reading" else ""
                        if label == "the reading":
                            words[(state, recipe, x, y)] = word
                        md.append(f"| {x} against {y}, {label} | {int(m.sum())} | {cell(t[0])} | {cell(t[1])} | {word + f' (floor {floor:.3f})' if word else ''} |")
                md += ["", "Two runs of one arm on the reading's verses, run 1 against run 2: " + ", ".join(f"{a} {float((full(a, 2) - full(a, 1))[sel & clean].mean()):+.3f}" for a, _ in RUNS) + ".", "",
                       "Shown: each run against base on the reading's verses (above zero: the run expects the verse more than base does), and by part of the Bible.", "",
                       "| | " + " | ".join(f"{a} run {s}" for a, _ in RUNS for s in (1, 2)) + " |", "|---|" + "---|" * 6,
                       "| all the reading's verses | " + " | ".join(f"{float((base_all - full(a, s))[sel & clean].mean()):+.3f}" for a, _ in RUNS for s in (1, 2)) + " |"]
                for pname, b0, b1 in parts:
                    m = sel & clean & (book >= b0) & (book < b1)
                    if m.any():
                        md.append(f"| {pname} ({int(m.sum())}) | " + " | ".join(f"{float((base_all - full(a, s))[m].mean()):+.3f}" for a, _ in RUNS for s in (1, 2)) + " |")
                md += ["", "Shown: the same by when the arm itself read the verse, in fifths of its own pass up to the state (first read to last read):", "",
                       "| | first fifth | second | third | fourth | last fifth |", "|---|---|---|---|---|---|"]
                for a, _ in RUNS:
                    for s in (1, 2):
                        fifth = np.minimum(WHEN[(a, s)] * 5 // upto, 4)
                        md.append(f"| {a} run {s} | " + " | ".join(f"{float((base_all - full(a, s))[sel & clean & (fifth == k)].mean()):+.3f}" for k in range(5)) + " |")
                md.append("")
        md += ["Across the two recipes (a contrast has a result only where both give the same word):", ""]
        for state in there:
            for x, y in wo.PAIRS:
                w = [words[(state, r, x, y)] for r in recipes]
                say = lambda word: "not shown to differ" if word == "not shown" else f"{x} {'above' if word == 'above zero' else 'below'} {y}"
                md.append(f"- {'K1' if state == 'ot' else 'K2'}, {x} against {y}: " + (f"both recipes: {say(w[0])}." if len(set(w)) == 1 else "no result, the recipes disagree (" + ", ".join(f"{r}: {say(v)}" for r, v in zip(recipes, w)) + ")."))
    md += km_tables(D, ids, recipes, seed, cell)
    Path(getattr(args, "to", None) or OUT / "after.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


def km_tables(D, ids, recipes, seed, cell):
    """Section 6: Km, and K and Km together (see the opening). Losses are kept in canon order, nan where a state has not read."""
    N, n_ot = len(ids), D["old_testament_verses"]
    index = {v: i for i, v in enumerate(ids)}
    pfile = lambda a, r, s, st, rows: kept_path(st, jump_name(a, r, s, a == "canon"), rows)
    have = lambda st, rows: all(pfile(a, r, s, st, rows).exists() for r in recipes for a, _ in RUNS for s in (1, 2))
    md = ["", "## 6. Km: K on the plan's own rows", ""]
    if not any(have(st, "chrono") for st in ("ot", "end")):
        return md + ["Not read yet: `order_after.py kept-run --rows chrono` has not finished."]
    stream = np.array([index[v] for row in wo.read_rows("chrono") for v in row["verses"]])
    order = {"canon": np.arange(N), "chrono": stream}
    clean = {rows: clean_verses(rows)[1] for rows in ("canon", "chrono")}

    def before(rows):  # for every verse in canon order: how many verses its row shows before it
        out = np.zeros(N, dtype=int)
        for row in wo.read_rows(rows):
            c = row["text"][:row["cut"]].count("\n")
            for t, v in enumerate(row["verses"]):
                out[index[v]] = c + t
        return out
    both = clean["canon"] & clean["chrono"]
    same = both & (before("canon") == before("chrono"))  # clean in both and as many verses before it: the same verses, one example
    chap = np.array([".".join(v.split(".")[:2]) for v in ids])
    book = np.array([wo.CODES.index(v.split(".")[0]) for v in ids])
    BV = json.loads((OUT / "base_verses.json").read_text(encoding="utf-8"))
    base = {}
    for rows in ("canon", "chrono"):
        b = np.empty((N, 2))
        b[order[rows]] = np.array(BV[rows]["verses"], dtype=float)
        base[rows] = b
    assert (base["canon"][:, 1] == base["chrono"][:, 1]).all(), "a verse's tokens differ between the two row sets"

    def loaded(a, r, s, st, rows, upto):
        v = np.array(json.loads(pfile(a, r, s, st, rows).read_text(encoding="utf-8"))["verses"], dtype=float)
        assert len(v) == upto, "a kept file does not hold the state's verses"
        assert (v[:, 1] == base[rows][order[rows][:upto], 1]).all(), "a kept file's tokens are not base's"
        out = np.full(N, np.nan)
        out[order[rows][:upto]] = v[:, 0]
        return out
    parts = (("Law", 0, 5), ("History", 5, 17), ("Poetry and Wisdom", 17, 22), ("Prophets", 22, 39), ("Gospels", 39, 43), ("Acts", 43, 44), ("Letters", 44, 65), ("Revelation", 65, 66))
    ot = np.arange(N) < n_ot
    count = lambda mm: f"{int(mm.sum())} in the whole Bible (K2m), {int((mm & ot).sum())} of them in the Old Testament (K1m)"
    md += ["Defined in `order_after.py` after K1 had been read and before any of these readings existed (see its opening). K reads the canon's own rows, which the canon arm learned exactly "
           "as they stand; Km reads the plan's own rows, which the chrono arm learned as they stand. Read on the verses whose plan row holds no place where the plan breaks the canon's order "
           f"after the row's first verse and up to them: {count(clean['chrono'])}. The other verses are reported apart: {count(~clean['chrono'])}. Read by both K and Km: {count(both)}. "
           f"For some of these the two rows show the same verses before the verse (one example in both readings): {count(same)}; for the rest the rows are cut differently. "
           "Cells as in section 5: nats per verse, above zero the first order left the verse more expected.", ""]
    words = {}
    for st, title, upto in (("ot", "K1m: the Old Testament in the plan's rows, at the state after its last verse", n_ot), ("end", "K2m: the whole Bible in the plan's rows, at the final adapter", N)):
        if not have(st, "chrono"):
            md += [f"### {title}", "", "Not read yet.", ""]
            continue
        sel = np.arange(N) < upto
        assert sorted(stream[:upto]) == list(range(upto)), "the plan's rows up to the state are not the canon's verses up to it"
        for recipe in recipes:
            P = {(a, s): loaded(a, recipe, s, st, "chrono", upto) for a, _ in RUNS for s in (1, 2)}
            md += [f"### {title}; recipe {recipe}", "", "| | verses | run 1 | run 2 | the rule's word |", "|---|---:|---|---|---|"]
            m = sel & clean["chrono"]
            spread = {a: abs(float((P[(a, 2)] - P[(a, 1)])[m].mean())) for a, _ in RUNS}
            for x, y in wo.PAIRS:
                floor = max(spread["canon"], spread["chrono"], spread["blocks"] if "blocks" in (x, y) else 0)
                for label, mm in (("the reading", m), ("the other verses (apart)", sel & ~clean["chrono"])):
                    t = [wo.by_chapter((P[(y, s)] - P[(x, s)])[mm], chap[mm], seed("Km", st, recipe, x, y, label, s)) for s in (1, 2)]
                    word = wo.differ(t[0], t[1], floor) if label == "the reading" else ""
                    if word:
                        words[("Km", st, recipe, x, y)] = word
                    md.append(f"| {x} against {y}, {label} | {int(mm.sum())} | {cell(t[0])} | {cell(t[1])} | {word + f' (floor {floor:.3f})' if word else ''} |")
            md += ["", "Two runs of one arm on the reading's verses, run 1 against run 2: " + ", ".join(f"{a} {float((P[(a, 2)] - P[(a, 1)])[m].mean()):+.3f}" for a, _ in RUNS) + ".", "",
                   "Shown: each run against base on the reading's verses (base read in the same rows), and by part of the Bible.", "",
                   "| | " + " | ".join(f"{a} run {s}" for a, _ in RUNS for s in (1, 2)) + " |", "|---|" + "---|" * 6,
                   "| all the reading's verses | " + " | ".join(f"{float((base['chrono'][:, 0] - P[(a, s)])[m].mean()):+.3f}" for a, _ in RUNS for s in (1, 2)) + " |"]
            for pname, b0, b1 in parts:
                mp = m & (book >= b0) & (book < b1)
                if mp.any():
                    md.append(f"| {pname} ({int(mp.sum())}) | " + " | ".join(f"{float((base['chrono'][:, 0] - P[(a, s)])[mp].mean()):+.3f}" for a, _ in RUNS for s in (1, 2)) + " |")
            md.append("")
            if not have(st, "canon"):
                md += ["K's own reading at this state is not there yet, so the two are not set together.", ""]
                continue
            C = {(a, s): loaded(a, recipe, s, st, "canon", upto) for a, _ in RUNS for s in (1, 2)}
            mb, ms, mx = sel & both, sel & same, sel & both & ~same
            md += [f"K and Km together, recipe {recipe}, on the {int(mb.sum())} verses both read: {int(ms.sum())} with the same verses before them in both rows, {int(mx.sum())} cut differently.", "",
                   "The same example read twice (a run's loss on the plan's row minus its loss on the canon's row, where both rows show the same verses before the verse; it should be near zero): "
                   + ", ".join(f"{a} {s}: {float((P[(a, s)] - C[(a, s)])[ms].mean()):+.4f} (mean size {float(np.abs(P[(a, s)] - C[(a, s)])[ms].mean()):.4f})" for a, _ in RUNS for s in (1, 2))
                   + f"; base {float((base['chrono'][:, 0] - base['canon'][:, 0])[ms].mean()):+.4f} (mean size {float(np.abs(base['chrono'][:, 0] - base['canon'][:, 0])[ms].mean()):.4f}).", "",
                   "On the verses the two row sets cut differently: each run against base (base read in the same rows).", "",
                   "| | base's own loss | " + " | ".join(f"{a} run {s}" for a, _ in RUNS for s in (1, 2)) + " |", "|---|---|" + "---|" * 6]
            for rows, L, label in (("canon", C, "on the canon's rows"), ("chrono", P, "on the plan's rows")):
                md.append(f"| {label} | {float(base[rows][mx, 0].mean()):.3f} | " + " | ".join(f"{float((base[rows][:, 0] - L[(a, s)])[mx].mean()):+.3f}" for a, _ in RUNS for s in (1, 2)) + " |")
            md += ["", "What reading its own rows is worth to an arm (its loss on the other rows minus its loss on its own, less the same difference for the blocks run of the same number; "
                   "above zero, the arm does better on its own rows); run 1, run 2:", "",
                   "| | verses | canon arm | chrono arm |", "|---|---:|---|---|"]
            own = {"canon": lambda s: (P[("canon", s)] - C[("canon", s)]) - (P[("blocks", s)] - C[("blocks", s)]),
                   "chrono": lambda s: (C[("chrono", s)] - P[("chrono", s)]) - (C[("blocks", s)] - P[("blocks", s)])}
            for label, mm in (("cut differently", mx), ("the same verses before (a check: near zero)", ms)):
                md.append(f"| {label} | {int(mm.sum())} | " + " | ".join(", ".join(cell(wo.by_chapter(own[a](s)[mm], chap[mm], seed("own", st, recipe, a, label, s))) for s in (1, 2)) for a in ("canon", "chrono")) + " |")
            on_c = lambda s: C[("canon", s)] - C[("chrono", s)]  # chrono against canon, on the canon's rows
            on_p = lambda s: P[("canon", s)] - P[("chrono", s)]
            mid = lambda s: (on_c(s) + on_p(s)) / 2
            level = lambda a, s: (C[(a, s)] + P[(a, s)]) / 2
            floor = max(abs(float((level(a, 2) - level(a, 1))[mb].mean())) for a in ("canon", "chrono"))
            t = [wo.by_chapter(mid(s)[mb], chap[mb], seed("mid", st, recipe, s)) for s in (1, 2)]
            words[("mid", st, recipe)] = wo.differ(t[0], t[1], floor)
            md += ["", "The plan against the canon (chrono against canon):", "", "| | verses | run 1 | run 2 | the rule's word |", "|---|---:|---|---|---|"]
            for label, f, mm in (("on the canon's rows (K)", on_c, mb), ("on the plan's rows (Km)", on_p, mb)):
                md.append(f"| {label} | {int(mm.sum())} | " + " | ".join(cell(wo.by_chapter(f(s)[mm], chap[mm], seed("tog", st, recipe, label, s))) for s in (1, 2)) + " | |")
            md.append(f"| with neither arm favoured: the mean of the two | {int(mb.sum())} | {cell(t[0])} | {cell(t[1])} | {words[('mid', st, recipe)]} (floor {floor:.3f}) |")
            for label, mm in (("the same, where both rows show the same verses before the verse", ms), ("the same, where the rows are cut differently", mx)):
                md.append(f"| {label} | {int(mm.sum())} | " + " | ".join(cell(wo.by_chapter(mid(s)[mm], chap[mm], seed("tog", st, recipe, label, s))) for s in (1, 2)) + " | |")
            md.append("")
    say = lambda word, x, y: "not shown to differ" if word == "not shown" else f"{x} {'above' if word == 'above zero' else 'below'} {y}"
    md += ["Across the two recipes (a contrast has a result only where both give the same word):", ""]
    for st in ("ot", "end"):
        tag = "K1m" if st == "ot" else "K2m"
        for x, y in wo.PAIRS:
            if all(("Km", st, r, x, y) in words for r in recipes):
                w = [words[("Km", st, r, x, y)] for r in recipes]
                md.append(f"- {tag}, {x} against {y}: " + (f"both recipes: {say(w[0], x, y)}." if len(set(w)) == 1 else "no result, the recipes disagree (" + ", ".join(f"{r}: {say(v, x, y)}" for r, v in zip(recipes, w)) + ")."))
        if all(("mid", st, r) in words for r in recipes):
            w = [words[("mid", st, r)] for r in recipes]
            md.append(f"- {tag[:2]} and {tag} together, the plan against the canon with neither arm favoured: "
                      + (f"both recipes: {say(w[0], 'chrono', 'canon')}." if len(set(w)) == 1 else "no result, the recipes disagree (" + ", ".join(f"{r}: {say(v, 'chrono', 'canon')}" for r, v in zip(recipes, w)) + ")."))
    return md


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jump")
    j.add_argument("--arm", required=True, choices=("base", "canon", "chrono", "blocks"))
    j.add_argument("--recipe", choices=wb.RECIPES, default="all")
    j.add_argument("--seed", type=int, default=1)
    j.add_argument("--round4", action="store_true", help="round 4's own run of that name")
    j.add_argument("--limit", type=int, default=0, help="items, for a trial")
    j.set_defaults(fn=jump)
    sub.add_parser("jump-run").set_defaults(fn=lambda a: queue("jump", a))
    k = sub.add_parser("kept")
    k.add_argument("--arm", required=True, choices=("canon", "chrono", "blocks"))
    k.add_argument("--recipe", required=True, choices=wb.RECIPES)
    k.add_argument("--seed", type=int, default=1)
    k.add_argument("--round4", action="store_true", help="round 4's own run of that name")
    k.add_argument("--state", required=True, choices=("ot", "end"), help="ot: the Old Testament at the state after it (K1); end: every row at the final adapter (K2)")
    k.add_argument("--rows", choices=("canon", "chrono"), default="canon", help="canon: the canon's own rows (K); chrono: the plan's own rows (Km)")
    k.add_argument("--limit", type=int, default=0, help="rows, for a trial")
    k.set_defaults(fn=kept)
    kr = sub.add_parser("kept-run")
    kr.add_argument("--states", nargs="+", default=["ot", "end"], choices=("ot", "end"))
    kr.add_argument("--rows", choices=("canon", "chrono"), default="canon")
    kr.set_defaults(fn=lambda a: queue("kept", a))
    tb = sub.add_parser("tables")
    tb.add_argument("--to", help="where to write, for a trial; runs/order/after.md if not given")
    tb.set_defaults(fn=tables)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
