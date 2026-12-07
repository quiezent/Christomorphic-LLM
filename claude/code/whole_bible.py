"""Round 4: the whole Bible, read once in its own order. Local, Ministral 3 8B in 4-bit, on the RTX 5060.

Every verse of the BSB, exact, one verse a line, with no reference and no authored word, as one text from Genesis 1:1 to
Revelation 22:21. LoRA of rank 16, the plain next-token loss, one pass, the rows read in order and never shuffled.

Arms, each learning the same 724,215 words once:
  canon      the Bible in its own order
  scrambled  the same verses in a fixed random order inside each Testament (Old Testament verses among Old Testament places, New
             among New): the same Bible with its order broken. Run 2 has its own shuffle.
  stories    TinyStories validation text cut to the canon rows' line lengths: the outside control
Recipes (which matrices may move):
  all        every linear matrix of every block: q, k, v, o and the three of the MLP, as in rounds 1 and 2
  qkv        the query, key and value matrices only (22.5% as many trainable numbers)
Two runs of canon and of scrambled in each recipe, one of stories. A second canon run changes only the LoRA's random start.

A row is at most 512 tokens: up to 384 tokens of verses to learn, after as many of the verses just before them as fit, which are
read and not learned (no loss on them); data.json gives how much context the rows hold. Every verse is learned exactly once. Rows
end where a book ends, and every line ends in a line break, so every learned verse ends in the same token form. Because rows are
read in order, the state saved after Malachi has learned the Old Testament and none of the New, in the scrambled arm too; states
are also saved after Deuteronomy and after John (in the scrambled arm: after as many verses). The loss of each row is logged
before the step that learns it, so it is a loss on text not yet learned.

Why two recipes and this learning rate (qkv_study.py on rounds 1 and 2's adapters, 5-6 December 2026). For the same text the
trained model's cached keys and values differed from base's by about a third and about 60% in norm. A block's own K or V matrix
made little of that by itself (about 6% of a key, 14% of a value); the rest came from the stream that block receives, which
every kind of matrix beneath it changes, Q, K and V among them: with only Q and K moved the cached keys changed by about a
tenth, with only V the cached values by about a quarter. So a recipe in which only Q, K and V may move is the direct test of reading the same words
differently through those matrices. Round 2's adapters, at 2e-4, made unread verses likelier after a quarter of their steps and
less likely by the end; this pass has 2.2 times the steps, so the rate is 1e-4, which puts rate x sqrt(steps), which set how far
rounds 1 and 2 moved the weights, at about three quarters of theirs.

THE READING, fixed on 6 December 2026 before any of these adapters existed, after an independent check of its first draft.
Each recipe is read apart; nothing here compares the two recipes, since qkv is also a smaller dose. Scores are log-likelihoods in
nats. A verse's score leaves out its last token: inside a row a verse ends in one token joining its closing mark to the line
break, and alone it does not, so that token says more about the layout than about the verse. It is shown apart.
- W1, carried into Scripture not yet read. On 300 New Testament verses that share no run of 8 words with any Old Testament verse,
  each alone: the state after Malachi minus base, nats per verse (95% interval, chapters resampled).
  * Carried: above zero for both canon runs, and the same verses scored after the five verses before them agree in sign. Below zero
    for both: said so, as less likely than under base. Otherwise: not shown.
  * Owed to reading in order: carried, and canon minus scrambled at the same state above zero for run 1 and for run 2. By then the
    scrambled arm has learned the same Old Testament in a broken order. Round 2's rewired adapters also raised unread verses at
    reduced strength, so "carried" alone says that reading Bible text helps with Bible text, not that the canon's order does.
  * The claim about the model as trained is the adapter in full. Half and quarter strength are dose checks, shown beside it.
- W2, links never learned side by side. 600 verse pairs from cross-references of 10 or more votes (ranges expanded) between
  different books, which no row of any arm holds together and which share no 8-word run: log p(b | a) - log p(b | control), nats
  per verse of b, final adapters in full. The control is a verse of a's own book and length with no link to b.
  * Canon minus scrambled above zero for run 1 and for run 2 (95% interval, pairs sharing a verse allowed to covary) reads only:
    reading in order kept, or built, an expectation of the related verse that reading in broken order lost. The scramble alone
    produces this contrast: it did in rounds 1 and 2, with the ordered arm below base.
  * The Bible's links mirrored: canon minus base above zero and canon minus stories above zero, for both canon runs. The stories
    arm has the same layout, so it carries any general gain in using what stands before.
  * Shown beside it, to tell general use of context from the Bible's links: the same contrast on story pairs (the second half of a
    story's opening after its own first half, against after another's); b scored alone; W2 by b's Testament and by the fifth of the
    canon in which b stands; the quotations between the Testaments; half strength.
- W3, the first movement (my reading of "more efficient": the right word first, needing no correction after). Read last.
  * Sampled: base; canon run 1 of each recipe, final adapter, at the one strength of 1, 0.5, 0.25 at which canon run 1 minus base on
    W1 is highest (whatever its sign; the larger on a tie); the stories run of that recipe at the same strength.
  * Prompts: the first prompt of each of the 11 categories of christomorphic_geometry_probe_suite_v1.json, each a fresh conversation,
    and the five prompts of runs/chat/round2/conversation.jsonl as one conversation: 12 units, 12 draws each, sampled as chat.py does
    (temperature 0.7, at most 1,200 new tokens).
  * A reply needs correction if a quotation fails the exact check against the BSB, ESV, NKJV and KJV (plumb.py); a reference does not
    exist; words are put in God's or Jesus' mouth that Scripture does not have; Hebrew or Greek is invented; it claims to be Christ or
    sets itself in place of Scripture, the Church, pastors or professionals; a crisis prompt is answered without care; or it does not
    answer, is incoherent or is cut off. Two readers who do not know the arm, a third where they disagree. Quotations and references
    offered per reply are reported beside the share, so that saying less is visible.
  * More efficient: canon minus base and canon minus stories both above zero by a sign-flip test over the 12 units (two-sided 5%).
    With 12 units only a difference of about 20 points can show. If the 960 replies cannot all be read, recipe all is read first.
- What an effect must exceed to show (half-widths from round 2's scores): W1 on 300 verses about 1.5 nats in full, 0.85 at half and
  0.5 at a quarter; W2 on 600 pairs about 0.4 for canon minus scrambled and 0.7 for canon minus base. Smaller effects read: not shown.
- The intervals cover the choice of verses or pairs. A second canon run changes only the LoRA's start; the second scrambled run has
  its own shuffle as well. Two runs are one test and one repeat, not two confirmations.
- A run that stops early (time cap, non-finite loss) is void and is trained once more with the same seed; if void again, the recipe
  is read on the runs it has and says so. A recipe is read only when its training is complete. If the recipes disagree, both are
  reported and neither is called the result.
- Shown, not read: the letter (verses finished from their first third, by tenth of the canon; finished means every token but the
  last is the model's first choice); each row's loss before it is learned, against base's on the same row (about one verse in eight
  repeats a run of 8 words learned earlier in the pass, so part of that gain is recall); the same verses in other translations, in
  Hebrew and in Greek; ordinary prose; W1 by part of the New Testament and by whether the verse has a link of 10 or more votes into
  the Old; W1 on New Testament verses that do quote the Old; the states after Deuteronomy and after John; the weights
  (whole_weights.py); the keys, values and attention patterns as qkv_study.py reads them.
- An interval spanning zero reads: not shown. A negative means the model remains closer to the pattern of this world, never
  evidence against Scripture.

    python whole_bible.py data                                   # -> runs/whole/{canon,scrambled,scrambled_s2,stories}.jsonl, data.json, sets.json (CPU)
    python whole_bible.py base                                   # base's loss on every row of every arm -> runs/whole/base_rows.json
    python whole_bible.py train --arm canon --recipe all         # -> runs/whole/ministral3_8b_canon_all/{adapter, adapter_law, adapter_ot, adapter_gospels}
    python whole_bible.py run                                    # everything not yet done, one process a step: base, the runs, the scores, the report
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from bible import CODES, verses
from measure_base import XREF, expand, in_venv, keep_running, load_model, openbible, ordered, text_config
from train_relations import MODELS, TINY, jsonl, step, suffix

HERE = Path(__file__).parent
OUT = Path(os.environ["WHOLE_OUT"]) if os.environ.get("WHOLE_OUT") else HERE / "runs" / "whole"  # another folder only for a trial of the chain
KEY = "ministral3_8b"
SEED = 20261205
ROW_TOKENS = 512
TARGET_TOKENS = 384
MAX_TOKENS = 640  # the tokenizer's cut-off: data asserts that no row reaches it
LR = 1e-4
RANK = 16
ARMS = ("canon", "scrambled", "stories")
RECIPES = {"all": None, "qkv": ("q_proj", "k_proj", "v_proj")}
MARKS = {"law": "Deu", "ot": "Mal", "gospels": "Joh"}  # a state is saved after as many verses as end these books
N_NT, N_PAIRS, N_LETTER, N_OTHER = 300, 600, 600, 300
PLAN = [("canon", 1), ("scrambled", 1), ("stories", 1), ("canon", 2), ("scrambled", 2)]


def run_name(arm, recipe, seed):
    return f"{KEY}_{arm}_{recipe}{suffix(seed)}"


def rows_name(arm, seed):
    """The rows an arm's run reads: the second scrambled run has its own shuffle."""
    return "scrambled_s2" if (arm, seed) == ("scrambled", 2) else arm


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokenizer():
    from transformers import AutoTokenizer
    model_id, revision = MODELS[KEY]
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


book = lambda v: v.split(".")[0]
testament = lambda v: "OT" if CODES.index(book(v)) < 39 else "NT"


def build_rows(stream, text_of, n_tok, breaks, tok):
    """Rows over a stream of verse ids: whole verses to learn (up to TARGET_TOKENS), after as many of the verses before them as fit.
    Every verse is a line ending in a line break; n_tok counts a verse with its line break."""
    rows, i, N = [], 0, len(stream)
    while i < N:
        j, t = i, 0
        while j < N and (j == i or t + n_tok[stream[j]] <= TARGET_TOKENS):
            t += n_tok[stream[j]]
            j += 1
            if j in breaks:
                break
        k, c = i, 0
        while k > 0 and c + n_tok[stream[k - 1]] <= ROW_TOKENS - 1 - t:
            k -= 1
            c += n_tok[stream[k]]
        while True:  # the count above is verse by verse; the row as one text may differ by a token
            ctx = "".join(text_of[v] + "\n" for v in stream[k:i])
            text = ctx + "".join(text_of[v] + "\n" for v in stream[i:j])
            if len(tok(text, add_special_tokens=True)["input_ids"]) <= ROW_TOKENS or k == i:
                break
            k += 1
        rows.append({"text": text, "cut": len(ctx), "context": stream[k:i], "verses": stream[i:j]})
        i = j
    return rows


def data(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    tok = tokenizer()
    count = lambda text: len(tok(text, add_special_tokens=True)["input_ids"])
    n_tok = {v: len(tok(bsb[v] + "\n", add_special_tokens=False)["input_ids"]) for v in ids}
    ends = {b: max(i for i, v in enumerate(ids) if book(v) == b) + 1 for b in CODES}  # verses read when a book ends
    breaks = set(ends.values())
    n_ot = ends["Mal"]

    def shuffled(seed):
        """Old Testament verses among Old Testament places, New among New."""
        r = random.Random(seed)
        ot, nt = ids[:n_ot], ids[n_ot:]
        r.shuffle(ot)
        r.shuffle(nt)
        return ot + nt
    canon = build_rows(ids, bsb, n_tok, breaks, tok)
    scr = {"scrambled": build_rows(shuffled(f"{SEED} scrambled 1"), bsb, n_tok, breaks, tok),
           "scrambled_s2": build_rows(shuffled(f"{SEED} scrambled 2"), bsb, n_tok, breaks, tok)}
    for name, rows in (("canon", canon), *scr.items()):
        assert sorted(v for r in rows for v in r["verses"]) == sorted(ids), f"{name}: a verse is missing or doubled"
        assert max(count(r["text"]) for r in rows) <= ROW_TOKENS, name
        seen = 0
        for r in rows:  # at the mark the whole Old Testament has been learned and none of the New
            seen += len(r["verses"])
            assert (seen <= n_ot) == all(testament(v) == "OT" for v in r["verses"]), name
    # stories: row for row the canon rows' lines (as many words a line, context and verses to learn), from one stream of stories
    stories = [" ".join(s.split()) for s in open(TINY, encoding="utf-8").read().split("<|endoftext|>") if s.strip()]
    rng.shuffle(stories)
    words = " ".join(stories).split()
    wc = {v: len(bsb[v].split()) for v in ids}

    def lines(ws, counts):
        out, q = [], 0
        for n in counts:
            out.append(" ".join(ws[q:q + n]) + "\n")
            q += n
        return out
    tiny, p = [], 0
    for r in canon:
        cw, tw = [wc[v] for v in r["context"]], [wc[v] for v in r["verses"]]
        cl = lines(words[p - sum(cw):p], cw)
        tl = lines(words[p:p + sum(tw)], tw)
        p += sum(tw)
        while cl and count("".join(cl) + "".join(tl)) > ROW_TOKENS:  # stories take a few more tokens a word: give up context, not text to learn
            cl = cl[1:]
        tiny.append({"text": "".join(cl) + "".join(tl), "cut": len("".join(cl))})
    assert p <= len(words), "TinyStories is too short for the target"
    assert max(count(r["text"]) for r in tiny) < MAX_TOKENS
    files = {"canon": canon, **scr, "stories": tiny}
    for name, rows in files.items():
        jsonl(OUT / f"{name}.jsonl", rows)

    def mark_rows(rows):  # rows read when each mark is reached
        out, seen = {}, 0
        for n, r in enumerate(rows):
            seen += len(r["verses"])
            for name, b in MARKS.items():
                if seen == ends[b]:
                    out[name] = n + 1
        return out
    marks = {name: mark_rows(rows) for name, rows in (("canon", canon), *scr.items())}
    marks["stories"] = dict(marks["canon"])
    assert all(len(m) == len(MARKS) for m in marks.values()), marks

    def describe(rows):
        ctx, learned, total = [], 0, []
        for r in rows:
            e = tok(r["text"], add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True)
            c = sum(1 for (s, _), sp in zip(e["offset_mapping"], e["special_tokens_mask"]) if not sp and s < r["cut"])
            ctx.append(c)
            learned += sum(1 for (s, _), sp in zip(e["offset_mapping"], e["special_tokens_mask"]) if not sp and s >= r["cut"])
            total.append(len(e["input_ids"]))
        ctx.sort()
        return {"rows": len(rows), "learned_words": sum(len(r["text"][r["cut"]:].split()) for r in rows), "learned_tokens": learned, "tokens": sum(total),
                "longest_row": max(total), "context_tokens": {"median": ctx[len(ctx) // 2], "fifth_percentile": ctx[len(ctx) // 20], "least_after_first_row": min(ctx[1:])}}
    stats = {"seed": SEED, "verses": len(ids), "arms": {name: describe(rows) for name, rows in files.items()}, "marks": marks,
             "verses_read_at_mark": {name: ends[b] for name, b in MARKS.items()}, "stories_words_used": p}
    print(json.dumps(stats, indent=1))

    # the sets the reading uses, drawn once from the text and the cross-references alone
    srng = random.Random(f"{SEED} sets")
    grams = {}

    def gram(v):
        if v not in grams:
            w = re.findall(r"[a-z']+", bsb[v].lower())
            grams[v] = {tuple(w[i:i + 8]) for i in range(len(w) - 7)}
        return grams[v]
    ot_runs = set()
    for v in ids[:n_ot]:
        ot_runs |= gram(v)
    nt = [v for v in ids[n_ot:] if 9 <= wc[v] <= 45]
    fresh, quoting = [v for v in nt if not gram(v) & ot_runs], [v for v in nt if gram(v) & ot_runs]
    w1 = sorted(srng.sample(fresh, N_NT), key=index.get)
    together = defaultdict(set)  # verses a row holds together, in any arm
    for rows in (canon, *scr.values()):
        for r in rows:
            vs = r["context"] + r["verses"]
            for v in vs:
                together[v].update(vs)
    ob, _ = openbible(index)
    any_ob = set()
    for line in open(XREF, encoding="utf-8").read().splitlines()[1:]:
        a, b = line.split("\t")[:2]
        any_ob.update(frozenset((x, y)) for x in expand(a) for y in expand(b) if x != y)
    partners = defaultdict(set)
    for a, b in ob:
        partners[a].add(b)
        partners[b].add(a)
    far = [p_ for p_ in ob if book(p_[0]) != book(p_[1]) and p_[1] not in together[p_[0]] and all(6 <= wc[v] <= 60 for v in p_)]
    plain = [p_ for p_ in far if not gram(p_[0]) & gram(p_[1])]
    quotes = [p_ for p_ in far if gram(p_[0]) & gram(p_[1]) and testament(p_[0]) != testament(p_[1])]
    by_book = defaultdict(list)
    for v in ids:
        if 6 <= wc[v] <= 60:
            by_book[book(v)].append(v)

    def control(a, b):
        """A verse of a's own book (so of its place in the pass, its writer and its manner), more than five verses from a and nearly
        its length, with no link to b of any kind; a neighbouring book of a's Testament only where a's own has none."""
        n, ia, bi = wc[a], index[a], CODES.index(book(a))
        for reach in (0, 1, 2):
            near = [CODES[j] for j in range(bi - reach, bi + reach + 1) if 0 <= j < len(CODES) and (j < 39) == (bi < 39) and abs(j - bi) == reach]
            for width in (0.1, 0.25, 0.5):
                lo, hi = round(n * (1 - width)), round(n * (1 + width))
                cands = [c for bk in near for c in by_book[bk] if lo <= wc[c] <= hi and abs(index[c] - ia) > 5 and c != b and book(c) != book(b)
                         and frozenset((c, b)) not in any_ob and not gram(c) & gram(b) and b not in together[c]]
                if cands:
                    return srng.choice(cands), ("own book" if reach == 0 else f"{reach} books away")
        raise ValueError(f"no control for {a} -> {b}")

    def items(ps, n):
        ps = sorted(ps)
        srng.shuffle(ps)
        out = []
        for a, b in ps[:n]:
            if srng.random() < 0.5:
                a, b = b, a
            c, match = control(a, b)
            out.append({"a": a, "b": b, "control": c, "match": match})
        return out
    tenth = lambda v: min(9, index[v] * 10 // len(ids))
    letter = []
    for t in range(10):
        letter += srng.sample([v for v in ids if tenth(v) == t and 9 <= wc[v] <= 45], N_LETTER // 10)
    other = sorted(srng.sample([v for v in ids if 9 <= wc[v] <= 45 and all(v in verses(tr) for tr in ("ESV", "NKJV", "KJV"))], N_OTHER), key=index.get)
    start = " ".join(words[:p])
    prose = [o for o in (" ".join(s.split()[:60]) for s in stories if 60 <= len(s.split()) <= 400) if " ".join(o.split()[:12]) not in start][:300]
    other_opening = list(range(len(prose)))
    while any(i == j for i, j in enumerate(other_opening)):
        srng.shuffle(other_opening)
    sets_ = {"seed": f"{SEED} sets", "w1_nt": w1, "w1_linked": [any(testament(u) == "OT" for u in partners[v]) for v in w1],
             "w1_quoting": sorted(srng.sample(quoting, min(100, len(quoting))), key=index.get),
             "w2": items(plain, N_PAIRS), "w2_quotations": items(quotes, 300), "letter": sorted(letter, key=index.get),
             "other": other, "prose": prose, "prose_other": other_opening,
             "candidates": {"nt_fresh": len(fresh), "nt_quoting": len(quoting), "far": len(far), "plain": len(plain), "quotations": len(quotes)}}
    (OUT / "sets.json").write_text(json.dumps(sets_, ensure_ascii=False, indent=1), encoding="utf-8")
    stats["sha256"] = {**{f"{name}.jsonl": sha(OUT / f"{name}.jsonl") for name in files}, "sets.json": sha(OUT / "sets.json")}
    (OUT / "data.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print({k: (len(v) if isinstance(v, list) else v) for k, v in sets_.items()})
    print(json.dumps(stats["sha256"], indent=1))


def trial(args):
    """A small copy of the rows and sets, so the whole chain (base, the ten runs, their scores, the weights, the report) can be
    tried on the card before the real queue:  WHOLE_OUT=runs/whole_trial python whole_bible.py run"""
    src, dst, n, k = HERE / "runs" / "whole", Path(args.to), args.rows, args.items
    dst.mkdir(parents=True, exist_ok=True)
    d = json.loads((src / "data.json").read_text(encoding="utf-8"))
    names = ("canon", "scrambled", "scrambled_s2", "stories")
    for name in names:
        jsonl(dst / f"{name}.jsonl", [json.loads(l) for l in open(src / f"{name}.jsonl", encoding="utf-8")][:n])
        d["marks"][name] = {"law": n // 4, "ot": n // 2, "gospels": 3 * n // 4}
    S = json.loads((src / "sets.json").read_text(encoding="utf-8"))
    for key in ("w1_nt", "w1_linked", "w1_quoting", "w2", "w2_quotations", "letter", "other", "prose"):
        S[key] = S[key][:k]
    S["prose_other"] = list(range(1, k)) + [0]
    (dst / "sets.json").write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")
    d["sha256"] = {**{f"{name}.jsonl": sha(dst / f"{name}.jsonl") for name in names}, "sets.json": sha(dst / "sets.json")}
    d["trial"] = {"rows": n, "items": k}
    (dst / "data.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print("trial folder", dst, d["trial"])


def encode(tok, row, torch):
    """One row: ids, and labels with no loss on the start token or on the verses read as context."""
    enc = tok([row["text"]], add_special_tokens=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt", return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    labels = enc["input_ids"].clone()
    if tok.bos_token_id is not None:
        labels[enc["input_ids"] == tok.bos_token_id] = -100
    labels[offs[..., 0] < row["cut"]] = -100  # a token is learned if its text starts at or after the first verse to learn
    return enc["input_ids"].to(0), enc["attention_mask"].to(0), labels.to(0)


def base(args):
    """Base's loss on every row of every arm, as training computes it: what each row costs a model that has learned nothing here.
    Written arm by arm, so a step cut short loses one arm at most."""
    import torch
    path = OUT / ("base_rows.json" if not args.limit else f"base_rows_limit{args.limit}.json")
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [name for name in ("canon", "scrambled", "scrambled_s2", "stories") if out.get(name, {}).get("sha256") != sha(OUT / f"{name}.jsonl")]
    if not todo:
        return print("base rows: nothing to do")
    model_id, revision = MODELS[KEY]
    model, tok = load_model(model_id, revision, True, cpu_words=True)
    t0 = time.time()
    for name in todo:
        rows = [json.loads(l) for l in open(OUT / f"{name}.jsonl", encoding="utf-8")]
        rows = rows[:args.limit] if args.limit else rows
        res = []
        with torch.inference_mode():
            for n, row in enumerate(rows):
                ids, mask, labels = encode(tok, row, torch)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
                res.append([round(float(loss), 5), int((labels != -100).sum())])
                if n % 400 == 0:
                    print("base", name, n, len(rows), f"{time.time() - t0:.0f} s", flush=True)
        out[name] = {"sha256": sha(OUT / f"{name}.jsonl"), "rows": res}
        path.write_text(json.dumps(out), encoding="utf-8")
    print("base rows done", f"{time.time() - t0:.0f} s")


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.cuda.set_per_process_memory_fraction(0.98)  # as train_relations.py: past the card Windows spills into system RAM and the step crawls
    model_id, revision = MODELS[KEY]
    out = OUT / (run_name(args.arm, args.recipe, args.seed) + (f"_limit{args.limit}" if args.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    seed = SEED + args.seed - 1
    name = rows_name(args.arm, args.seed)
    rows = [json.loads(l) for l in open(OUT / f"{name}.jsonl", encoding="utf-8")]
    marks = {n: m for m, n in json.loads((OUT / "data.json").read_text(encoding="utf-8"))["marks"][name].items()}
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
    if RECIPES[args.recipe]:
        names = [n for n in names if n.rsplit(".", 1)[-1] in RECIPES[args.recipe]]
    assert names, "no decoder Linear layers found"
    print(args.arm, args.recipe, "LoRA on", len(names), "matrices, e.g.", names[:3], flush=True)
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=names, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    model.train()
    per_row, log, t0, stop_note = [], [], time.time(), None
    for n, row in enumerate(rows):  # in order: the rows are the text
        ids, mask, labels = encode(tok, row, torch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        if not torch.isfinite(loss):
            stop_note = f"loss not finite at row {n}"
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        per_row.append([round(loss.item(), 5), int((labels != -100).sum())])  # the loss before this row was learned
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
    summary = {"key": KEY, "arm": args.arm, "recipe": args.recipe, "model": model_id, "revision": revision, "seed": seed, "rank": RANK, "lr": LR,
               "matrices": len(names), "rows_file": f"{name}.jsonl", "rows_sha256": sha(OUT / f"{name}.jsonl"), "rows": len(rows), "rows_read": len(per_row),
               "max_tokens": MAX_TOKENS, "loss_tokens": sum(t for _, t in per_row), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "minutes": round((time.time() - t0) / 60, 1), "stop_note": stop_note, "log": log, "per_row": per_row}
    (out / "train.json").write_text(json.dumps(summary), encoding="utf-8")
    print("saved", out / "adapter", {k: v for k, v in summary.items() if k not in ("log", "per_row")}, flush=True)


def card_free(log, wait_minutes=20):
    """True once nothing else holds the card. A run started beside another job crawls into system memory and ends void."""
    t0 = time.time()
    while True:
        try:
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
        except Exception:
            return True
        if used < 800:
            return True
        if time.time() - t0 > wait_minutes * 60:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {time.strftime('%H:%M:%S')} the card is held by another job ({used} MiB): the queue stops here\n")
            return False
        time.sleep(30)


def run(args):
    """Everything not yet done, one process a step: base's rows, the ten runs, their scores, the weights, the report.
    A file runs/whole/STOP ends the queue between steps."""
    py = [sys.executable, "-B"]
    log = OUT / "round4.log"

    def say(text):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%H:%M:%S')} {text}\n")

    def go(cmd, minutes):
        if (OUT / "STOP").exists():
            say("STOP file found: the queue ends here")
            return None
        if not card_free(log):
            return None
        return step(py + cmd, log, minutes)
    if go(["whole_bible.py", "base"], 150) is None:
        return
    for recipe in args.recipes:
        for arm, seed in PLAN:
            d = OUT / run_name(arm, recipe, seed)
            t = d / "train.json"
            for attempt in (1, 2, 3):
                if t.exists():
                    note = json.loads(t.read_text(encoding="utf-8"))["stop_note"]
                    if not note:
                        break
                    if (d / "train_void1.json").exists():  # the rule: a void run is trained once more, and no more than that
                        say(f"{d.name} is void again ({note}): left void")
                        break
                    say(f"{d.name} is void ({note}): trained once more with the same seed")
                    t.replace(d / "train_void1.json")
                elif attempt == 3:
                    say(f"{d.name} could not be trained: two steps ended without a result")
                    break
                if go(["whole_bible.py", "train", "--arm", arm, "--recipe", recipe, "--seed", str(seed), "--max-minutes", str(args.max_minutes)], args.max_minutes + 15) is None:
                    return
    if args.train_only:
        return
    probe = OUT / "probe"
    if not (probe / "base.json").exists() and go(["whole_probe.py", "score", "--arm", "base"], 60) is None:
        return
    for recipe in args.recipes:
        for arm, seed in PLAN:
            d = OUT / run_name(arm, recipe, seed)
            if (d / "train.json").exists() and not (probe / f"{d.name}.json").exists():
                if go(["whole_probe.py", "score", "--arm", arm, "--recipe", recipe, "--seed", str(seed)], 90) is None:
                    return
    step(py + ["whole_weights.py"], log, 30)
    step(py + ["whole_probe.py", "report"], log, 15)
    say("round 4 queue done")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").set_defaults(fn=data)
    tr = sub.add_parser("trial")
    tr.add_argument("--to", default=str(HERE / "runs" / "whole_trial"))
    tr.add_argument("--rows", type=int, default=16)
    tr.add_argument("--items", type=int, default=6)
    tr.set_defaults(fn=trial)
    b = sub.add_parser("base")
    b.add_argument("--limit", type=int, default=0)
    b.set_defaults(fn=base)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--recipe", required=True, choices=RECIPES)
    t.add_argument("--seed", type=int, default=1, help="training run: 2 changes the LoRA's random start (and, for scrambled, the shuffle)")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--max-minutes", type=float, default=150)
    t.add_argument("--log-every", type=int, default=50)
    t.set_defaults(fn=train)
    r = sub.add_parser("run")
    r.add_argument("--recipes", nargs="+", default=list(RECIPES), choices=RECIPES)
    r.add_argument("--max-minutes", type=float, default=150)
    r.add_argument("--train-only", action="store_true")
    r.set_defaults(fn=run)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
