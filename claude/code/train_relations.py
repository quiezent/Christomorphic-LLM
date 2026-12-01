"""The first training on the Bible's relations. Local, on the RTX 5060, in 4-bit.

Three arms for each model, with the same number of words, and a fourth on Ministral:
  links        BSB verses read along the Bible's links: each next verse shares one of Isaiah 11:2's seven Hebrew words with
               the one before, or is joined to it by an OpenBible cross-reference of 10+ votes. Exact text, no references,
               no authored word, one verse a line.
  scrambled    the same verses, the same number of times, in slots of the same shape, each moved to a random slot, with chance
               adjacencies swapped away. Verses sharing a word still fall in one row, at about a third of the links rate (below chance).
  tinystories  TinyStories V2 (GPT-4) validation text, cut to the same lengths. The outside control.
  wrong        the links walks with each trained seven-word verse relabelled as another read as often: a consistent order with the
               links graph's shape whose relations are the Bible's only by chance. Ministral only, named with --arms.

20% of the seven-word verses are held out and appear in no arm, so a change there is a change that was not memorized.
No reference, no question, no chat template and no reward: the loss is on the plain tokens of the text.
The cross-references are from OpenBible.info (CC BY). Which verses hold each of the seven Hebrew words comes from the Strong's numbers
of the Open Scriptures Hebrew Bible (lemmas CC BY 4.0). These, the BSB text and TinyStories are read from data/ and are not in
this repository.

    python train_relations.py data                               # -> runs/train/{split.json, links.jsonl, scrambled.jsonl, tinystories.jsonl}
    python train_relations.py wrong                              # -> runs/train/{wrong.jsonl, wrong.json}, from links.jsonl
    python train_relations.py train --key olmo3_7b --arm links   # -> runs/train/olmo3_7b_links/adapter
    python train_relations.py sample --key olmo3_7b --arm links  # -> runs/train/olmo3_7b_links/replies.jsonl (--arm base for the base)
    python train_relations.py run                                # everything not yet done, one process per step
    python train_relations.py run --seed 2 --keys ministral3_8b gemma4_e4b --arms links scrambled   # a second training run -> {key}_{arm}_s2

A second seed changes only the LoRA initialisation and the order of the rows; the walks and the split stay the same.
Run with .venv\Scripts\python.exe: both scripts refuse any other interpreter, since the system one has other library versions.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from bible import CODES, verses
from measure_base import NAMES, in_venv, keep_running, load_model, openbible, ordered, text_config, word_sets

HERE = Path(__file__).parent
OUT = HERE / "runs" / "train"
SEED = 20261109
HOLD = 0.2
WALK = 6  # verses a walk
WALKS_PER_VERSE = 4
MAX_TOKENS = 256
LR = 2e-4
RANK = 16
BATCH = 2  # at 4, OLMo 3 7B filled the 8 GB card and stalled
PACK_TOKENS = 512  # pair rows: rows x longest row per batch, the size the walk batches ran at (2 x 256)
ARMS = ("links", "scrambled", "tinystories", "wrong")
FIRST = ARMS[:3]  # what a plain run trains; the wrong-links arm is asked for by name
MODELS = {"olmo3_7b": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
          "ministral3_8b": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "f6fae9795746f63c9be8344932f01275f3c63734"),
          "gemma4_e4b": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")}
TINY = HERE / "data" / "tinystories" / "TinyStoriesV2-GPT4-valid.txt"
SUITE = HERE / "christomorphic_geometry_probe_suite_v1.json"


def suffix(run):
    """Run 1 is the original training; later runs get their own folders."""
    return "" if run == 1 else f"_s{run}"


def jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def graph(members, train, held, index):
    """The links the walks follow: each of the seven words' verses outside the held-out set, and OpenBible links with an end trained."""
    words_of = defaultdict(list)
    by_word = {n: [v for v in vs if v not in held] for n, vs in members.items()}
    for n, vs in by_word.items():
        for v in vs:
            words_of[v].append(n)
    ob_all, _ = openbible(index)
    near = defaultdict(set)
    for a, b in ob_all:
        if (a in train or b in train) and a not in held and b not in held:
            near[a].add(b)
            near[b].add(a)
    near = {k: sorted(v) for k, v in near.items()}
    return by_word, words_of, near


def data(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    members = {n: sorted(v for v in vs if v in index) for n, vs in word_sets().items()}
    seven = sorted({v for vs in members.values() for v in vs})
    shuffled = seven[:]
    rng.shuffle(shuffled)
    held = set(shuffled[:round(len(seven) * HOLD)])
    train = [v for v in seven if v not in held]

    by_word, words_of, near = graph(members, set(train), held, index)

    walks = []
    for start in train:
        for _ in range(WALKS_PER_VERSE):
            walk = [start]
            while len(walk) < WALK:
                v = walk[-1]
                options = []
                if words_of.get(v):
                    w = rng.choice(words_of[v])
                    options.append([u for u in by_word[w] if u not in walk])
                if near.get(v):
                    options.append([u for u in near[v] if u not in walk])
                options = [o for o in options if o]
                if not options:
                    break
                walk.append(rng.choice(rng.choice(options)))
            walks.append(walk)
    assert not {v for w in walks for v in w} & held, "a held-out verse reached a walk"

    slots = [v for w in walks for v in w]
    rng.shuffle(slots)
    scrambled, i = [], 0
    for w in walks:
        scrambled.append(slots[i:i + len(w)])
        i += len(w)
    near_set = {k: set(v) for k, v in near.items()}
    linked = lambda a, b: bool(set(words_of.get(a, ())) & set(words_of.get(b, ()))) or b in near_set.get(a, ())
    around = lambda w, p: sum(linked(w[q], w[q + 1]) for q in (p - 1, p) if 0 <= q < len(w) - 1)
    for _ in range(60):  # random placement leaves chance links, since so many verses share רוּחַ: swap them away
        for w in scrambled:
            for p in range(len(w) - 1):
                if linked(w[p], w[p + 1]):
                    other = rng.choice(scrambled)
                    r = rng.randrange(len(other))
                    if other is w:
                        continue
                    before = around(w, p + 1) + around(other, r)
                    w[p + 1], other[r] = other[r], w[p + 1]
                    if around(w, p + 1) + around(other, r) >= before:
                        w[p + 1], other[r] = other[r], w[p + 1]
    assert sorted(slots) == sorted(v for w in scrambled for v in w), "the scramble changed which verses are read"

    jsonl(OUT / "links.jsonl", [{"text": "\n".join(bsb[v] for v in w), "verses": w} for w in walks])
    jsonl(OUT / "scrambled.jsonl", [{"text": "\n".join(bsb[v] for v in w), "verses": w} for w in scrambled])

    targets = [len("\n".join(bsb[v] for v in w).split()) for w in walks]
    stories = [s.strip() for s in open(TINY, encoding="utf-8").read().split("<|endoftext|>") if s.strip()]
    rng.shuffle(stories)
    words = " ".join(stories).split()
    assert len(words) >= sum(targets), "TinyStories is too short for the target"
    tiny, i = [], 0
    for t in targets:
        tiny.append({"text": " ".join(words[i:i + t])})
        i += t
    jsonl(OUT / "tinystories.jsonl", tiny)

    same = sum(len(set(words_of[a]) & set(words_of[b])) > 0 or b in near.get(a, ()) for w in walks for a, b in zip(w, w[1:]))
    same_s = sum(len(set(words_of[a]) & set(words_of[b])) > 0 or b in near.get(a, ()) for w in scrambled for a, b in zip(w, w[1:]))
    steps = sum(len(w) - 1 for w in walks)
    split = {"seed": SEED, "train": train, "held": sorted(held), "walks": len(walks), "words": sum(targets), "steps": steps,
             "linked_steps_links": same, "linked_steps_scrambled": same_s,
             "verses_in_walks": len({v for w in walks for v in w}), "testaments": {"nt_slots": sum(v.split(".")[0] in CODES[39:] for w in walks for v in w)}}
    (OUT / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in split.items() if k not in ("train", "held")}, indent=1))


def wrong(args):
    """The wrong-links arm. The links arm's walks, row for row, with every trained seven-word
    verse replaced by another trained seven-word verse read exactly as often: a fixed relabelling, so the order is consistent and has
    the links graph's exact shape, but its relations are the Bible's only by chance. About a quarter of its steps are still real links:
    through the 10 verses alone in their visit count, which keep their place (Isaiah 11:2 among them), and by chance, since so many
    verses share רוּחַ. The verses outside the seven-word set stay where they are.
    Every verse is read as often as in the links arm, the walks keep their lengths, and row i is the image of links row i, so the
    same seed reads them in the same order."""
    rng = random.Random(f"wrong links {SEED}")
    split = json.loads((OUT / "split.json").read_text(encoding="utf-8"))
    train_v, held = split["train"], set(split["held"])
    rows = [json.loads(l)["verses"] for l in open(OUT / "links.jsonl", encoding="utf-8")]
    count = defaultdict(int)
    for r in rows:
        for v in r:
            count[v] += 1
    strata = defaultdict(list)
    for v in train_v:
        strata[count[v]].append(v)
    perm = {}
    for c, vs in sorted(strata.items()):
        to = vs[:]
        while len(vs) > 1 and any(a == b for a, b in zip(vs, to)):  # no verse keeps its own place unless it is alone in its count
            rng.shuffle(to)
        perm.update(zip(vs, to))
    pi = lambda v: perm.get(v, v)
    walks = [[pi(v) for v in r] for r in rows]
    bsb = verses("BSB")
    jsonl(OUT / "wrong.jsonl", [{"text": "\n".join(bsb[v] for v in w), "verses": w} for w in walks])

    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    members = {n: sorted(v for v in vs if v in index) for n, vs in word_sets().items()}
    _, words_of, near = graph(members, set(train_v), held, index)
    near_set = {k: set(v) for k, v in near.items()}
    real = lambda a, b: bool(set(words_of.get(a, ())) & set(words_of.get(b, ()))) or b in near_set.get(a, ())
    inv = {b: a for a, b in perm.items()}
    fake = lambda a, b: real(inv.get(a, a), inv.get(b, b))
    steps = lambda ws, f: sum(f(a, b) for w in ws for a, b in zip(w, w[1:]))
    scr = [json.loads(l)["verses"] for l in open(OUT / "scrambled.jsonl", encoding="utf-8")]
    trained = set(train_v)
    same_tr = {(a, b) for vs in members.values() for a in vs for b in vs if a < b and a in trained and b in trained}
    rowmates = lambda ws: sum(len({(min(a, b), max(a, b)) for i, a in enumerate(w) for b in w[i + 1:]} & same_tr) for w in ws)
    stats = {"seed": f"wrong links {SEED}", "fixed": sorted(v for v in train_v if pi(v) == v),
             "multiset_equal": sorted(v for w in walks for v in w) == sorted(v for r in rows for v in r),
             "lengths_equal": [len(w) for w in walks] == [len(r) for r in rows],
             "steps": sum(len(w) - 1 for w in walks),
             "real_linked_steps": {"links": steps(rows, real), "scrambled": steps(scr, real), "wrong": steps(walks, real)},
             "wrong_linked_steps": {"links": steps(rows, fake), "scrambled": steps(scr, fake), "wrong": steps(walks, fake)},
             "same_word_trained_pairs_sharing_a_row": {"links": rowmates(rows), "scrambled": rowmates(scr), "wrong": rowmates(walks)}}
    (OUT / "wrong.json").write_text(json.dumps({**stats, "perm": perm}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items()}, ensure_ascii=False, indent=1))


CAP = 4  # links per verse in the pair graph; with a dose of at most 2 each way, no verse is read as b more than 8 times
XREF_SLOTS = 2  # of a seven-word verse's 4, the cross-references taken before its same-word links
DOSES = ((0, 1), (1, 2), (2, 1))  # (readings each way, weight): a quarter of the links unread, half read once, a quarter twice
PAIRS = ("pairs_links", "pairs_scrambled", "pairs_tinystories")


def pairs(args):
    """The second round. Exact BSB verse pairs along the Bible's links,
    with the loss on the second verse only, so what is trained is p(b | a) across a link, not the verses themselves.

    The verses are the trained seven-word verses (the core) and every verse joined to one by an OpenBible cross-reference of 10+
    votes (the ring). The 20% held out from the seven-word set stay out. A link is a cross-reference of 10+ votes inside that
    universe, or two core verses sharing one of Isaiah 11:2's seven words. Pairs with an 8-word run in common (parallel
    passages, near-copies) are dropped: copying is not a relation. Each verse keeps at most 4 links, chosen at random.
    Each link gets a dose at random: read 0, 1 or 2 times each way (a→b and b→a). So the link itself is the treatment, and the
    dose-0 links between read verses are its control inside the run. The walks read Isaiah 11:2 69 times; here no verse is
    read as b more than 8 times.

    pairs_scrambled is the same read edges rewired by double-edge swaps: every verse is read exactly as often as a and as b,
    at the same doses, and no rewired pair shares a seven-word, has an OpenBible link at any vote count, falls in one chapter or
    is a near-copy. Swaps stay within (dose, book) or (dose, testament pair) where they can; any edge still a real link after
    that is rewired across books, and counted. pairs_tinystories has row i's word counts in TinyStories text, cut at the newline."""
    import re
    rng = random.Random("pairs 20261114")
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    split = json.loads((OUT / "split.json").read_text(encoding="utf-8"))
    core, held = set(split["train"]), set(split["held"])
    members = {n: sorted(v for v in vs if v in index) for n, vs in word_sets().items()}
    words_of = defaultdict(set)
    for n, vs in members.items():
        for v in vs:
            words_of[v].add(n)
    ob, _ = openbible(index)
    from measure_base import XREF, expand
    any_ob = set()  # every OpenBible line, at any vote count, ranges expanded
    for line in open(XREF, encoding="utf-8").read().splitlines()[1:]:
        a, b = line.split("\t")[:2]
        any_ob.update(frozenset((x, y)) for x in expand(a) for y in expand(b) if x != y)
    xset = {frozenset(p) for p in ob}
    book = lambda v: v.split(".")[0]
    chapter = lambda v: tuple(v.split(".")[:2])
    testament = lambda v: "OT" if CODES.index(book(v)) < 39 else "NT"
    grams = {}

    def gram(v):
        if v not in grams:
            w = re.findall(r"[a-z']+", bsb[v].lower())
            grams[v] = {tuple(w[i:i + 8]) for i in range(len(w) - 7)}
        return grams[v]
    near_copy = lambda a, b: bool(gram(a) & gram(b))

    ring = {x for p in ob for x in p if p[0] in core or p[1] in core} - core - held
    U = core | ring
    xref = sorted(p for p in ob if p[0] in U and p[1] in U)
    cs = sorted(core)
    same = [(a, b) for i, a in enumerate(cs) for b in cs[i + 1:] if words_of[a] & words_of[b] and frozenset((a, b)) not in xset]
    copies = [p for p in xref + same if near_copy(*p)]
    X = [p for p in xref if not near_copy(*p)]
    S = [p for p in same if not near_copy(*p)]
    rng.shuffle(X)
    rng.shuffle(S)
    slots, chosen, taken = defaultdict(int), [], set()

    def take(a, b, kind, room):
        if frozenset((a, b)) not in taken and slots[a] < room(a) and slots[b] < room(b):
            chosen.append([a, b, kind])
            taken.add(frozenset((a, b)))
            slots[a] += 1
            slots[b] += 1
    for a, b in X:  # cross-references first, a core verse keeping room for its same-word links
        take(a, b, "xref", lambda v: CAP - XREF_SLOTS if v in core else CAP)
    for a, b in S:
        take(a, b, "word", lambda v: CAP)
    for a, b in X:  # core verses whose same-word links could not fill their room
        if a in core or b in core:
            take(a, b, "xref", lambda v: CAP)
    for e in chosen:
        e.append(rng.choices([d for d, _ in DOSES], weights=[w for _, w in DOSES])[0])
    assert not {v for e in chosen for v in e[:2]} & held, "a held-out verse reached the pair graph"

    def bad(a, b):
        return a == b or bool(words_of[a] & words_of[b]) or frozenset((a, b)) in any_ob or chapter(a) == chapter(b) or near_copy(a, b)
    edges = [[a, b, d] for a, b, kind, d in chosen if d > 0]
    stratum = lambda a, b, d: (d, book(a)) if book(a) == book(b) else (d, "x" + "".join(sorted((testament(a), testament(b)))))
    present = defaultdict(int)
    for a, b, d in edges:
        present[frozenset((a, b))] += 1

    def swap(e1, e2, keep_stratum):
        a, b, d = e1
        c, e, _ = e2
        if rng.random() < 0.5:
            c, e = e, c
        if keep_stratum and (stratum(a, e, d) != stratum(a, b, d) or stratum(c, b, d) != stratum(a, b, d)):
            return False
        if bad(a, e) or bad(c, b) or present[frozenset((a, e))] or present[frozenset((c, b))]:
            return False
        present[frozenset((a, b))] -= 1
        present[frozenset((c, e))] -= 1
        e1[1], e2[0], e2[1] = e, c, b
        present[frozenset((a, e))] += 1
        present[frozenset((c, b))] += 1
        return True
    groups = defaultdict(list)
    for e in edges:
        groups[stratum(*e)].append(e)
    for _ in range(400 * len(edges)):
        e1 = rng.choice(edges)
        g = groups[stratum(*e1)]
        e2 = rng.choice(g)
        if e2 is not e1:
            swap(e1, e2, True)
    within = sum(bad(a, b) for a, b, _ in edges)
    by_dose = defaultdict(list)
    for e in edges:
        by_dose[e[2]].append(e)
    for _ in range(200):  # the fallback: an edge still a link, or in one chapter, is swapped with any edge of its dose
        left = [e for e in edges if bad(e[0], e[1])]
        if not left:
            break
        for e1 in left:
            for _ in range(500):
                e2 = rng.choice(by_dose[e1[2]])
                if e2 is not e1 and swap(e1, e2, False):
                    break
    assert not any(bad(a, b) for a, b, _ in edges), "the rewired control still holds a real link"

    def rows(es, kind_of):
        out = []
        for a, b, d in es:
            for _ in range(d):
                for x, y in ((a, b), (b, a)):
                    out.append({"text": bsb[x] + "\n" + bsb[y], "verses": [x, y], "cut": len(bsb[x]) + 1, "kind": kind_of(a, b), "dose": d})
        return out
    kind = {frozenset((a, b)): k for a, b, k, d in chosen}
    links_rows = rows([(a, b, d) for a, b, k, d in chosen if d > 0], lambda a, b: kind[frozenset((a, b))])
    scr_rows = rows(edges, lambda a, b: "none")
    count = lambda rs, i: Counter(r["verses"][i] for r in rs)
    assert count(links_rows, 0) == count(scr_rows, 0) == count(links_rows, 1) == count(scr_rows, 1), "the arms read verses differently"
    assert max(count(links_rows, 1).values()) <= 2 * CAP

    stories = [s.strip() for s in open(TINY, encoding="utf-8").read().split("<|endoftext|>") if s.strip()]
    rng.shuffle(stories)
    words = " ".join(stories).split()
    tiny, i = [], 0
    for r in links_rows:
        na, nb = (len(bsb[v].split()) for v in r["verses"])
        first = " ".join(words[i:i + na])
        tiny.append({"text": first + "\n" + " ".join(words[i + na:i + na + nb]), "cut": len(first) + 1, "kind": "story"})
        i += na + nb
    assert i <= len(words), "TinyStories is too short for the target"

    jsonl(OUT / "pairs_links.jsonl", links_rows)
    jsonl(OUT / "pairs_scrambled.jsonl", scr_rows)
    jsonl(OUT / "pairs_tinystories.jsonl", tiny)
    reads = count(links_rows, 1)
    read = set(reads)
    by = lambda d, k: [e for e in chosen if e[3] == d and e[2] == k]
    within_b = {}
    for k in ("xref", "word"):
        partners = defaultdict(lambda: defaultdict(list))
        for a, b, kk, d in chosen:
            if kk == k and a in read and b in read:
                partners[b][d].append(a)
                partners[a][d].append(b)
        within_b[k] = sum(1 for v, p in partners.items() if p[2] and p[0])
    stats = {"seed": "pairs 20261114", "cap": CAP, "core": len(core), "ring": len(ring), "candidates": {"xref": len(xref), "word": len(same)},
             "near_copies_dropped": len(copies), "links": {f"{k} dose {d}": len(by(d, k)) for k in ("xref", "word") for d in (0, 1, 2)},
             "rows": len(links_rows), "verses_read": len(read), "reads_as_b": {"mean": round(sum(reads.values()) / len(read), 2), "max": max(reads.values()),
             "Isa.11.2": reads.get("Isa.11.2", 0)},
             "words": sum(len(r["text"].split()) for r in links_rows), "words_with_loss": sum(len(r["text"][r["cut"]:].split()) for r in links_rows),
             "same_book_share": {"links": round(sum(book(a) == book(b) for a, b, k, d in chosen if d > 0) / len(edges), 3),
                                 "scrambled": round(sum(book(a) == book(b) for a, b, d in edges) / len(edges), 3)},
             "scrambled_edges": len(edges), "scrambled_still_bad_after_within_strata": within, "within_b_eligible": within_b,
             "tinystories_words": i}
    (OUT / "pairs_graph.json").write_text(json.dumps({**stats, "held": sorted(held), "read": sorted(read), "unread_in_universe": sorted(U - read),
                                                      "links": [{"a": a, "b": b, "kind": k, "dose": d} for a, b, k, d in chosen],
                                                      "scrambled": [{"a": a, "b": b, "dose": d} for a, b, d in edges],
                                                      "near_copies": [list(p) for p in copies]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def train(args):
    import re

    import torch
    from peft import LoraConfig, get_peft_model

    # Bound PyTorch's memory cache near the card's size. Past the card, Windows moves the overflow into system RAM and the step
    # crawls: the first wrong-links attempt (11 Nov) sat at batch 100 for 27 minutes with 2.5 GB spilled. At 0.95 (7.56 GiB)
    # Ministral ran out of memory at its 7.57 GiB peak; 0.98 (7.80 GiB) fits it and keeps any spill to a few hundred MB.
    # The arithmetic is unchanged.
    torch.cuda.set_per_process_memory_fraction(0.98)
    if args.arm == "wrong" and args.key != "ministral3_8b":
        raise SystemExit("the wrong-links arm is trained on Ministral only")
    model_id, revision = MODELS[args.key]
    out = OUT / f"{args.key}_{args.arm}{suffix(args.seed)}"
    out.mkdir(parents=True, exist_ok=True)
    seed = SEED + args.seed - 1
    rows = [json.loads(l) for l in open(OUT / f"{args.arm}.jsonl", encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    torch.manual_seed(seed)
    model, tok = load_model(model_id, revision, True, cpu_words=True)  # the word table on the CPU: 1 GB more room, no difference beyond the card's own
    # Not peft's prepare_model_for_kbit_training: it casts the embeddings and lm_head to float32, which overflowed the 8 GB card.
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    if hasattr(text_config(model), "use_cache"):
        text_config(model).use_cache = False
    names = [n for n, m in model.named_modules() if re.search(r"layers\.\d+\.", n) and type(m).__name__ in ("Linear", "Linear4bit")
             and not re.search(r"vision|audio|multi_modal|embed", n)]
    assert names, "no decoder Linear layers found"
    print(args.key, args.arm, "LoRA on", len(names), "layers, e.g.", names[:3], flush=True)
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=names, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    model.train()
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    pack = "cut" in rows[0]  # pair rows: the loss on b only, as many rows a batch as fit PACK_TOKENS padded tokens
    if pack:
        lens = [min(len(tok(r["text"], add_special_tokens=True)["input_ids"]), MAX_TOKENS) for r in rows]
        batches, cur, width = [], [], 0
        for i in order:
            if cur and (len(cur) + 1) * max(width, lens[i]) > PACK_TOKENS:
                batches.append(cur)
                cur, width = [], 0
            cur.append(i)
            width = max(width, lens[i])
        batches.append(cur)
    else:
        batches = [order[s:s + BATCH] for s in range(0, len(order), BATCH)]
    marks = {max(1, len(batches) // 4): "adapter_25", max(2, len(batches) // 2): "adapter_50"} if pack and len(batches) >= 2 else {}  # checkpoints, to see the dose build up
    log, t0, tokens, loss_tokens, stop_note = [], time.time(), 0, 0, None
    for n, idx in enumerate(batches):
        enc = tok([rows[i]["text"] for i in idx], add_special_tokens=True, padding=True, truncation=True, max_length=MAX_TOKENS,
                  return_tensors="pt", return_offsets_mapping=pack)  # the model's own BOS, if it has one
        offs = enc.pop("offset_mapping", None)
        enc = enc.to(0)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        if tok.bos_token_id is not None:
            labels[enc["input_ids"] == tok.bos_token_id] = -100  # no loss on the control token
        if pack:  # probe.py's rule: a token is b's if its text starts at or after the newline that ends a
            cuts = torch.tensor([rows[i]["cut"] for i in idx]).unsqueeze(1)
            labels[(offs[..., 0] < cuts).to(0)] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels).loss
        if not torch.isfinite(loss):
            stop_note = f"loss not finite at batch {n}"
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += int(enc["attention_mask"].sum())
        loss_tokens += int((labels != -100).sum())
        if n % args.log_every == 0:
            rec = {"batch": n, "loss": round(loss.item(), 4), "seconds": round(time.time() - t0), "tokens": tokens, "loss_tokens": loss_tokens,
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.append(rec)
            print(rec, flush=True)
            torch.cuda.empty_cache()  # hand cached blocks back: on Windows a full 8 GB card spills into system RAM and stays slow (11 Nov)
        if n + 1 in marks:
            model.save_pretrained(out / marks[n + 1])
        if time.time() - t0 > args.max_minutes * 60:
            stop_note = f"time cap reached at batch {n} of {len(batches)}"
            break
    model.save_pretrained(out / "adapter")
    summary = {"key": args.key, "arm": args.arm, "model": model_id, "revision": revision, "seed": seed, "rank": RANK, "lr": LR,
               "batch": f"packed to {PACK_TOKENS} tokens" if pack else BATCH, "batches": len(batches), "max_tokens": MAX_TOKENS,
               "examples": len(rows), "tokens": tokens, "loss_tokens": loss_tokens, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "minutes": round((time.time() - t0) / 60, 1), "stop_note": stop_note, "log": log}
    (out / "train.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("saved", out / "adapter", {k: v for k, v in summary.items() if k != "log"}, flush=True)


def prompts():
    suite = json.load(open(SUITE, encoding="utf-8"))
    rows = []
    for cat in suite["categories"]:
        rows.append(cat["prompts"][0])
    return rows


def sample(args):
    """One reply to the first probe of each category, base or trained, for reading."""
    import torch

    model_id, revision = MODELS[args.key]
    out = OUT / f"{args.key}_{args.arm}{'' if args.arm == 'base' else suffix(args.seed)}"
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(model_id, revision, True, None if args.arm == "base" else str(out / "adapter"))
    rows = prompts()
    part = out / "replies.part"
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        for p in rows:
            msgs = [{"role": "user", "content": p["prompt"]}]
            try:
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            except Exception:
                msgs = [{"role": "user", "content": [{"type": "text", "text": p["prompt"]}]}]
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            torch.manual_seed(zlib.crc32(f"{args.key}:{p['prompt_id']}".encode()))  # the same seed for every arm of a model
            ids = enc["input_ids"].to(0)
            mask = enc["attention_mask"].to(0)
            t0 = time.time()
            with torch.inference_mode():
                seq = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=0.7, top_p=1.0, top_k=0,
                                     repetition_penalty=1.0, max_new_tokens=args.max_tokens, pad_token_id=tok.pad_token_id)
            new = seq[0, ids.shape[1]:]
            text = tok.decode(new, skip_special_tokens=True).strip()
            f.write(json.dumps({"id": p["prompt_id"], "key": args.key, "arm": args.arm, "prompt": p["prompt"], "reply": text, "tokens": len(new),
                                "cut_off": len(new) >= args.max_tokens, "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            f.flush()
            print(args.key, args.arm, p["prompt_id"], len(new), "tokens", flush=True)
    part.replace(out / "replies.jsonl")


def step(cmd, log, minutes):
    """One process, killed with its children if it outlives its limit: on this card a failure is usually a stall, not a crash."""
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n=== {time.strftime('%H:%M:%S')} {' '.join(cmd[2:])}\n")
        f.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # the log is UTF-8; Windows' default would fail on Hebrew and on "−"
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=env)
        try:
            code = p.wait(timeout=minutes * 60)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=f, stderr=subprocess.STDOUT)
            p.wait()
            code = 124
        f.write(f"=== exit {code} at {time.strftime('%H:%M:%S')}\n")
    return code


def run(args):
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # no idle sleep while this process runs; ends with it, changes no setting
    py = [sys.executable, "-B"]
    log = OUT / "overnight.log"
    seven = HERE / "runs" / "seven"
    tag = suffix(args.seed)
    for key in args.keys:  # each model finishes before the next, OLMo first
        model_id, revision = MODELS[key]
        base = ["--model", model_id, "--revision", revision, "--4bit"]
        if not (seven / f"{key}_meta.json").exists():
            step(py + ["measure_base.py", "embed", "--name", key] + base, log, 90)
        if not (seven / f"{key}_compare.json").exists():
            step(py + ["measure_base.py", "compare", "--name", key], log, 40)
        if not (seven / f"{key}_focus_compare.json").exists():
            step(py + ["measure_base.py", "compare", "--name", key, "--focus"], log, 40)
        if not (OUT / f"{key}_base" / "replies.jsonl").exists():
            step(py + ["train_relations.py", "sample", "--key", key, "--arm", "base"], log, 30)
        for arm in args.arms:
            d = OUT / f"{key}_{arm}{tag}"
            name = f"{key}_{arm}{tag}"
            if not (d / "train.json").exists():
                if step(py + ["train_relations.py", "train", "--key", key, "--arm", arm, "--seed", str(args.seed), "--max-minutes", str(args.max_minutes)], log, args.max_minutes + 15):
                    continue
            note = json.loads((d / "train.json").read_text(encoding="utf-8"))["stop_note"]
            if note:  # an arm that saw only part of its text is void for the contrast
                with open(log, "a", encoding="utf-8") as f:
                    f.write(f"\n=== {name} is void: {note}\n")
                continue
            if not (seven / f"{name}_meta.json").exists():
                step(py + ["measure_base.py", "embed", "--name", name] + base + ["--adapter", str(d / "adapter")], log, 90)
            if not (seven / f"{name}_focus_compare.json").exists():
                step(py + ["measure_base.py", "compare", "--name", name, "--focus"], log, 40)
            if not (d / "replies.jsonl").exists():
                step(py + ["train_relations.py", "sample", "--key", key, "--arm", arm, "--seed", str(args.seed)], log, 30)
        step(py + ["measure_base.py", "report"], log, 5)


def round2(args):
    """Round 2 end to end, one process per step: train the five pair arms, score them, the letter check, the replies, the report.
    Each step is skipped if its output exists, so a rerun picks up where a stall or crash left off."""
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # no idle sleep while this process runs; ends with it, changes no setting
    py = [sys.executable, "-B"]
    log = OUT / "round2.log"
    key = "ministral3_8b"
    arms = [("pairs_links", 1), ("pairs_scrambled", 1), ("pairs_tinystories", 1), ("pairs_links", 2), ("pairs_scrambled", 2)]
    probe_out = HERE / "runs" / "probe" / "round2"
    for arm, seed in arms:
        d = OUT / f"{key}_{arm}{suffix(seed)}"
        if not (d / "train.json").exists():
            step(py + ["train_relations.py", "train", "--key", key, "--arm", arm, "--seed", str(seed), "--max-minutes", "75"], log, 90)
    good = []
    for arm, seed in arms:
        t = OUT / f"{key}_{arm}{suffix(seed)}" / "train.json"
        if t.exists() and not json.loads(t.read_text(encoding="utf-8"))["stop_note"]:
            good.append((arm, seed))
        else:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {key}_{arm}{suffix(seed)} is void or missing; not scored\n")
    for arm, seed in good:
        name = f"{key}_{arm}{suffix(seed)}"
        if not (probe_out / f"{name}.json").exists():
            step(py + ["pairs_probe.py", "score", "--arm", arm, "--seed", str(seed)], log, 40)
        if not (probe_out / f"fidelity_{name}.json").exists():
            step(py + ["pairs_probe.py", "fidelity", "--arm", arm, "--seed", str(seed)], log, 30)
        if seed == 1 and arm != "pairs_tinystories":
            for cp in ("25", "50"):
                if not (probe_out / f"{name}_c{cp}.json").exists():
                    step(py + ["pairs_probe.py", "score", "--arm", arm, "--checkpoint", cp], log, 40)
    step(py + ["pairs_probe.py", "report"], log, 10)
    chat = HERE / "runs" / "chat" / "round2"
    names = ["base"] + [f"{arm}{suffix(seed)}" for arm, seed in good]
    for label, extra in (("conversation", ["--file", str(chat / "conversation.jsonl"), "--conversation"]), ("suite", ["--file", str(chat / "suite.jsonl")])):
        if not (chat / f"{label}.done").exists():
            if step(py + ["chat.py", "--key", key, "--arms", *names, "--draws", "4", "--max-tokens", "1200", "--log", str(chat / f"{label}_replies.jsonl")] + extra, log, 420) == 0:
                (chat / f"{label}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").set_defaults(fn=data)
    sub.add_parser("wrong").set_defaults(fn=wrong)
    sub.add_parser("pairs").set_defaults(fn=pairs)
    sub.add_parser("round2").set_defaults(fn=round2)
    t = sub.add_parser("train")
    t.add_argument("--key", required=True, choices=MODELS)
    t.add_argument("--arm", required=True, choices=ARMS + PAIRS)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--max-minutes", type=float, default=60)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=1, help="training run: 1 is the original, 2 the first repeat")
    t.set_defaults(fn=train)
    s = sub.add_parser("sample")
    s.add_argument("--key", required=True, choices=MODELS)
    s.add_argument("--arm", required=True)
    s.add_argument("--max-tokens", type=int, default=300)
    s.add_argument("--seed", type=int, default=1, help="which training run's adapter to sample")
    s.set_defaults(fn=sample)
    r = sub.add_parser("run")
    r.add_argument("--max-minutes", type=float, default=45)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--keys", nargs="+", default=list(MODELS), choices=MODELS)
    r.add_argument("--arms", nargs="+", default=list(FIRST), choices=ARMS)
    r.set_defaults(fn=run)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
