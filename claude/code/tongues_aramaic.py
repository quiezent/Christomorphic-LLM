"""Round 3 after the fact: the Aramaic verses among those the round's scripts label Hebrew.

tongues.py (`texts`) and tongues_words.py (`build`) give every row of the Hebrew Bible file the label "H". Daniel 2:4-7:28,
Ezra 4:8-6:18 and 7:12-26, Jeremiah 10:11 and two words of Genesis 31:47 are in Aramaic. This script tells them apart and
recounts: what the round trained on, each figure of its record that is split by that label, and which of its readings held an
Aramaic verse. CPU only: it loads no model and trains nothing. Each split figure that the round printed is first rebuilt from the
round's saved files and must come out as the round printed it; the script stops if one does not.

The language of a word is the first letter of its morphology code in the Open Scriptures Hebrew Bible's tagging of the
Westminster Leningrad Codex (H Hebrew, A Aramaic), as data/orig/WLC.jsonl holds it. Beside it, as a second witness, the row
mark of the publisher's word-by-word table ("arc").

Where the label enters round 3 (read from the scripts):
- `tongues.py train` never reads it. Each English word is drawn to the original word the table gives for it, whatever its
  language, and the places are centred step by step.
- `tongues.py data` counts the verses read under it; `size` embeds the sample by it; `decide`, `read` and `tongues_words.py wread`
  subtract one mean place for everything labelled "H"; `lexicon` splits its counts by it; `tongues_harm.py sets` draws its 300
  "hebrew" verses by it.
- `words_probe.py` does not use it: its table keeps the publisher's own mark, in which Aramaic is a language of its own.

    python tongues_aramaic.py        # -> runs/tongues/aramaic.json and runs/tongues/aramaic.md
"""
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import tongues
import tongues_words
import words_probe

HERE = Path(__file__).resolve().parent
T3 = tongues.OUT
jl = tongues.jl
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
key = tongues.order_key
chapter = tongues.chapter
book = lambda v: v.split(".")[0]
pct = lambda x: f"{100 * x:.1f}%"


def language():
    """For every verse of the Hebrew Bible file: how many of its word entries are Hebrew and Aramaic, and the language of each
    word as written, in the order tongues_words.original_words keeps them (the margin's reading and empty forms left out)."""
    entries, as_written, letters = {}, {}, Counter()
    for r in jl(HERE / "data" / "orig" / "WLC.jsonl"):
        assert r["id"] not in entries, r["id"]
        c, kept = Counter(), []
        for w in r["words"]:
            m = (w.get("morph") or "?")[0]
            letters[m] += 1
            c[m] += 1
            if w.get("type") == "qere":
                continue
            f = tongues_words.MARKS_IN.sub("", tongues.POINTS.sub("", tongues.ACCENTS.sub("", w["form"]))).strip()
            if f:
                kept.append(m)
        entries[r["id"]], as_written[r["id"]] = c, kept
    assert set(letters) == {"H", "A"}, letters
    return entries, as_written, letters


def double_ranks(a, b, groups):
    """tongues.ranks in double precision. Identical verses of one chapter tie, and in single precision the ties fall differently
    with the number of threads (0.7896, 0.7905 and 0.7891 on 1, 2 and 8 threads for the figure below); in double precision the
    figure is the round's 0.7891 whatever the threads."""
    return tongues.ranks(a.astype(np.float64), b.astype(np.float64), groups)


def main():
    R = {}
    entries, as_written, letters = language()
    ARAM = {v for v, c in entries.items() if c["A"]}
    WHOLLY = {v for v in ARAM if not entries[v]["H"]}
    table_arc = {r["id"] for r in jl(HERE / "data" / "orig" / "BSB_tables.jsonl") if r.get("lang") == "arc"}
    passages = defaultdict(list)
    for v in sorted(ARAM, key=key):
        passages[chapter(v)].append(int(v.rsplit(".", 1)[1]))
    for c, n in passages.items():
        assert n == list(range(min(n), max(n) + 1)), c       # in each chapter the Aramaic is one unbroken run of verses
    R["language"] = {
        "word entries": sum(letters.values()), "tagged Aramaic": letters["A"],
        "Aramaic words as written": sum(k.count("A") for k in as_written.values()),
        "verses with an Aramaic word": len(ARAM), "wholly Aramaic": len(WHOLLY),
        "Hebrew and Aramaic in one verse": {v: [as_written[v].count("H"), as_written[v].count("A")] for v in sorted(ARAM - WHOLLY, key=key)},
        "by book": dict(Counter(book(v) for v in sorted(ARAM, key=key))),
        "rows the table marks Aramaic": len(table_arc),
        "tagged Aramaic and not marked by the table": sorted(ARAM - table_arc, key=key),
        "marked by the table and not tagged Aramaic": sorted(table_arc - ARAM, key=key),
    }

    # ---------------------------------------------------------------- what the round trained on
    d = load(T3 / "data.json")
    T = tongues.texts()
    W, _ = tongues_words.build(tongues.config())
    read = [v for s in d["steps"] for v in s["verses"]]
    read_set = set(read)
    assert len(read) == len(read_set) == d["stats"]["verses read"]
    labelled_h = [v for v in read if T[v]["lang"] == "H"]
    assert len(labelled_h) == d["stats"]["verses read, Hebrew"] and len(read) - len(labelled_h) == d["stats"]["verses read, Greek"]
    read_aram = sorted(read_set & ARAM, key=key)
    trained = lambda v: [p[1] for p, kf in zip(W[v]["pairs"], d["false"][v]) if kf >= 0]     # the original word each trained English word is drawn to
    assert sum(len(trained(v)) for v in read) == d["stats"]["English words trained on"]
    for v in sorted(ARAM & set(W), key=key):
        assert len(as_written[v]) == len(W[v]["spans"]), v
    to_aramaic = sum(as_written[v][k] == "A" for v in read_aram for k in trained(v))
    in_aram_verses = sum(len(trained(v)) for v in read_aram)
    steps_any = [s for s in d["steps"] if set(s["verses"]) & ARAM]
    steps_whole = [s for s in steps_any if set(s["verses"]) <= WHOLLY]
    held, reached = set(d["held_chapters"]), {s["chapter"] for s in d["steps"]}
    fate_of = lambda c: "kept unread" if c in held else "read" if c in reached else "a training chapter the steps did not reach"
    phrases = Counter(r["v"] for r in jl(HERE / "runs" / "words" / "phrases.jsonl"))
    joined = lambda vs: sum(len(W[v]["pairs"]) for v in vs) / sum(phrases[v] for v in vs)
    ids = {v for v in T if v in W and W[v]["pairs"]}
    unread = set(d["unread"])
    fate = Counter("read" if v in read_set else "unread and counted" if v in unread else "unread, left out of the count as a twin of a verse read" if v in ids
                   else "not joined at the word" for v in sorted(ARAM, key=key))
    R["training"] = {
        "verses read": len(read), "labelled Hebrew": len(labelled_h), "labelled Greek": len(read) - len(labelled_h),
        "Aramaic among those labelled Hebrew": len(read_aram), "wholly Aramaic": len(set(read_aram) & WHOLLY),
        "Hebrew alone": len(labelled_h) - len(read_aram),
        "by chapter": {c: [min(n), max(n), len(n), fate_of(c), sum(f"{c}.{i}" in read_set for i in n)] for c, n in passages.items()},
        "by book, read": dict(Counter(book(v) for v in read_aram)),
        "English words trained on": d["stats"]["English words trained on"], "in the Aramaic verses": in_aram_verses, "drawn to an Aramaic word": to_aramaic,
        "steps": len(d["steps"]), "steps with an Aramaic verse": len(steps_any), "wholly Aramaic steps": len(steps_whole),
        "steps of both languages": {s["chapter"]: [len(s["verses"]), len(set(s["verses"]) & ARAM)] for s in steps_any if s not in steps_whole},
        "phrases joined to their original word, Aramaic verses read": joined(read_aram),
        "phrases joined to their original word, Hebrew verses read": joined([v for v in labelled_h if v not in ARAM]),
        "every Aramaic verse": dict(fate),
    }
    assert len(R["training"]["steps of both languages"]) == len(steps_any) - len(steps_whole)     # that entry is keyed by chapter: two such steps of one chapter would collide

    # ---------------------------------------------------------------- before training: the sample `size` read
    assert tongues.config() == {"hebrew": "consonants", "greek": "plain", "pool": "mean", "layer": 17}
    S = T3 / "size"
    li = tongues.LAYERS.index(17)
    en, en_ids = np.load(S / "en.npy"), load(S / "en.json")
    row = {v: i for i, v in enumerate(en_ids)}
    vs = load(S / "consonants.json")     # all the verses `size` read; texts() has since left out four psalm verses with titles, which stay here
    e = en[[row[v] for v in vs]][:, li, 0].astype(np.float64)
    groups = tongues.by_chapter(vs)
    assert sum(len(g) for g in groups) == len(vs)
    is_a = np.array([v in ARAM for v in vs])
    saved = {(r["form"], r["layer"], r["pool"]): r for r in load(T3 / "size_table.json") if r["lang"] == "H"}
    verse = {}
    for form in ("consonants", "points"):
        o = np.load(S / f"{form}.npy")[:, li, 0].astype(np.float64)
        assert load(S / f"{form}.json") == vs
        first = double_ranks(e - e.mean(0), o - o.mean(0), groups) == 1
        assert len(vs) == saved[form, 17, "mean"]["verses"] and abs(first.mean() - saved[form, 17, "mean"]["first"]) < 1e-9, (form, first.mean())
        e2, o2 = e.copy(), o.copy()
        for m in (is_a, ~is_a):          # each language on its own mean place
            e2[m] -= e2[m].mean(0)
            o2[m] -= o2[m].mean(0)
        own = double_ranks(e2, o2, groups) == 1
        verse[form] = {"as printed": float(first.mean()), "verses": len(vs), "Aramaic verses": int(is_a.sum()),
                       "on the Aramaic verses": [int(first[is_a].sum()), int(is_a.sum())], "on the Hebrew verses": [int(first[~is_a].sum()), int((~is_a).sum())],
                       "each language on its own mean, Aramaic": [int(own[is_a].sum()), int(is_a.sum())],
                       "each language on its own mean, Hebrew": [int(own[~is_a].sum()), int((~is_a).sum())]}
    kjv_ids = load(S / "kjv.json")
    krow = {v: i for i, v in enumerate(kjv_ids)}
    k = np.load(S / "kjv.npy")[[krow[v] for v in vs]][:, li, 0].astype(np.float64)
    kfirst = double_ranks(e - e.mean(0), k - k.mean(0), groups) == 1
    assert abs(kfirst.mean() - saved["kjv", 17, "mean"]["first"]) < 1e-9
    verse["the same verses, BSB against KJV"] = {"on the Aramaic verses": [int(kfirst[is_a].sum()), int(is_a.sum())], "on the Hebrew verses": [int(kfirst[~is_a].sum()), int((~is_a).sum())]}
    verse["chapters of the Aramaic verses"] = dict(Counter(chapter(v) for v, a in zip(vs, is_a) if a))
    tok = tongues.tokenizer()
    n_tok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    wlc = {r["id"]: r for r in jl(HERE / "data" / "orig" / "WLC.jsonl")}
    for form in ("consonants", "points"):
        t = np.array([n_tok(tongues.hebrew(wlc[v], form)) for v in vs], float)
        assert abs(t.mean() - saved[form, 17, "mean"]["tokens"]) < 1e-6, form
        verse[f"tokens a verse, {form}"] = {"as printed": float(t.mean()), "Aramaic verses": float(t[is_a].mean()), "Hebrew verses": float(t[~is_a].mean())}
    R["before training, the verse"] = verse

    # at the word: tongues_words.wread on the same sample, layer 17, in double precision
    wd = load(T3 / "wsize" / "index.json")
    wvs, wl = wd["verses"], wd["layers"].index(17)
    E = np.load(T3 / "wsize" / "english.npy", mmap_mode="r")[:, wl].astype(np.float64)
    O = np.load(T3 / "wsize" / "original.npy", mmap_mode="r")[:, wl].astype(np.float64)
    lab = lambda v: "Greek" if W[v]["lang"] == "G" else "Aramaic" if v in ARAM else "Hebrew"
    el = np.array([lab(wvs[i]) for i, _, _, _ in wd["english"]])
    ol = np.array([lab(wvs[i]) for i, _, _, _ in wd["original"]])
    of_verse = defaultdict(list)
    for n, (i, kk, t, L) in enumerate(wd["original"]):
        of_verse[i].append((kk, n))

    def word_level(e_groups, o_groups):
        eo, oo = E.copy(), O.copy()
        for m in e_groups:
            eo[m] -= eo[m].mean(0)
        for m in o_groups:
            oo[m] -= oo[m].mean(0)
        eo /= np.linalg.norm(eo, axis=1, keepdims=True)
        oo /= np.linalg.norm(oo, axis=1, keepdims=True)
        res = defaultdict(list)
        for n, (i, kk, t, L) in enumerate(wd["english"]):
            target, cand = W[wvs[i]]["pairs"][kk][1], of_verse[i]
            ks = [c[0] for c in cand]
            if target not in ks or len(cand) < 4:
                continue
            sims = oo[[c[1] for c in cand]] @ eo[n]
            res[lab(wvs[i])].append(bool((sims > sims[ks.index(target)]).sum() == 0))
        return {g: [int(sum(x)), len(x)] for g, x in res.items()}
    printed = {r["tongue"]: r for r in load(T3 / "wsize" / "read.json") if r["layer"] == 17}
    one = word_level([el != "Greek", el == "Greek"], [ol != "Greek", ol == "Greek"])            # as the round did: one mean for all labelled "H"
    h = [one["Hebrew"][0] + one["Aramaic"][0], one["Hebrew"][1] + one["Aramaic"][1]]
    assert h[1] == printed["H"]["words"] and abs(h[0] / h[1] - printed["H"]["first"]) < 1e-9, (h, printed["H"])
    assert one["Greek"][1] == printed["G"]["words"] and abs(one["Greek"][0] / one["Greek"][1] - printed["G"]["first"]) < 1e-9
    own = word_level([el == g for g in ("Hebrew", "Aramaic", "Greek")], [ol == g for g in ("Hebrew", "Aramaic", "Greek")])
    R["before training, the word"] = {"as printed": printed["H"]["first"], "words": h[1], "Aramaic verses": len({v for v in wvs if v in ARAM}),
                                      "on the Aramaic verses": one["Aramaic"], "on the Hebrew verses": one["Hebrew"],
                                      "each language on its own mean, Aramaic": own["Aramaic"], "each language on its own mean, Hebrew": own["Hebrew"]}

    # ---------------------------------------------------------------- after training
    pb = load(T3 / "places_base" / "index.json")
    assert set(pb["verses"]) <= set(d["unread_sample"])
    R["the pairing on unread chapters"] = {
        "verses of the sample": len(d["unread_sample"]), "Aramaic among them": len(set(d["unread_sample"]) & ARAM),
        "verses whose places were read": len(pb["verses"]), "Aramaic among those": len(set(pb["verses"]) & ARAM),
        "unread verses counted": len(unread), "Aramaic among all of them": len(unread & ARAM),
        "of those, in chapters kept unread": sorted((v for v in unread & ARAM if chapter(v) in held), key=key),
        "chapters kept unread that hold Aramaic": sorted((c for c in passages if c in held), key=lambda c: key(c + ".1")),
    }
    hs = load(T3 / "harm_sets.json")
    base = load(T3 / "harm_base.json")["sets"]
    heb = [it[0] for it in hs["hebrew"]]
    assert base["hebrew"]["ids"] == heb
    ha = np.array([v in ARAM for v in heb])
    shown, most, files = {}, 0.0, 0
    printed_h = load(T3 / "harm_read.json")
    for p in sorted(T3.glob("harm_*.json")):
        if p.name in ("harm_sets.json", "harm_base.json", "harm_read.json") or "_limit" in p.name:
            continue
        j = load(p)
        if "hebrew" not in j["sets"]:
            continue
        assert j["sets"]["hebrew"]["ids"] == heb, p.name
        diff = np.array(j["sets"]["hebrew"]["nats"]) - np.array(base["hebrew"]["nats"])
        if j["name"] in printed_h:
            assert abs(printed_h[j["name"]]["minus base"]["hebrew"][0] - diff.mean()) < 1e-9, p.name
        files += 1
        most = max(most, abs(diff.mean() - diff[~ha].mean()))
        if j["name"] in ("ministral3_8b_tongues_true_w_x0.25", "ministral3_8b_tongues_true_w_s2_x0.25", "ministral3_8b_tongues_true_x0.25", "ministral3_8b_tongues_true_s2_x0.25"):
            shown[j["name"]] = {"as printed": float(diff.mean()), "Hebrew verses alone": float(diff[~ha].mean())}
    assert len(shown) == 4
    R["speech"] = {"texts of each set that are Aramaic verses": {s: [sum(it[0] in ARAM for it in v), len(v)] for s, v in hs.items()},
                   "the Aramaic verses of the set `hebrew`": sorted((v for v in heb if v in ARAM), key=key),
                   "the set `hebrew`, arm minus base in nats a text": shown, "arms scored on it": files,
                   "largest change in that column of any arm when the Aramaic verse is left out": most}

    rows, table_sha = words_probe.load_table()
    twin = words_probe.twin_test(words_probe.verses("BSB"))
    alone = {"phrases of the table by the publisher's mark": dict(Counter(r["lang"] for r in rows))}
    for name, file, saved_as in (("this round's unread verses", "unread.json", "read_base.json"), ("the verses neither round read", "unread_r2.json", "read_base_r2.json")):
        un = set(load(T3 / file))
        pool = [i for i, r in enumerate(rows) if r["v"] in un and not r["early"]]
        sets = {"drawn together": words_probe.drawn_together(rows, pool, twin), "held apart": words_probe.held_apart(rows, pool, twin)}
        sha = f"{zlib.crc32(json.dumps([[s[kk].tolist() for kk in ('near', 'far')] for s in sets.values()]).encode()):08x}"
        sv = load(HERE / "runs" / "words" / saved_as)
        assert sha == sv["pairs_sha"] and table_sha == sv["table_sha"], name       # the very comparisons the round read
        out = {"verses": len(un), "Aramaic verses": len(un & ARAM), "phrases": len(pool), "phrases marked Aramaic": sum(rows[i]["lang"] == "arc" for i in pool)}
        for kind, s in sets.items():
            assert len(s["near"]) == sv["counts"][f"{kind}: pairs"]
            mixed = sum(len({rows[int(i)]["lang"] for i in list(n) + list(f)}) > 1 for n, f in zip(s["near"], s["far"]))
            out[kind] = {"comparisons": int(len(s["near"])), "within Aramaic": int(sum(rows[int(i)]["lang"] == "arc" for i in s["near"][:, 0])), "joining two languages": int(mixed)}
        alone[name] = out
    R["the English read alone"] = alone

    (T3 / "aramaic.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    (T3 / "aramaic.md").write_text(markdown(R), encoding="utf-8", newline="\n")
    print(markdown(R))


def markdown(R):
    L, t, v, w = R["language"], R["training"], R["before training, the verse"], R["before training, the word"]
    p, s, a = R["the pairing on unread chapters"], R["speech"], R["the English read alone"]
    share = lambda x: f"{pct(x[0] / x[1])} ({x[0]:,} of {x[1]:,})"
    ref = lambda x: x.replace(".", " ", 1).replace(".", ":")
    out = ["# Round 3: the Aramaic verses among those labelled Hebrew", "",
           "Generated by `tongues_aramaic.py` from the round's saved files; no model is loaded and nothing is trained. The round's scripts label every "
           "verse of the Hebrew Bible file \"H\". Here the Aramaic verses are told apart by the Open Scriptures Hebrew Bible's tag on each word. "
           "Every figure split below was first rebuilt from the saved files and came out as the round printed it. Verse numbers are the English Bible's.", "",
           "## The Aramaic of the Old Testament", "", "| | |", "|---|---|",
           f"| Word entries in the Hebrew Bible file | {L['word entries']:,} |", f"| Tagged Aramaic | {L['tagged Aramaic']:,} |",
           f"| Aramaic words as written (the margin's readings left out) | {L['Aramaic words as written']:,} |",
           f"| Verses with an Aramaic word | {L['verses with an Aramaic word']} |", f"| Wholly Aramaic | {L['wholly Aramaic']} |",
           "| Hebrew and Aramaic in one verse (Hebrew words, Aramaic words, as written) | " + "; ".join(f"{ref(x)} ({h}, {n})" for x, (h, n) in L["Hebrew and Aramaic in one verse"].items()) + " |",
           f"| Rows the publisher's word-by-word table marks Aramaic | {L['rows the table marks Aramaic']} (all but " + ", ".join(ref(x) for x in L["tagged Aramaic and not marked by the table"]) + ") |", "",
           "## What the round trained on", "", "| | |", "|---|---|",
           f"| Verses read | {t['verses read']:,} |", f"| Labelled Hebrew; labelled Greek | {t['labelled Hebrew']:,}; {t['labelled Greek']:,} |",
           f"| Aramaic among those labelled Hebrew | {t['Aramaic among those labelled Hebrew']} ({t['wholly Aramaic']} wholly; the other is Daniel 2:4) |",
           f"| Hebrew alone | {t['Hebrew alone']:,} |",
           f"| English words trained on | {t['English words trained on']:,} |", f"| In the Aramaic verses | {t['in the Aramaic verses']:,} |",
           f"| Drawn to an Aramaic word | {t['drawn to an Aramaic word']:,} |",
           f"| Steps; with an Aramaic verse; wholly Aramaic | {t['steps']}; {t['steps with an Aramaic verse']}; {t['wholly Aramaic steps']} |",
           "| Steps holding both languages (verses, Aramaic verses) | " + "; ".join(f"{c.replace('.', ' ')} ({n}, {m})" for c, (n, m) in t["steps of both languages"].items()) + " |",
           f"| Phrases joined to their original word: Aramaic verses read; Hebrew verses read | {pct(t['phrases joined to their original word, Aramaic verses read'])}; {pct(t['phrases joined to their original word, Hebrew verses read'])} |",
           "", "| Chapter | Aramaic verses | How many | The chapter in round 3 | Read |", "|---|---|---|---|---|"]
    out += [f"| {c.replace('.', ' ')} | {lo}–{hi} | {n} | {f} | {r} |" if lo != hi else f"| {c.replace('.', ' ')} | {lo} | {n} | {f} | {r} |" for c, (lo, hi, n, f, r) in t["by chapter"].items()]
    out += ["", "Every Aramaic verse: " + "; ".join(f"{k} {n}" for k, n in t["every Aramaic verse"].items()) + ".", "",
            "## Before training: base's figures on the sample of training chapters", "",
            f"The sample holds {v['consonants']['verses']:,} verses labelled Hebrew; {v['consonants']['Aramaic verses']} are Aramaic, in " +
            ", ".join(f"{c.replace('.', ' ')} ({n})" for c, n in v["chapters of the Aramaic verses"].items()) +
            ". \"As printed\" subtracts one mean place for everything labelled Hebrew, as the round did.", "",
            "| Figure | As printed | On the Aramaic verses | On the Hebrew verses | Aramaic, each language on its own mean | Hebrew, the same |", "|---|---|---|---|---|---|"]
    for form, name in (("consonants", "An English verse nearest its own original in its chapter, consonants only"), ("points", "The same, pointed")):
        x = v[form]
        out.append(f"| {name} | {pct(x['as printed'])} | {share(x['on the Aramaic verses'])} | {share(x['on the Hebrew verses'])} | {share(x['each language on its own mean, Aramaic'])} | {share(x['each language on its own mean, Hebrew'])} |")
    out.append(f"| An English word nearest its own original word in its verse | {pct(w['as printed'])} | {share(w['on the Aramaic verses'])} | {share(w['on the Hebrew verses'])} | "
               f"{share(w['each language on its own mean, Aramaic'])} | {share(w['each language on its own mean, Hebrew'])} |")
    x = v["the same verses, BSB against KJV"]
    out += ["", f"The same verses, the BSB verse nearest its own KJV verse: {share(x['on the Aramaic verses'])} on the Aramaic verses, {share(x['on the Hebrew verses'])} on the Hebrew.", "",
            "| Tokens a verse | As printed | Aramaic verses | Hebrew verses |", "|---|---|---|---|"]
    out += [f"| {name} | {v[k_]['as printed']:.1f} | {v[k_]['Aramaic verses']:.1f} | {v[k_]['Hebrew verses']:.1f} |" for k_, name in (("tokens a verse, consonants", "Consonants only"), ("tokens a verse, points", "Pointed"))]
    out += ["", "## After training", "", "| | |", "|---|---|",
            f"| The pairing: unread verses of the sample; Aramaic among them | {p['verses of the sample']:,}; {p['Aramaic among them']} |",
            "| Chapters kept unread that hold Aramaic | " + ", ".join(c.replace(".", " ") for c in p["chapters kept unread that hold Aramaic"]) + " |",
            f"| Unread verses counted in all; Aramaic among them | {p['unread verses counted']:,}; {p['Aramaic among all of them']} |",
            "| Speech: Aramaic verses in each set of texts | " + "; ".join(f"`{k}` {n} of {m}" for k, (n, m) in s["texts of each set that are Aramaic verses"].items()) + " |",
            "| The Aramaic verse of the set `hebrew` | " + ", ".join(ref(x) for x in s["the Aramaic verses of the set `hebrew`"]) + " |",
            f"| Largest change in the `hebrew` column of any of the {s['arms scored on it']} arms scored when that verse is left out | {s['largest change in that column of any arm when the Aramaic verse is left out']:.2f} nats a text |",
            "", "| The set `hebrew`, arm minus base, nats a text | As printed | Hebrew verses alone |", "|---|---|---|"]
    out += [f"| `{k.replace('ministral3_8b_', '')}` | {x['as printed']:+.2f} | {x['Hebrew verses alone']:+.2f} |" for k, x in s["the set `hebrew`, arm minus base in nats a text"].items()]
    out += ["", "In the arm names `_w` marks the exact-words recipe (without it, place only), `_s2` the second run, and `x0.25` a quarter of the full strength."]
    out += ["", "The English read alone (`words_probe.py`) keeps the publisher's own mark, in which Aramaic is a language of its own (phrases of the table: " +
            ", ".join(f"`{k}` {n:,}" for k, n in a["phrases of the table by the publisher's mark"].items()) + "), and compares a word only with words of its own language. "
            "A phrase that begins within its verse's first three words has no context and no reading uses it; the two columns of phrases leave those out.", "",
            "| Verses read | Verses | Aramaic verses | Phrases not early | Not early, marked Aramaic | Held apart: comparisons; within Aramaic; joining two languages | Drawn together: the same |", "|---|---|---|---|---|---|---|"]
    for name in ("this round's unread verses", "the verses neither round read"):
        x = a[name]
        f = lambda k_: f"{x[k_]['comparisons']:,}; {x[k_]['within Aramaic']}; {x[k_]['joining two languages']}"
        out.append(f"| {name[0].upper() + name[1:]} | {x['verses']:,} | {x['Aramaic verses']} | {x['phrases']:,} | {x['phrases marked Aramaic']} | {f('held apart')} | {f('drawn together')} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
