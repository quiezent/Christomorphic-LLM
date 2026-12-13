"""Rounds 1, 4 and 5 after the fact: the Aramaic verses among the texts read "in Hebrew" (or "in Hebrew or Greek").

Round 1's language probe (probe.py, `items_for_languages` and `report`) reads 300 Old Testament verses from the Westminster
Leningrad Codex file, with another verse of the same book beside each as a control. Rounds 4 and 5 (whole_probe.py `texts` and
`report`; whole_order.py `report`) read 300 verses of the set "other" in their original language, the Hebrew from the same file
and the Greek from the SBLGNT. Every row of the Hebrew file is read as Hebrew by those scripts. Some verses of Daniel (and of
Ezra, Jeremiah and Genesis) are Aramaic. This script finds them and recounts what the three records print about the original
languages, with and without them. CPU only: it loads no model and trains nothing; it reads the saved score files.

The language of a word is the first letter of its morphology code in the Open Scriptures Hebrew Bible's tagging of the
Westminster Leningrad Codex (H Hebrew, A Aramaic), as data/orig/WLC.jsonl holds it. A verse is called Aramaic when it holds one
or more words tagged A (all the verses met below are wholly Aramaic; the counts are listed).

Round 1: every figure of section 6 of the record that concerns the Hebrew texts, and every cell of the table of
link_and_language_probe_tables.md for the Hebrew set (pointed Hebrew, consonants only, the Septuagint on the same verses and the
English of the same verses), is first rebuilt from runs/probe/*_languages.json with all 300 verses and must come out as printed;
then it is rebuilt without the items whose own verse or whose control verse is Aramaic.

Rounds 4 and 5: the column "Hebrew or Greek" of the table of final adapters minus base (every adapter and strength, both
recipes) is rebuilt from the saved probe files with all 300 verses, interval included (the same chapter resampling, the same
seeds), and must come out as printed; then it is rebuilt without the Aramaic verse. The bootstrap of the interval draws by
chapter: when the verse's chapter holds no other verse of the set the chapter drops out and the draws no longer line up with
the published ones, so the change in an interval's end then also holds the change of the draws. The change in the point
estimate (the mean) does not. For rounds 4 and 5 three numbers are given: the largest change of a mean, the largest change of an
interval end when the published resampling draws are kept (the verse simply absent from its chapter), and the largest change of
an interval end when the intervals are drawn afresh.

To run it needs the saved score files under runs/ (the probe scores of rounds 1, 4 and 5) and the texts under data/ (the
Hebrew Bible file with its word tagging); neither is in the public repository. The printed values it holds as constants
(R1_TABLE, R1_PROSE, R4, R5, R4_TEXT) were checked against the public tables, and the script stops if what it rebuilds from the
saved files with all the verses is not what they print.

    python aramaic_other_rounds.py       # -> runs/tongues/aramaic_other_rounds.json and runs/tongues/aramaic_other_rounds.md
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import probe
import whole_probe as wp

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "tongues"
DASH = "–"

# ---- what the three records print (copied from the public records and their evidence tables) -------------------------------
# Round 1, evidence table, the rows for the Hebrew set: bits, shuffling costs, log2 n!, translation gain, share of English,
# famous / obscure ratio, bits in the second half. "-" stands for the dash the table prints where a text has no translation.
R1_TABLE = {
    ("orig", "olmo3_7b"): ["568", "+25", "30", "+21.94 (+19.68 to +24.26)", "12%", "3.03 / 3.01", "0.44"],
    ("orig", "ministral3_8b"): ["215", "+119", "30", "+32.18 (+30.63 to +33.89)", "33%", "2.41 / 2.11", "0.37"],
    ("orig", "gemma4_e4b"): ["449", "+88", "30", "+66.87 (+62.76 to +71.37)", "28%", "1.87 / 1.87", "0.41"],
    ("cons", "olmo3_7b"): ["277", "+13", "30", "+21.57 (+19.08 to +24.16)", "11%", "1.46 / 1.48", "0.45"],
    ("cons", "ministral3_8b"): ["168", "+45", "30", "+28.00 (+26.30 to +29.75)", "29%", "1.89 / 1.65", "0.40"],
    ("cons", "gemma4_e4b"): ["305", "+20", "30", "+60.96 (+56.66 to +65.40)", "25%", "1.28 / 1.28", "0.41"],
    ("lxx", "olmo3_7b"): ["426", "+75", "70", "+28.11 (+25.48 to +30.95)", "15%", "2.24 / 2.32", "0.42"],
    ("lxx", "ministral3_8b"): ["222", "+121", "70", "+23.41 (+21.56 to +25.33)", "25%", "2.35 / 2.27", "0.39"],
    ("lxx", "gemma4_e4b"): ["411", "+143", "70", "+57.28 (+52.88 to +61.97)", "24%", "1.63 / 1.78", "0.41"],
    ("english", "olmo3_7b"): ["194", "+157", "84", DASH, DASH, "1.00 / 1.00", "0.42"],
    ("english", "ministral3_8b"): ["101", "+189", "84", DASH, DASH, "1.00 / 1.00", "0.28"],
    ("english", "gemma4_e4b"): ["243", "+232", "84", DASH, DASH, "1.00 / 1.00", "0.35"],
}
R1_COLUMNS = ["bits", "shuffling costs", "log2 n!", "translation gain", "share of English", "famous / obscure", "bits in second half"]
R1_TEXTS = {"orig": "Hebrew, pointed", "cons": "Hebrew, consonants only", "lxx": "Septuagint, same verses", "english": "English, OT verses"}
# Round 1, section 6 of the record, as printed (the sentences about the Hebrew):
R1_PROSE = {
    "Ministral has the lowest bits a verse on every text": "yes",
    "Shuffling the words of consonantal Hebrew costs this many times the information in the word order": "1.5",
    "The Hebrew carries this share of the English, lowest of pointed and consonants": "29%",
    "The Hebrew carries this share of the English, highest of pointed and consonants": "33%",
    "The Septuagint carries this share of the English": "25%",
    "The Hebrew helps in this share of verses, lowest of pointed and consonants": "97%",
    "The Hebrew helps in this share of verses, highest of pointed and consonants": "100%",
}
# Round 4 (evidence table readings_w1_w2.md) and round 5 (readings_r1_r2_r3.md), column "Hebrew or Greek": (recipe, row) -> cell
R4 = {
    ("all", "canon run 1, 1"): "-6.26 (-7.25 to -5.30)",
    ("all", "canon run 1, 0.5"): "+0.19 (-0.28 to +0.71)",
    ("all", "canon run 1, 0.25"): "+1.03 (+0.76 to +1.31)",
    ("all", "canon run 2, 1"): "-7.35 (-8.50 to -6.17)",
    ("all", "canon run 2, 0.5"): "+0.36 (-0.18 to +0.91)",
    ("all", "canon run 2, 0.25"): "+1.08 (+0.80 to +1.38)",
    ("all", "scrambled run 1, 1"): "-7.04 (-8.09 to -6.02)",
    ("all", "scrambled run 1, 0.5"): "-0.31 (-0.76 to +0.14)",
    ("all", "scrambled run 1, 0.25"): "+0.43 (+0.20 to +0.66)",
    ("all", "stories, 1"): "-19.32 (-20.44 to -18.28)",
    ("all", "stories, 0.5"): "-5.79 (-6.28 to -5.33)",
    ("all", "stories, 0.25"): "-1.47 (-1.69 to -1.25)",
    ("qkv", "canon run 1, 1"): "-2.29 (-3.16 to -1.43)",
    ("qkv", "canon run 1, 0.5"): "+1.00 (+0.57 to +1.43)",
    ("qkv", "canon run 1, 0.25"): "+0.94 (+0.71 to +1.17)",
    ("qkv", "canon run 2, 1"): "-3.88 (-4.91 to -2.83)",
    ("qkv", "canon run 2, 0.5"): "+0.84 (+0.39 to +1.33)",
    ("qkv", "canon run 2, 0.25"): "+0.90 (+0.66 to +1.15)",
    ("qkv", "scrambled run 1, 1"): "-2.27 (-3.19 to -1.41)",
    ("qkv", "scrambled run 1, 0.5"): "+0.71 (+0.25 to +1.16)",
    ("qkv", "scrambled run 1, 0.25"): "+0.96 (+0.72 to +1.20)",
    ("qkv", "stories, 1"): "-19.85 (-21.25 to -18.52)",
    ("qkv", "stories, 0.5"): "-4.33 (-4.87 to -3.80)",
    ("qkv", "stories, 0.25"): "-0.92 (-1.16 to -0.67)",
}
R5 = {
    ("all", "canon run 1, 1"): "-6.26 (-7.25 to -5.30)",
    ("all", "canon run 1, 0.5"): "+0.19 (-0.29 to +0.70)",
    ("all", "canon run 1, 0.25"): "+1.03 (+0.77 to +1.30)",
    ("all", "chrono run 1, 1"): "-5.16 (-6.09 to -4.27)",
    ("all", "chrono run 1, 0.5"): "+0.75 (+0.28 to +1.26)",
    ("all", "chrono run 1, 0.25"): "+1.22 (+0.96 to +1.50)",
    ("all", "chrono run 2, 1"): "-6.72 (-7.67 to -5.79)",
    ("all", "chrono run 2, 0.5"): "-0.44 (-0.95 to +0.08)",
    ("all", "chrono run 2, 0.25"): "+0.82 (+0.55 to +1.11)",
    ("all", "blocks run 1, 1"): "-6.83 (-7.82 to -5.81)",
    ("all", "blocks run 1, 0.5"): "+0.39 (-0.06 to +0.87)",
    ("all", "blocks run 1, 0.25"): "+0.96 (+0.71 to +1.22)",
    ("qkv", "canon run 1, 1"): "-2.29 (-3.14 to -1.46)",
    ("qkv", "canon run 1, 0.5"): "+1.00 (+0.59 to +1.43)",
    ("qkv", "canon run 1, 0.25"): "+0.94 (+0.71 to +1.17)",
    ("qkv", "chrono run 1, 1"): "-2.68 (-3.53 to -1.83)",
    ("qkv", "chrono run 1, 0.5"): "+0.83 (+0.41 to +1.24)",
    ("qkv", "chrono run 1, 0.25"): "+0.84 (+0.61 to +1.07)",
    ("qkv", "chrono run 2, 1"): "-4.17 (-5.15 to -3.21)",
    ("qkv", "chrono run 2, 0.5"): "+0.48 (+0.00 to +0.96)",
    ("qkv", "chrono run 2, 0.25"): "+0.87 (+0.61 to +1.14)",
    ("qkv", "blocks run 1, 1"): "-3.80 (-4.77 to -2.83)",
    ("qkv", "blocks run 1, 0.5"): "+0.76 (+0.28 to +1.27)",
    ("qkv", "blocks run 1, 0.25"): "+0.94 (+0.68 to +1.21)",
}
# the four figures round 4's own record gives in its text for the Hebrew or Greek texts (the cells above, named again)
R4_TEXT = {("all", "canon run 1, 1"): "-6.26", ("all", "canon run 2, 1"): "-7.35", ("all", "canon run 1, 0.25"): "+1.03", ("qkv", "canon run 1, 1"): "-2.29"}
# Round 1: the four kinds of rows of the table for the same 300 verses. Only the two Hebrew texts carry the label at issue (two of their
# verses are Aramaic); the Septuagint and English rows read the same verses in Greek and in English, and their labels are right.
R1_GROUPS = {"Hebrew texts": (R1_TEXTS["orig"], R1_TEXTS["cons"]), "Septuagint rows": (R1_TEXTS["lxx"],), "English rows": (R1_TEXTS["english"],)}
R1_SEPTUAGINT = "The Septuagint carries this share of the English"       # the one sentence of section 6 that is about the Septuagint
NUMBER_WORDS = {1: "one", 2: "two"}


def check(cond, msg):
    if not cond:
        sys.exit("STOP: " + msg)


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def bible_order():
    """verse -> its place in the Bible's order (the order of the rows of the Hebrew Bible file, Genesis to Malachi)."""
    ids = [r["id"] for r in jl(HERE / "data" / "orig" / "WLC.jsonl")]
    check(len(set(ids)) == len(ids) and ids[0] == "Gen.1.1" and ids[-1].startswith("Mal."), "the Hebrew Bible file is not in the Bible's order")
    return {v: n for n, v in enumerate(ids)}


def aramaic_verses():
    """verse -> [Hebrew words, Aramaic words], for every verse of the Hebrew Bible file that holds a word tagged Aramaic."""
    out = {}
    letters = Counter()
    for r in jl(HERE / "data" / "orig" / "WLC.jsonl"):
        c = Counter((w.get("morph") or "?")[0] for w in r["words"])
        letters.update(c)
        if c["A"]:
            out[r["id"]] = [c["H"], c["A"]]
    check(set(letters) == {"H", "A"}, f"morph codes begin with {sorted(letters)}")
    return out


# ============================================================ round 1
def r1_figures(items, langs, drop):
    """Every figure of probe.report's Hebrew rows, from the saved scores, leaving out the items in `drop` (indices of items)."""
    fmt = lambda t: f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})"
    texts = [("orig", "after_verse", "after_other"), ("cons", "after_cons", "after_cons_other"), ("lxx", "after_lxx", "after_lxx_other"), ("english", None, None)]
    fig, helps = {}, {}
    for model, j in langs.items():
        d = j["langs"]["hebrew"]
        its = items[:d["n"]]
        eng_all = d["alone"]["english"]
        eng = {i: -s / math.log(2) for i, s in zip(eng_all["items"], eng_all["sum"]) if i not in drop}
        for k, tv, to in texts:
            A = d["alone"][k]
            keep = [p for p, i in enumerate(A["items"]) if i not in drop]
            ids = [A["items"][p] for p in keep]
            bits = -np.array([A["sum"][p] for p in keep]) / math.log(2)
            S = d["alone"][k + "_shuffled"]
            pos = {i: p for p, i in enumerate(S["items"])}
            sh = -np.array([S["sum"][pos[i]] for i in ids]) / math.log(2)
            n_w = np.array([len(probe.words(its[i]["orig" if k == "cons" else k])) for i in ids])
            lfact = np.array([math.lgamma(n + 1) / math.log(2) for n in n_w])
            ratio = np.array([b / eng[i] for b, i in zip(bits, ids)])
            fame = np.array([its[i]["fame"] for i in ids])
            lo, hi = np.quantile(fame, [1 / 3, 2 / 3])
            fam = f"{ratio[fame > hi].mean():.2f} / {ratio[fame <= lo].mean():.2f}" if (fame > hi).any() and (fame <= lo).any() else DASH
            half = f"{np.mean([sum(A['per_token'][p][len(A['per_token'][p]) // 2:]) / sum(A['per_token'][p]) if sum(A['per_token'][p]) else np.nan for p in keep]):.2f}"
            gain = share = DASH
            raw = {"bits": float(bits.mean()), "shuffling costs": float((sh - bits).mean()), "log2 n!": float(lfact.mean()),
                   "shuffle over log2 n!": float((sh - bits).mean() / lfact.mean())}
            if tv:
                T, O = d["translation"][tv], d["translation"][to]
                kp = [p for p, i in enumerate(T["items"]) if i not in drop]
                tids = [T["items"][p] for p in kp]
                g = (np.array([T["sum"][p] for p in kp]) - np.array([O["sum"][p] for p in kp])) / math.log(2)
                b = probe.boot(g, tids, np.random.default_rng(4))
                gain = fmt(b)
                gs = [gi / eng[i] for gi, i in zip(g, tids)]
                share = f"{np.mean(gs):.0%}"
                raw.update({"translation gain": float(b[0]), "gain low": float(b[1]), "gain high": float(b[2]), "share of English": float(np.mean(gs)),
                            "verses helped": float((g > 0).mean()), "items": len(g)})
                helps[(k, model)] = float((g > 0).mean())
            fig[(k, model)] = {"cells": [f"{bits.mean():.0f}", f"{(sh - bits).mean():+.0f}", f"{lfact.mean():.0f}", gain, share, fam, half], "raw": raw, "n": len(ids)}
    # the sentences of section 6
    lowest = all(min(langs, key=lambda m: fig[(k, m)]["raw"]["bits"]) == "ministral3_8b" for k, *_ in texts)
    mz = lambda k: fig[(k, "ministral3_8b")]["raw"]
    shares = [mz(k)["share of English"] for k in ("orig", "cons")]
    helped = [mz(k)["verses helped"] for k in ("orig", "cons")]
    prose = {"Ministral has the lowest bits a verse on every text": ("yes" if lowest else "no", None),
             "Shuffling the words of consonantal Hebrew costs this many times the information in the word order": (f"{mz('cons')['shuffle over log2 n!']:.1f}", mz("cons")["shuffle over log2 n!"]),
             "The Hebrew carries this share of the English, lowest of pointed and consonants": (f"{min(shares):.0%}", min(shares)),
             "The Hebrew carries this share of the English, highest of pointed and consonants": (f"{max(shares):.0%}", max(shares)),
             "The Septuagint carries this share of the English": (f"{mz('lxx')['share of English']:.0%}", mz("lxx")["share of English"]),
             "The Hebrew helps in this share of verses, lowest of pointed and consonants": (f"{min(helped):.0%}", min(helped)),
             "The Hebrew helps in this share of verses, highest of pointed and consonants": (f"{max(helped):.0%}", max(helped))}
    return fig, prose


def round1(ARAM):
    items = probe.items_for_languages()["hebrew"]
    check(len(items) == 300, "300 Hebrew items")
    langs = {m: load(probe.OUT / f"{m}_languages.json") for m in ("olmo3_7b", "ministral3_8b", "gemma4_e4b")}
    for m, j in langs.items():
        check(j["items_sha"] == probe.sha(probe.OUT / "language_items.json"), f"{m}: scored on other items than language_items.json")
        check(j["langs"]["hebrew"]["n"] == 300, f"{m}: not 300 Hebrew items")
    order = bible_order()
    in_order = lambda vs: sorted(vs, key=order.__getitem__)
    own = in_order(x["id"] for x in items if x["id"] in ARAM)
    other = in_order(x["id"] for x in items if x["other_id"] in ARAM)
    own_or_other = in_order(x["id"] for x in items if x["id"] in ARAM or x["other_id"] in ARAM)
    drop = {n for n, x in enumerate(items) if x["id"] in ARAM or x["other_id"] in ARAM}
    control = {x["id"]: x["other_id"] for x in items}
    pairs = {v: control[v] for v in own_or_other}
    check(len({x["id"] for x in items}) == 300, "items repeat a verse")
    all_, prose_all = r1_figures(items, langs, set())
    # asserts: as printed
    for key, printed in R1_TABLE.items():
        check(all_[key]["cells"] == printed, f"round 1 {key}: printed {printed}, rebuilt {all_[key]['cells']}")
    for k, printed in R1_PROSE.items():
        check(prose_all[k][0] == printed, f"round 1 section 6, {k}: printed {printed}, rebuilt {prose_all[k][0]}")
    wo, prose_wo = r1_figures(items, langs, drop)
    cells = []
    for key, printed in R1_TABLE.items():
        for c, col in enumerate(R1_COLUMNS):
            cells.append({"text": R1_TEXTS[key[0]], "model": key[1], "figure": col, "as printed": printed[c], "with all": all_[key]["cells"][c],
                          "without Aramaic": wo[key]["cells"][c], "changed at printed precision": all_[key]["cells"][c] != wo[key]["cells"][c]})
    sentences = []
    for k, printed in R1_PROSE.items():
        sentences.append({"figure": k, "as printed": printed, "with all": prose_all[k][0], "without Aramaic": prose_wo[k][0],
                          "unrounded with all": prose_all[k][1], "unrounded without": prose_wo[k][1], "changed at printed precision": prose_all[k][0] != prose_wo[k][0]})
    raw = {f"{k[0]}|{k[1]}": {"with all": all_[k]["raw"], "without Aramaic": wo[k]["raw"], "verses": [all_[k]["n"], wo[k]["n"]]} for k in R1_TABLE}
    counts = {}
    for group, labels in R1_GROUPS.items():       # computed from the cells: how many cells each kind of row has, and how many print differently
        sel = [c for c in cells if c["text"] in labels]
        counts[f"table cells, {group}"] = len(sel)
        counts[f"table cells that print differently without the Aramaic verses, {group}"] = sum(c["changed at printed precision"] for c in sel)
    check(sum(v for k, v in counts.items() if k.startswith("table cells, ")) == len(cells), "the groups of rows do not cover the table")
    heb_sentences = [s for s in sentences if s["figure"] != R1_SEPTUAGINT]
    check(len(heb_sentences) == len(sentences) - 1, "the Septuagint sentence is not among those of section 6")
    return {"hebrew items": len(items), "items whose own verse is Aramaic": own, "items whose control verse is Aramaic": other,
            "control verses that are Aramaic": in_order({control[v] for v in other}),
            "items left out": own_or_other, "control verse of each": pairs, "items kept": len(items) - len(drop),
            "section 6 sentences": sentences, "table cells": cells, "unrounded": raw, **counts,
            "section 6 sentences about the Hebrew that print differently without the Aramaic verses": sum(s["changed at printed precision"] for s in heb_sentences),
            "cells changed at printed precision": sum(c["changed at printed precision"] for c in cells),
            "sentences changed at printed precision": sum(s["changed at printed precision"] for s in sentences)}


# ============================================================ rounds 4 and 5
def same_draws(x, groups, keep, rng):
    """wp.clustered with the draws it makes for all the verses, the left-out verses simply absent from whichever chapter they sit in: the
    interval then differs from the published one by the verse alone and not by the change of draws. Returns mean, low, high."""
    x, groups = np.asarray(x, dtype=float), np.asarray(groups)
    ids = sorted(set(groups.tolist()))
    members = [np.flatnonzero((groups == g) & keep) for g in ids]
    means = [x[np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))])].mean() for _ in range(wp.DRAWS)]
    return float(x[keep].mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def original_columns(probes, base, ids, aram_at, seed0, rows, printed):
    """The column 'Hebrew or Greek' of the table of final adapters minus base, as whole_probe.report (round 4) and
    whole_order.report (round 5) build it: a verse without its last token, adapter minus base, the mean and a 95% interval from
    resampling chapters (2000 draws), each cell with its own draws."""
    seed = lambda *k: np.random.default_rng([seed0] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])
    fmt = lambda t, d=2: f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"
    body = lambda sc: np.array(sc["original"]["nats"]) - np.array(sc["original"]["last"])
    b = body(base)
    chap = lambda vs: [".".join(v.split(".")[:2]) for v in vs]
    keep = np.array([i not in aram_at for i in range(len(ids))])
    out = []
    for recipe in wp.RECIPES:
        for label, name, c, scale in rows[recipe]:
            sc = probes[name]["scores"][f"end|{scale}"]
            check("original" in sc and "prose" in sc, f"{name} end|{scale} is not scored")
            x = body(sc) - b
            s = seed(recipe, f"or{c}{scale}")
            t_all = wp.clustered(x, chap(ids), s)
            s = seed(recipe, f"or{c}{scale}")
            t_wo = wp.clustered(x[keep], [g for g, k in zip(chap(ids), keep) if k], s)
            t_same = same_draws(x, chap(ids), keep, seed(recipe, f"or{c}{scale}"))
            out.append({"recipe": recipe, "row": label, "as printed": printed[(recipe, label)], "with all": fmt(t_all), "without Aramaic": fmt(t_wo),
                        "numbers with all": [float(v) for v in t_all], "numbers without": [float(v) for v in t_wo],
                        "changes": [float(w - a) for a, w in zip(t_all, t_wo)],
                        "numbers without, same draws": list(t_same), "changes, same draws": [float(w - a) for a, w in zip(t_all, t_same)]})
    return out


def other_round(name, aram, probe_dirs, rows_for, seed0, printed):
    S = load(HERE / "runs" / ("whole" if name == "round 4" else "order") / "sets.json")
    now = wp.sha(HERE / "runs" / ("whole" if name == "round 4" else "order") / "sets.json")
    runs = {}
    for folder in probe_dirs:
        for p in sorted(folder.glob("*.json")):
            j = load(p)
            if not j.get("limit") and j.get("sets_sha256") == now:
                runs[("again:" + p.stem) if (folder.parent.name == "order" and "_canon_" in p.stem) else p.stem] = j   # round 5 keeps its canon runs trained again apart from round 4's
    check("base" in runs, f"{name}: no base file with the present sets.json")
    base = runs["base"]["scores"]["base|1"]
    ids = runs["base"]["original_ids"]
    check(all(r["original_ids"] == ids for r in runs.values()), f"{name}: the files do not all score the same verses")
    check(len(ids) == 300 and len(S["other"]) == 300 and set(ids) <= set(S["other"]), f"{name}: the original verses are not the 300 of 'other'")
    ot = {r["id"] for r in jl(HERE / "data" / "orig" / "WLC.jsonl")}
    ids_ot = [v for v in ids if v in ot]
    ids_aram = [v for v in ids if v in aram]
    aram_at = {i for i, v in enumerate(ids) if v in aram}
    rows = rows_for(runs)
    cells = original_columns(runs, base, ids, aram_at, seed0, rows, printed)
    for c in cells:
        check(c["with all"] == c["as printed"], f"{name}, {c['recipe']}, {c['row']}: printed {c['as printed']}, rebuilt {c['with all']}")
        check(abs(c["changes"][0] - c["changes, same draws"][0]) < 1e-12, f"{name}, {c['recipe']}, {c['row']}: the mean differs between the two ways of drawing")
    chapters = Counter(".".join(v.split(".")[:2]) for v in ids)
    return {"verses read in their original language": len(ids), "from the Old Testament": len(ids_ot), "Aramaic": ids_aram,
            "words Hebrew and Aramaic of each": {v: aram[v] for v in ids_aram},
            "verse list sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
            "other verses of the set in the same chapter": {v: chapters[".".join(v.split(".")[:2])] - 1 for v in ids_aram},
            "cells": cells,
            "largest change in a mean": max(abs(c["changes"][0]) for c in cells),
            "largest change in a point estimate": max(abs(c["changes"][0]) for c in cells),       # the same number under the old key
            "largest change in an interval end, published draws kept": max(max(abs(c["changes, same draws"][1]), abs(c["changes, same draws"][2])) for c in cells),
            "largest change in an interval end, drawn afresh": max(max(abs(c["changes"][1]), abs(c["changes"][2])) for c in cells),
            "largest change in an interval end": max(max(abs(c["changes"][1]), abs(c["changes"][2])) for c in cells),       # the same number as "drawn afresh", old key
            "largest change in any figure printed": max(max(abs(v) for v in c["changes"]) for c in cells),
            "largest change in any figure printed, same draws": max(max(abs(v) for v in c["changes, same draws"]) for c in cells),
            "cells whose printed text changes": sum(c["with all"] != c["without Aramaic"] for c in cells)}


def md_table(rows, head):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def markdown(R):
    """The Markdown file, from the JSON alone."""
    r1, r4, r5 = R["round 1"], R["round 4"], R["round 5"]
    pct1 = lambda x: f"{100 * x:.1f}%"
    count_line = lambda g, what: f"{r1[f'table cells that print differently without the Aramaic verses, {g}']} of the {r1[f'table cells, {g}']} cells for the {what} print differently"
    hebrew = lambda s: s["figure"] != R1_SEPTUAGINT
    sept = next(s for s in r1["section 6 sentences"] if s["figure"] == R1_SEPTUAGINT)
    n_own, n_kept = len(r1["items whose own verse is Aramaic"]), r1["items kept"]
    check(n_own in NUMBER_WORDS and r1["items left out"] == r1["items whose own verse is Aramaic"], "round 1: the two verses left out are not the two Aramaic ones")
    cells_changed = lambda groups: [c for c in r1["table cells"] if c["changed at printed precision"] and c["text"] in sum((R1_GROUPS[g] for g in groups), ())]
    cell_head = ["Text", "Model", "Column", "As printed (and rebuilt, all verses)", "Without the Aramaic verses"]
    cell_rows = lambda cs: md_table([[c["text"], c["model"], c["figure"], c["as printed"], c["without Aramaic"]] for c in cs], cell_head)
    md = ["# Rounds 1, 4 and 5: Aramaic among the verses read as Hebrew", "",
          "Generated by `aramaic_other_rounds.py`, from the saved score files; nothing was run on a model. A verse is Aramaic when a word of it is tagged "
          "Aramaic in the Open Scriptures Hebrew Bible's tagging of the Westminster Leningrad Codex. Every figure marked \"as printed\" was rebuilt from the saved files "
          "with all the verses and came out as printed (the script stops otherwise); then it was rebuilt without the Aramaic verses.", "",
          "## Round 1, section 6: the Hebrew texts (the 300 Old Testament verses read as Hebrew)", "",
          f"- Aramaic among the 300 verses: {', '.join(r1['items whose own verse is Aramaic'])}. Aramaic among the comparison (\"other\") verses: "
          f"{', '.join(r1['control verses that are Aramaic'])} "
          f"(the comparison of {', '.join(r1['items whose control verse is Aramaic'])}).",
          f"- Items left out: {', '.join(r1['items left out'])} ({n_kept} kept). An item is left out when its own verse or its comparison verse is Aramaic. "
          "The famous and obscure thirds are formed again on the items kept, and the intervals of the translation gain are drawn again for them, "
          "so an interval's ends move partly by the change of draws.", "",
          "The sentences of section 6 about the Hebrew:", ""]
    md += md_table([[s["figure"], s["as printed"], s["with all"], s["without Aramaic"]] for s in r1["section 6 sentences"] if hebrew(s)], ["Figure", "As printed", "Rebuilt, all verses", "Rebuilt, without the Aramaic verses"])
    ch = cells_changed(["Hebrew texts"])
    check(len(ch) == r1["table cells that print differently without the Aramaic verses, Hebrew texts"], "round 1: the changed Hebrew cells are not those counted")
    md += ["", f"The table of the evidence file for the Hebrew set has {len(r1['table cells'])} cells (3 models, 4 texts, 7 columns); every one was rebuilt as printed. "
           f"The two Hebrew texts (pointed and consonants only) hold {r1['table cells, Hebrew texts']} of them, and {count_line('Hebrew texts', 'Hebrew texts')} without the Aramaic verses:", ""]
    md += cell_rows(ch) if ch else ["None."]
    ch = cells_changed(["Septuagint rows", "English rows"])
    md += ["", "## Round 1, the Septuagint and English rows of the same table", "",
           f"These rows read the same verses in Greek and in English, and their labels are right. They are rebuilt on the {n_kept} items kept only to show what leaving the "
           f"{NUMBER_WORDS[n_own]} verses out of the set would do: the Septuagint's share of the English, printed as {sept['as printed']}, would read {sept['without Aramaic']} "
           f"({pct1(sept['unrounded with all'])} against {pct1(sept['unrounded without'])}).", "",
           f"{count_line('Septuagint rows', 'Septuagint rows')}, and {count_line('English rows', 'English rows')}:", ""]
    md += cell_rows(ch) if ch else ["None."]
    for nm, r in (("Round 4", r4), ("Round 5", r5)):
        alone = [v for v in r["other verses of the set in the same chapter"].values()]
        md += ["", f"## {nm}: the column \"Hebrew or Greek\" (final adapters minus base, nats a text, 95% interval)", "",
               f"- The set: {r['verses read in their original language']} verses in their original language, {r['from the Old Testament']} from the Old Testament. "
               f"Aramaic: {', '.join(r['Aramaic'])} (other verses of the set from the same chapter: {', '.join(str(v) for v in alone)}).",
               f"- Without it, the largest change of a mean is {r['largest change in a mean']:.4f} nats.",
               f"- The largest change of an interval end when the published resampling draws are kept (the verse simply absent from its chapter) is {r['largest change in an interval end, published draws kept']:.4f} nats.",
               f"- The largest change of an interval end when the intervals are drawn afresh is {r['largest change in an interval end, drawn afresh']:.4f} nats"
               + (" (the verse's chapter holds no other verse of the set, so the chapter drops out of the resampling and the draws no longer line up with the published ones)." if all(v == 0 for v in alone) else ".")]
        if any(w in f"{c['with all']} {c['without Aramaic']}" for c in r["cells"] for w in ("-0.00", "+0.00")):
            md += ["- A figure printed \"-0.00\" is a value just below zero (between -0.005 and 0), and \"+0.00\" one at or just above it: both are rounded to two places and lie "
                   "within 0.005 of zero."]
        md += [""]
        md += md_table([[f"{c['row']} ({c['recipe']})", c["as printed"], c["with all"], c["without Aramaic"]] for c in r["cells"]], ["Adapter and strength (recipe)", "As printed", "Rebuilt, all verses", "Without the Aramaic verse"])
    return "\n".join(md) + "\n"


def main():
    ARAM = aramaic_verses()
    R = {"Aramaic verses in the Hebrew Bible file": len(ARAM), "wholly Aramaic": sum(1 for h, a in ARAM.values() if not h)}
    R["round 1"] = round1(ARAM)

    def r4_rows(runs):
        out = {}
        for recipe in wp.RECIPES:
            n = lambda a, k: wp.run_name(a, recipe, k)
            out[recipe] = [(f"{lab}, {sc}", n(a, k), n(a, k), sc) for (lab, a, k) in (("canon run 1", "canon", 1), ("canon run 2", "canon", 2), ("scrambled run 1", "scrambled", 1), ("stories", "stories", 1))
                           for sc in ("1", "0.5", "0.25")]
        return out

    def r5_rows(runs):
        out = {}
        for recipe in wp.RECIPES:
            n = lambda a, k: wp.run_name(a, recipe, k)
            out[recipe] = [(f"{lab} run {k}, {sc}", n(a, k), (a, k), sc) for (a, k, lab) in (("canon", 1, "canon"), ("chrono", 1, "chrono"), ("chrono", 2, "chrono"), ("blocks", 1, "blocks"))
                           for sc in ("1", "0.5", "0.25")]
        return out
    whole, order = HERE / "runs" / "whole" / "probe", HERE / "runs" / "order" / "probe"
    R["round 4"] = other_round("round 4", ARAM, [whole], r4_rows, 20261206, R4)
    for (recipe, row), v in R4_TEXT.items():          # the four figures round 4's text gives
        c = next(c for c in R["round 4"]["cells"] if c["recipe"] == recipe and c["row"] == row)
        check(c["with all"].split(" ")[0] == v, f"round 4 text: {row} {recipe} prints {v}, rebuilt {c['with all']}")
    R["round 5"] = other_round("round 5", ARAM, [whole, order], r5_rows, 20261207, R5)
    R["round 5"]["the same verses as round 4"] = R["round 5"]["verse list sha256"] == R["round 4"]["verse list sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aramaic_other_rounds.json").write_text(json.dumps(R, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    md = markdown(R)
    (OUT / "aramaic_other_rounds.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    print("\nwritten:", OUT / "aramaic_other_rounds.json", OUT / "aramaic_other_rounds.md")


if __name__ == "__main__":
    main()
