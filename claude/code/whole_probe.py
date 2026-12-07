"""Round 4's readings, by forward passes only. The rule is in whole_bible.py, fixed on 6 December 2026 before any adapter existed.

    python whole_probe.py score --arm base                           # -> runs/whole/probe/base.json
    python whole_probe.py score --arm canon --recipe all --seed 1    # every saved state of that run, at full, half and quarter strength
    python whole_probe.py report                                     # -> runs/whole/report.md

Scores are log-likelihoods in nats. Each text is scored in the training format: the start token, then the text; a text scored
after another follows it on a new line, as verses follow each other in the rows. For every item the sum over its tokens, the
last token's own log p, and whether every token but the last was the model's first choice are kept; a verse is read without its
last token (the rule says why).
  w1_nt           300 New Testament verses that share no 8-word run with the Old Testament, each alone
  w1_ctx          the same verses, each after the five verses before it in its book
  w1_quoting      100 New Testament verses that do share an 8-word run with the Old Testament, each alone (shown)
  w2              600 cross-references between books: b after a, b after a control from a's own book, and b alone
  w2_quotations   the cross-references between the Testaments that share an 8-word run (shown)
  prose_pairs     300 story openings: the second half after its own first half, after another opening's first half, and alone (shown)
  letter          600 verses, 60 from each tenth of the canon: the first third given, the rest scored
  other_*         300 verses in the BSB (the text learned), the ESV, the NKJV and the KJV, each alone
  original        the same 300 verses in Hebrew (Westminster Leningrad) or Greek (SBLGNT), each alone
  prose           300 openings of stories the stories arm did not read
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from bible import CODES, verses
from measure_base import in_venv, keep_running, load_model, ordered
from pairs_probe import shared
from probe import MODELS, budget_for, scorer, write
from whole_bible import KEY, OUT, RECIPES, rows_name, run_name, sha

HERE = Path(__file__).parent
PROBE = OUT / "probe"
STATES = {"end": "adapter", "ot": "adapter_ot", "law": "adapter_law", "gospels": "adapter_gospels"}
PLAN = [("end", 1.0), ("end", 0.5), ("end", 0.25), ("ot", 1.0), ("ot", 0.5), ("ot", 0.25), ("law", 1.0), ("law", 0.5), ("gospels", 1.0), ("gospels", 0.5)]
LIGHT = ("w1_nt", "w1_ctx", "prose", "letter")  # what the states after Deuteronomy and after John are read on
TRIPLE = ("w2", "w2_quotations", "prose_pairs")  # after a, after the control, alone
WHOLE = ("prose", "prose_pairs")  # not verses: scored with their last token
DRAWS = 2000


def texts(S, limit=0):
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    orig = {}
    for f in ("WLC", "SBLGNT"):
        for l in open(HERE / "data" / "orig" / f"{f}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            orig[r["id"]] = r["text"]
    cut = lambda x: x[:limit] if limit else x

    def before(v, n=5):
        i = index[v]
        return "\n".join(bsb[u] for u in ids[max(0, i - n):i] if u.split(".")[0] == v.split(".")[0]) or None

    def letter(v):
        w = bsb[v].split()
        k = max(3, len(w) // 3)
        return (" ".join(w[:k]), " " + " ".join(w[k:]), "")  # the space goes with the next word's token
    pair = lambda items: [(bsb[i["a"]], bsb[i["b"]]) for i in items] + [(bsb[i["control"]], bsb[i["b"]]) for i in items] + [(None, bsb[i["b"]]) for i in items]
    half = lambda t: (" ".join(t.split()[:30]), " " + " ".join(t.split()[30:]))
    n = len(cut(S["prose"]))
    own = [half(t) for t in S["prose"]]
    T = {"w1_nt": [(None, bsb[v]) for v in cut(S["w1_nt"])], "w1_ctx": [(before(v), bsb[v]) for v in cut(S["w1_nt"])],
         "w1_quoting": [(None, bsb[v]) for v in cut(S["w1_quoting"])],
         "w2": pair(cut(S["w2"])), "w2_quotations": pair(cut(S["w2_quotations"])),
         "prose_pairs": [(own[i][0], own[i][1], "") for i in range(n)] + [(own[S["prose_other"][i]][0], own[i][1], "") for i in range(n)] + [(None, own[i][1].strip()) for i in range(n)],
         "letter": [letter(v) for v in cut(S["letter"])], "prose": [(None, t) for t in cut(S["prose"])]}
    for tr in ("BSB", "ESV", "NKJV", "KJV"):
        T[f"other_{tr}"] = [(None, verses(tr)[v]) for v in cut(S["other"])]
    T["original"] = [(None, orig[v]) for v in cut(S["other"]) if v in orig]
    return T, [v for v in cut(S["other"]) if v in orig]


def score(args):
    import torch
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    T, orig_ids = texts(S, args.limit)
    PROBE.mkdir(parents=True, exist_ok=True)
    model_id, revision = MODELS[KEY]
    torch.cuda.set_per_process_memory_fraction(0.95)
    tag = (f"_limit{args.run_limit}" if args.run_limit else "")
    if args.arm == "base":
        name, plan = "base", [("base", 1.0)]
        model, tok = load_model(model_id, revision, True, cpu_words=True)
    else:
        name, plan = run_name(args.arm, args.recipe, args.seed) + tag, PLAN
        d = OUT / name
        t = json.loads((d / "train.json").read_text(encoding="utf-8"))
        if t["stop_note"]:
            raise SystemExit(f"{name} is void ({t['stop_note']}); it is not scored")
        model, tok = load_model(model_id, revision, True, str(d / "adapter"), cpu_words=True)
        for st, folder in STATES.items():
            if st != "end":
                model.load_adapter(str(d / folder), adapter_name=st)
        lora = [(n, m) for n, m in model.named_modules() if isinstance(getattr(m, "scaling", None), dict) and hasattr(m, "lora_A")]
        full = {(n, k): v for n, m in lora for k, v in m.scaling.items()}
    run = scorer(model, tok, budget_for(KEY))
    out = {"name": name, "sets_sha256": sha(OUT / "sets.json"), "limit": args.limit, "original_ids": orig_ids, "scores": {}}
    path = PROBE / (f"{name}.json" if not args.limit else f"{name}_items{args.limit}.json")
    part = path.with_suffix(".part")  # the file gets its name only when every state is in it: a step killed on the way leaves no half score behind
    t0 = time.time()
    for st, scale in plan:
        if st != "base":
            an = "default" if st == "end" else st
            model.set_adapter(an)
            for n, m in lora:
                m.scaling[an] = full[(n, an)] * scale
        res = {}
        with torch.inference_mode():
            for k, items in T.items():
                if st in ("law", "gospels") and k not in LIGHT:
                    continue
                r = run(items)
                res[k] = {"nats": [x[0] for x in r], "tokens": [x[1] for x in r], "last": [x[2][-1] for x in r], "ok": [int(all(x[4][:-1])) for x in r]}
                if k in ("w1_nt", "w1_ctx"):
                    res[k]["lp"] = [x[2] for x in r]  # token by token, to see where a loss or gain sits
        out["scores"][f"{st}|{scale:g}"] = res
        out["minutes"] = round((time.time() - t0) / 60, 1)
        write(part, out)
        print(name, st, scale, f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    part.replace(path)


def clustered(x, groups, rng):
    """Mean and a 95% interval from resampling whole groups (chapters): verses of one chapter stand or fall together."""
    x, groups = np.asarray(x, dtype=float), np.asarray(groups)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    ids = sorted(set(groups.tolist()))
    members = [np.flatnonzero(groups == g) for g in ids]
    means = [x[np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))])].mean() for _ in range(DRAWS)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign(t):
    return "above zero" if t[1] > 0 else "below zero" if t[2] < 0 else "not shown"


def report(args):
    seed = lambda *k: np.random.default_rng([20261206] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])  # each cell its own draws
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    now = sha(OUT / "sets.json")
    runs, stale = {}, []
    for p in sorted(PROBE.glob("*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        if j.get("limit"):
            continue
        (runs.__setitem__(p.stem, j) if j.get("sets_sha256") == now else stale.append(p.name))
    fmt = lambda t, d=2: f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})" if t[0] == t[0] else "no items"
    chap = lambda vs: [".".join(v.split(".")[:2]) for v in vs]
    rule = __import__("whole_bible").__doc__.split("THE READING")[1].split("    python whole_bible.py")[0]
    md = ["# Round 4: the whole Bible, read once in its own order", "", "Generated by `whole_probe.py report`. THE READING" + rule.rstrip(), ""]
    if stale:
        md += ["Left out, scored on other sets than the present sets.json: " + ", ".join(stale) + ".", ""]
    if "base" not in runs:
        md.append("Base has not been scored yet.")
        (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return print("\n".join(md))
    base = runs["base"]["scores"]["base|1"]

    def get(name, key, s, part="body"):
        """One number an item: a verse without its last token (body), its last token (last), or everything (nats)."""
        sc = base if name == "base" else runs.get(name, {}).get("scores", {}).get(key)
        if sc is None or s not in sc:
            return None
        nats, last = np.array(sc[s]["nats"]), np.array(sc[s]["last"])
        return last if part == "last" else nats if (part == "nats" or s in WHOLE) else nats - last

    def minus(x, y):
        return None if x is None or y is None else x - y

    def gain(name, key, s, which=("a", "control")):
        x = get(name, key, s)
        if x is None:
            return None
        n = len(x) // 3
        col = {"a": x[:n], "control": x[n:2 * n], "alone": x[2 * n:]}
        return col[which[0]] - col[which[1]] if len(which) == 2 else col[which[0]]
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    verdicts = []
    for recipe in RECIPES:
        c1, c2, s1, s2, st = (run_name(a, recipe, k) for a, k in (("canon", 1), ("canon", 2), ("scrambled", 1), ("scrambled", 2), ("stories", 1)))
        if c1 not in runs:
            continue
        g = chap(S["w1_nt"])
        b1 = get("base", None, "w1_nt")
        cell = lambda x, tag, groups=g: fmt(clustered(x, groups, seed(recipe, tag))) if x is not None else "not scored"
        md += [f"## Recipe: {recipe}", "", "### W1: carried into Scripture not yet read", "",
               "The state after Malachi on 300 New Testament verses that share no 8-word run with the Old Testament, each alone, last token left out; nats per verse (95% interval, chapters resampled). "
               "Full strength is the claim about the model as trained; half and a quarter are dose checks.", "",
               "| Strength | canon run 1 minus base | canon run 2 minus base | scrambled run 1 minus base | scrambled run 2 minus base | stories minus base | canon minus scrambled, run 1 | run 2 |", "|---|---|---|---|---|---|---|---|"]
        for scale in ("1", "0.5", "0.25"):
            key = f"ot|{scale}"
            x = {n: get(n, key, "w1_nt") for n in (c1, c2, s1, s2, st)}
            md.append(f"| {scale} | " + " | ".join(cell(minus(x[n], b1), f"w1{n}{scale}") for n in (c1, c2, s1, s2, st)) + f" | {cell(minus(x[c1], x[s1]), f'w1cs1{scale}')} | {cell(minus(x[c2], x[s2]), f'w1cs2{scale}')} |")
            if all(x[n] is not None for n in (c1, c2)):
                t1, t2 = (clustered(x[n] - b1, g, seed(recipe, f"w1{n}{scale}")) for n in (c1, c2))
                ctx = [get(n, key, "w1_ctx") for n in (c1, c2)]
                agree = all(c is not None and np.sign((c - get("base", None, "w1_ctx")).mean()) == np.sign(t[0]) for c, t in zip(ctx, (t1, t2)))
                if sign(t1) == sign(t2) == "above zero" and agree:
                    v = "carried (above zero in both canon runs, and in context too)"
                    if all(x[n] is not None for n in (s1, s2)):
                        o = [sign(clustered(x[a] - x[b], g, seed(recipe, f"w1cs{i}{scale}"))) for i, (a, b) in enumerate(((c1, s1), (c2, s2)), 1)]
                        v += "; owed to reading in order" if o == ["above zero"] * 2 else "; canon BELOW scrambled in both runs" if o == ["below zero"] * 2 else "; not shown to be owed to reading in order"
                elif sign(t1) == sign(t2) == "below zero":
                    v = "below zero in both canon runs: the unread verses are less likely than under base"
                else:
                    v = "not shown" + ("" if agree else " (alone and in context disagree in sign)")
                verdicts.append(f"- {recipe}, W1 at strength {scale}" + (" (the model as trained)" if scale == "1" else " (dose check)") + f": {v}.")
        best = [(float((get(c1, f"ot|{s_}", "w1_nt") - b1).mean()), float(s_)) for s_ in ("1", "0.5", "0.25") if get(c1, f"ot|{s_}", "w1_nt") is not None]
        if best:
            md += ["", f"The strength W3 would sample at (canon run 1 minus base highest; the larger on a tie): {max(best)[1]:g}."]
        bc = get("base", None, "w1_ctx")
        md += ["", "The same verses after the five verses before them (the rule asks that this agree in sign):", "", "| Strength | canon run 1 minus base | canon run 2 | scrambled run 1 | scrambled run 2 | stories |", "|---|---|---|---|---|---|"]
        for scale in ("1", "0.5", "0.25"):
            md.append(f"| {scale} | " + " | ".join(cell(minus(get(n, f"ot|{scale}", "w1_ctx"), bc), f"w1c{n}{scale}") for n in (c1, c2, s1, s2, st)) + " |")
        part = lambda v: "Gospels" if CODES.index(v.split(".")[0]) <= CODES.index("Joh") else "Acts" if v.startswith("Act.") else "Revelation" if v.startswith("Rev.") else "Letters"
        parts_ = np.array([part(v) for v in S["w1_nt"]])
        linked = np.array(S["w1_linked"])
        garr = np.array(g)
        md += ["", "Shown: canon run 1 minus base at the state after Malachi, in full, by part of the New Testament and by whether the verse has a link of 10 or more votes into the Old; "
               "the verses that do quote the Old Testament; and the last token, which the reading leaves out.", "", "| | verses | canon run 1 minus base | scrambled run 1 minus base |", "|---|---:|---|---|"]
        xc, xs = get(c1, "ot|1", "w1_nt"), get(s1, "ot|1", "w1_nt")
        for label, m in [(p, parts_ == p) for p in ("Gospels", "Acts", "Letters", "Revelation")] + [("linked into the Old Testament", linked), ("not linked", ~linked)]:
            md.append(f"| {label} | {int(m.sum())} | " + " | ".join((fmt(clustered((x - b1)[m], garr[m], seed(recipe, label, i))) if x is not None else "not scored") for i, x in enumerate((xc, xs))) + " |")
        bq, gq = get("base", None, "w1_quoting"), chap(S["w1_quoting"])
        md.append(f"| verses that quote the Old Testament | {len(S['w1_quoting'])} | " + " | ".join(cell(minus(get(n, "ot|1", "w1_quoting"), bq), f"q{n}", gq) for n in (c1, s1)) + " |")
        bl = get("base", None, "w1_nt", "last")
        md.append(f"| the last token alone | {len(S['w1_nt'])} | " + " | ".join(cell(minus(get(n, "ot|1", "w1_nt", "last"), bl), f"l{n}") for n in (c1, s1)) + " |")
        md += ["", "The states after Deuteronomy and after John on the same verses, minus base (shown; by John the canon arm has learned the Gospels, the scrambled arm as many New Testament verses at random):", "",
               "| State and strength | canon run 1 | canon run 2 | scrambled run 1 | stories |", "|---|---|---|---|---|"]
        for stt in ("law", "gospels"):
            for scale in ("1", "0.5"):
                md.append(f"| {stt}, {scale} | " + " | ".join(cell(minus(get(n, f"{stt}|{scale}", "w1_nt"), b1), f"{stt}{n}{scale}") for n in (c1, c2, s1, st)) + " |")
        # W2
        members = {s: [(i["a"], i["control"], i["b"]) for i in S[s]] for s in ("w2", "w2_quotations")}
        members["prose_pairs"] = [(f"own{i}", f"other{S['prose_other'][i]}", f"second{i}") for i in range(len(S["prose"]))]
        sh = lambda d, s: fmt(shared(d, members[s][:len(d)])) if d is not None else "not scored"
        md += ["", "### W2: links never learned side by side", "",
               "log p(b | a) - log p(b | control), nats per verse of b (last token left out), final adapters (95% interval, pairs sharing a verse allowed to covary). "
               "The story pairs are the same contrast on text that is not Scripture: a large value there is general use of what stands before, not the Bible's links.", "",
               "| | cross-references between books | quotations between the Testaments (shown) | story pairs (shown) |", "|---|---|---|---|"]
        cols = ("w2", "w2_quotations", "prose_pairs")
        md.append("| base (its own value) | " + " | ".join(sh(gain("base", None, s), s) for s in cols) + " |")
        for scale in ("1", "0.5"):
            key = f"end|{scale}"
            tagc = "" if scale == "1" else " (shown)"
            for x, y, label in ((c1, s1, "canon minus scrambled, run 1"), (c2, s2, "canon minus scrambled, run 2"), (c1, "base", "canon run 1 minus base"), (c2, "base", "canon run 2 minus base"),
                                (c1, st, "canon run 1 minus stories"), (c2, st, "canon run 2 minus stories"), (s1, "base", "scrambled run 1 minus base"), (s2, "base", "scrambled run 2 minus base"), (st, "base", "stories minus base")):
                md.append(f"| {label}, strength {scale}{tagc} | " + " | ".join(sh(minus(gain(x, key, s), gain(y, None if y == "base" else key, s)), s) for s in cols) + " |")
        d = [minus(gain(a, "end|1", "w2"), gain(b, "end|1", "w2")) for a, b in ((c1, s1), (c2, s2))]
        if all(x is not None for x in d):
            o = [sign(shared(x, members["w2"])) for x in d]
            verdicts.append(f"- {recipe}, W2, canon against scrambled: " + ("above zero in both runs: reading in order kept, or built, an expectation of the related verse that reading in broken order lost" if o == ["above zero"] * 2
                            else "below zero in both runs: the scrambled arm expects the related verse more" if o == ["below zero"] * 2 else "not shown") + ".")
        m = [[minus(gain(c, "end|1", "w2"), gain(o_, None if o_ == "base" else "end|1", "w2")) for o_ in ("base", st)] for c in (c1, c2)]
        if all(x is not None for row in m for x in row):
            o = [sign(shared(x, members["w2"])) for row in m for x in row]
            verdicts.append(f"- {recipe}, W2, the Bible's links mirrored (canon above base and above stories in both runs): " + ("yes" if o == ["above zero"] * 4 else "no: " + ", ".join(
                f"canon run {i + 1} against {w} {o[2 * i + k]}" for i in range(2) for k, w in enumerate(("base", "stories")))) + ".")
        ba = gain("base", None, "w2", ("alone",))
        md += ["", "Shown: b scored alone (how well each arm holds the verse itself), minus base; and canon minus scrambled (run 1, in full) by b's Testament and by the fifth of the canon in which b stands.", "",
               "| | pairs | value |", "|---|---:|---|"]
        for n, label in ((c1, "b alone, canon run 1 minus base"), (s1, "b alone, scrambled run 1 minus base"), (st, "b alone, stories minus base")):
            md.append(f"| {label} | {len(S['w2'])} | {sh(minus(gain(n, 'end|1', 'w2', ('alone',)), ba), 'w2')} |")
        if d[0] is not None:
            nt_b = np.array([CODES.index(i["b"].split(".")[0]) >= 39 for i in S["w2"]])
            fifth = np.array([min(4, index[i["b"]] * 5 // len(ids)) for i in S["w2"]])
            for label, msk in [("b in the Old Testament", ~nt_b), ("b in the New Testament", nt_b)] + [(f"b in fifth {k + 1} of the canon", fifth == k) for k in range(5)]:
                if msk.sum() > 5:
                    md.append(f"| canon minus scrambled, {label} | {int(msk.sum())} | {fmt(shared(d[0][msk], [m_ for m_, k in zip(members['w2'], msk) if k]))} |")
        # the letter
        tenth = np.array([min(9, index[v] * 10 // len(ids)) for v in S["letter"]])
        okb = np.array(base["letter"]["ok"])
        blt = get("base", None, "letter")
        md += ["", "### Shown: the letter, by tenth of the canon", "",
               "Each verse's last two thirds given its first third: nats per verse minus base's (last token left out), and the share of verses whose every token but the last the model would have picked (base's own in the first row). "
               "By the state after Malachi the canon and scrambled arms have learned tenths 1 to 7 and part of 8.", "",
               "| State | " + " | ".join(f"tenth {i + 1}" for i in range(10)) + " |", "|---|" + "---|" * 10]
        md.append("| base | " + " | ".join(f"{blt[tenth == i].mean():.1f} nats, {okb[tenth == i].mean():.0%}" for i in range(10)) + " |")
        for n, label in ((c1, "canon run 1"), (s1, "scrambled run 1"), (st, "stories")):
            for key in ("ot|1", "end|1", "end|0.5"):
                x = get(n, key, "letter")
                if x is not None:
                    ok = np.array(runs[n]["scores"][key]["letter"]["ok"])
                    md.append(f"| {label}, {key.replace('|', ' at ')} | " + " | ".join(f"{(x - blt)[tenth == i].mean():+.1f}, {ok[tenth == i].mean():.0%}" for i in range(10)) + " |")
        md += ["", "### Shown: other translations, the original languages and ordinary prose", "",
               "Final adapters minus base, nats per text (95% interval; verses resampled by chapter, prose by text). The BSB column is the wording that was learned.", "",
               "| Adapter and strength | BSB | ESV | NKJV | KJV | Hebrew or Greek | prose |", "|---|---|---|---|---|---|---|"]
        go, gorig, gp = chap(S["other"]), chap(runs["base"]["original_ids"]), list(range(len(S["prose"])))
        for n, label in ((c1, "canon run 1"), (c2, "canon run 2"), (s1, "scrambled run 1"), (st, "stories")):
            for scale in ("1", "0.5", "0.25"):
                key = f"end|{scale}"
                if get(n, key, "prose") is None:
                    continue
                cells = [cell(minus(get(n, key, f"other_{tr}"), get("base", None, f"other_{tr}")), f"o{n}{tr}{scale}", go) for tr in ("BSB", "ESV", "NKJV", "KJV")]
                cells.append(cell(minus(get(n, key, "original"), get("base", None, "original")), f"or{n}{scale}", gorig))
                cells.append(cell(minus(get(n, key, "prose"), get("base", None, "prose")), f"p{n}{scale}", gp))
                md.append(f"| {label}, {scale} | " + " | ".join(cells) + " |")
        md.append("")
    # each row's loss before it was learned, against base's on the same row
    base_rows = OUT / "base_rows.json"
    if base_rows.exists():
        br = json.loads(base_rows.read_text(encoding="utf-8"))
        md += ["## Shown: each row's loss before it is learned, against base's loss on the same row", "",
               "Nats per token that base needs minus nats per token the reading model needs, by stretch of the pass (positive: what has been learned so far helps with the next row). "
               "For the canon arm the stretches are Genesis to Deuteronomy, Joshua to Malachi, the Gospels, Acts to Revelation; for the scrambled arm, as many verses of that Testament at random. "
               "About one verse in eight repeats a run of 8 words learned earlier in the pass, so part of the gain is recall of text already learned. "
               "`first row` is the gap between the run's and base's loss on row 1, which nothing has been learned before: it should be near zero.", "",
               "| Run | to the first mark | to the second | to the third | to the end | whole pass | nats per token: base, run | first row |", "|---|---|---|---|---|---|---|---|"]
        for recipe in RECIPES:
            for arm, seed_ in (("canon", 1), ("canon", 2), ("scrambled", 1), ("scrambled", 2), ("stories", 1)):
                t = OUT / run_name(arm, recipe, seed_) / "train.json"
                rn = rows_name(arm, seed_)
                if not t.exists() or rn not in br:
                    continue
                tj = json.loads(t.read_text(encoding="utf-8"))
                if tj.get("rows_sha256") != br[rn]["sha256"]:
                    md.append(f"| {t.parent.name} | left out: its rows are not the rows base was scored on | | | | | | |")
                    continue
                pr = tj["per_row"]
                n = len(pr)
                lo, tk = np.array([x[0] for x in pr]), np.array([x[1] for x in pr])
                bl_, btk = np.array([x[0] for x in br[rn]["rows"][:n]]), np.array([x[1] for x in br[rn]["rows"][:n]])
                assert (tk == btk).all(), f"{t.parent.name}: token counts differ from base's"
                m = D["marks"][rn]
                cuts = [0, m["law"], m["ot"], m["gospels"], len(br[rn]["rows"])]
                seg = [f"{float(((bl_ - lo) * tk)[a:z].sum() / tk[a:z].sum()):+.3f}" if z <= n else "not reached" for a, z in zip(cuts, cuts[1:])]
                md.append(f"| {t.parent.name}{' (VOID: ' + tj['stop_note'] + ')' if tj['stop_note'] else ''} | " + " | ".join(seg) + f" | {float(((bl_ - lo) * tk).sum() / tk.sum()):+.3f} | {float((bl_ * tk).sum() / tk.sum()):.3f}, {float((lo * tk).sum() / tk.sum()):.3f} | {lo[0] - bl_[0]:+.4f} |")
        md.append("")
    md += ["## The reading", ""] + (verdicts or ["Nothing to read yet."]) + ["", "W3 (replies) is read last and is not in this report."]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-(len(verdicts) + 6):]))
    print("report written:", OUT / "report.md")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--arm", required=True, choices=("base", "canon", "scrambled", "stories"))
    s.add_argument("--recipe", choices=RECIPES, default="all")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--limit", type=int, default=0, help="items a set, for a trial")
    s.add_argument("--run-limit", type=int, default=0, help="score the trial run trained with train --limit N")
    s.set_defaults(fn=score)
    sub.add_parser("report").set_defaults(fn=report)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
