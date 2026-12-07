"""Round 4: the cached keys and values and the attention patterns of the whole-Bible adapters against base's, read as
qkv_study.py read rounds 1 and 2's. Shown, not read: the rule of round 4 (whole_bible.py) is on what the models do.
Forward passes only; nothing is trained.

    python whole_cache.py read --recipe all --state ot    # the five runs' states after Malachi -> runs/whole/cache/all_ot.npz, .json, _offset.json, _agree.json
    python whole_cache.py read --recipe all --state end   # the final adapters
    python whole_cache.py chat --recipe all --state end   # the chat turns, fewer adapters on the card -> all_end_chat.npz, .json, _chat_offset.json
    python whole_cache.py run                             # every reading not yet made, one process each
    python whole_cache.py report                          # -> runs/whole/cache.md (CPU)

The texts are the same for every recipe and state, and come from sets.json as it was fixed before any adapter existed:
  nt          every fourth of W1's 300 New Testament verses, each alone. At the state after Malachi no arm has read them; by the
              end the canon and scrambled arms have learned them, once.
  nt_passage  32 of W1's verses with the five verses before them, as one text; only passages of which no verse shares a run of
              8 words with an Old Testament verse, the test by which W1 called a verse not yet read
  ot          every sixth Old Testament verse of the letter set, each alone: learned by the canon and scrambled arms at both states
  prose       64 openings of stories the stories arm did not read
  chat        the first prompt of each of the 11 categories of the probe suite, as a chat turn, counted after the template's preamble
Every adapter is read at full strength, whatever strength W3 samples at.

What it can and cannot show is what qkv_study.py's report says of the same measures. A cache that differs from base's is no
sign of Scripture: the stories run stands beside every Bible run for that reason. Two runs an arm are a guide, not a test
across trainings, and the cosines are given as they are, with no interval. A seed fixes the LoRA's random start, so runs of two
arms from one seed are set apart and left out of the contrasts, as whole_weights.py leaves them out.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bible import CODES, verses
from measure_base import in_venv, keep_running, ordered
from whole_bible import OUT, RECIPES, card_free, run_name

HERE = Path(__file__).parent
CACHE = OUT / "cache"
SUITE = HERE / "christomorphic_geometry_probe_suite_v1.json"
STATES = {"ot": "adapter_ot", "end": "adapter"}
RUNS = (("canon", 1), ("canon", 2), ("scrambled", 1), ("scrambled", 2), ("stories", 1))
CHAT_RUNS = (("canon", 1), ("canon", 2), ("stories", 1))  # a chat turn is 550 tokens or more: fewer adapters fit beside its attention maps
SHOW = {"canon_1": "canon run 1", "canon_2": "canon run 2", "scrambled_1": "scrambled run 1", "scrambled_2": "scrambled run 2", "stories_1": "stories"}
STATE_NAME = {"ot": "the state after Malachi", "end": "the end of the pass"}


def texts(limit=0):
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    bsb = verses("BSB")
    ids, _ = ordered()
    index = {v: i for i, v in enumerate(ids)}
    book = lambda v: v.split(".")[0]

    def passage(v, n=5):
        i = index[v]
        return "\n".join(bsb[u] for u in ids[max(0, i - n):i + 1] if book(u) == book(v))
    def grams(v):  # as whole_bible.data: runs of 8 words
        w = re.findall(r"[a-z']+", bsb[v].lower())
        return {tuple(w[i:i + 8]) for i in range(len(w) - 7)}
    ot_runs = set().union(*(grams(v) for v in ids if CODES.index(book(v)) < 39))
    w1 = S["w1_nt"]
    unread = [v for v in dict.fromkeys(w1[2::9] + w1)  # every ninth first, then the others in order
              if not any(grams(u) & ot_runs for u in ids[max(0, index[v] - 5):index[v] + 1] if book(u) == book(v))]
    ot = [v for v in S["letter"] if CODES.index(book(v)) < 39]
    suite = json.load(open(SUITE, encoding="utf-8"))
    T = {"nt": [bsb[v] for v in w1[::4]], "nt_passage": [passage(v) for v in unread[:32]], "ot": [bsb[v] for v in ot[::6]],
         "prose": S["prose"][:64], "chat": [c["prompts"][0]["prompt"] for c in suite["categories"]]}
    return {k: (v[:limit] if limit else v) for k, v in T.items()}


def read(args):
    import qkv_study as Q
    chat = args.cmd == "chat"
    paths = {}
    for arm, seed in (CHAT_RUNS if chat else RUNS):
        d = OUT / run_name(arm, args.recipe, seed)
        t = d / "train.json"
        if t.exists() and not json.loads(t.read_text(encoding="utf-8"))["stop_note"]:  # a void run is not read
            assert (d / STATES[args.state] / "adapter_config.json").exists(), d / STATES[args.state]
            paths[f"{arm}_{seed}"] = d / STATES[args.state]
    if not paths:
        raise SystemExit(f"recipe {args.recipe} has no run to read")
    CACHE.mkdir(parents=True, exist_ok=True)
    T = {k: v for k, v in texts(args.limit).items() if (k == "chat") == chat}
    stem = f"{args.recipe}_{args.state}" + ("_chat" if chat else "")
    L = Q.Lens(list(paths), eager=True, paths=paths)
    ns = lambda **k: SimpleNamespace(lens=L, limit=0, part_arms=[], parts=[], max_tokens=256, budget=384, **k)
    Q.cache(ns(texts=T, out_path=CACHE / stem))
    Q.offset(ns(texts={k: v for k, v in T.items() if k != "nt_passage"}, out_path=CACHE / f"{stem}_offset.json"))
    if not chat:
        Q.agree(ns(texts=T, out_path=CACHE / f"{stem}_agree.json"))


def run(args):
    """Every reading not yet made, one process each. A file runs/whole/STOP ends it between steps."""
    from train_relations import step
    CACHE.mkdir(parents=True, exist_ok=True)
    log = CACHE / "cache.log"
    lacking = []
    for recipe in RECIPES:
        if not any((OUT / run_name(arm, recipe, seed) / "train.json").exists() for arm, seed in RUNS):
            continue
        for state in STATES:
            for cmd, last in (("read", f"{recipe}_{state}_agree.json"), ("chat", f"{recipe}_{state}_chat_offset.json")):
                if (CACHE / last).exists():
                    continue
                if (OUT / "STOP").exists() or not card_free(log):
                    raise SystemExit("stopped: a STOP file, or the card is held by another job")
                code = step([sys.executable, "-B", "whole_cache.py", cmd, "--recipe", recipe, "--state", state] + (["--limit", str(args.limit)] if args.limit else []), log, 20)
                print(cmd, recipe, state, "exit", code, flush=True)
                if not (CACHE / last).exists():
                    lacking.append(last)
    if lacking:
        raise SystemExit("not written: " + ", ".join(lacking))


def stats(Z, s, c, rows):
    """As qkv_study.report: relative difference in norm, mean over the blocks; divergence of attention; the local share."""
    g = lambda f: Z[f"{s}|{c}|full|{f}"][rows]
    jn = Z[f"{s}|jn"][rows].sum()
    rel = lambda num, den: float(np.nanmean(np.sqrt(g(num).sum(0) / g(den).sum(0))))
    loc = lambda q: float(g(f"{q}_loc")[:, 1:].sum() / (g(f"{q}_loc") + g(f"{q}_up") + 2 * g(f"{q}_x"))[:, 1:].sum())
    return {"key": rel("k_num", "k_den"), "key_c": rel("k_num_c", "k_den_c"), "value": rel("v_num", "v_den"), "js": float(g("js").sum(0).mean() / jn),
            "js_rest": float(g("js_rest").sum(0).mean() / jn), "k_loc": loc("k"), "v_loc": loc("v")}


def report(args):
    np.seterr(invalid="ignore", divide="ignore")
    seed = lambda *k: np.random.default_rng([20261206] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])
    pct = lambda t: f"{t[0]:.1%} ({t[1]:.1%} to {t[2]:.1%})"
    md = ["# Round 4: the whole-Bible adapters' cached keys, values and attention against base's", "",
          "Generated by `whole_cache.py report`. Shown, not read: the rule of round 4 is on what the models do. Nothing was trained.", "",
          "For the same text, base and a trained model each write a key and a value for every token in every block; this compares them. "
          "`keys`, `values`: the relative difference in norm, start token left out, mean over the blocks (95% interval, texts resampled with the adapters held fixed). "
          "`keys, shift removed`: with the shift common to a text's keys taken out, which cannot move attention among the tokens after the start token "
          "(the base keys' own common part leaves the denominator too, which is why it is the larger figure). "
          "`attention`: the Jensen-Shannon divergence between the two models' patterns (0 the same, 0.69 no overlap), over all tokens and among the tokens after the start token. "
          "`local`: the share of the squared change made by a block's own K or V matrix acting on the stream it receives (blocks after the first); "
          "the rest is the stream having changed in the blocks beneath, which in the qkv recipe can only be what Q, K and V did there. "
          "Every adapter is read at full strength, whatever strength the replies of W3 are sampled at.", "",
          "A cache that differs from base's is no sign of Scripture by itself: the stories run stands beside every Bible run. "
          "Rounds 1 and 2's adapters, read the same way on single unread verses, differed from base by 26.7 to 33.4% in the keys and 47.6 to 62.5% in the values, "
          "and their stories adapters by as much or more (`runs/qkv/report.md`).", "",
          "Which arm has learned which text: at the state after Malachi the canon and scrambled arms have learned the whole Old Testament and none of the New, "
          "so `nt` and `nt_passage` are Scripture they have not read; by the end they have learned every verse once. The stories arm never reads Scripture. "
          "No arm read the `prose` openings. The chat turns' counted tokens stand at positions 525 and beyond, which the other texts never reach.", ""]
    QS = (("k", "keys, shift removed"), ("v", "values"), ("ar", "attention among the rest"))
    for recipe in RECIPES:
        for state in STATES:
            stem = f"{recipe}_{state}"
            if not (CACHE / f"{stem}.json").exists() and not (CACHE / f"{stem}_chat.json").exists():
                continue
            md += [f"## Recipe {recipe}, {STATE_NAME[state]}", ""]
            for part, runs in ((stem, RUNS), (stem + "_chat", CHAT_RUNS)):
                if not (CACHE / f"{part}.json").exists():
                    md += [f"Not read: `{part}`.", ""]
                    continue
                Z = dict(np.load(CACHE / f"{part}.npz"))
                j = json.loads((CACHE / f"{part}.json").read_text(encoding="utf-8"))
                absent = [SHOW[f"{a}_{k}"] for a, k in runs if f"{a}_{k}" not in j["arms"]]
                if absent:
                    md += [f"Not among the runs read in `{part}` (void, or not trained): " + ", ".join(absent) + ".", ""]
                if part.endswith("_chat"):
                    md += ["The chat turns are read with the two canon runs and the stories run only: a turn's attention maps leave no room on the card for five adapters.", ""]
                if j["did_not_fit"]:
                    md += ["Did not fit the card and was left out: " + ", ".join(j["did_not_fit"]) + ".", ""]
                for s, m in j["sets"].items():
                    n = len(Z[f"{s}|jn"])
                    md += [f"**{s}** ({m['texts']} texts, {m['tokens_counted']} tokens counted" + (f", from token {m['counted_from_token']} on" if m["counted_from_token"] > 1 else "") + ")", "",
                           "| Run | keys | keys, shift removed | values | attention | among the rest | local: keys, values |", "|---|---|---|---|---|---|---|"]
                    for a in j["arms"]:
                        st = stats(Z, s, a, np.arange(n))

                        def ci(key):
                            rng = seed(part, s, a, key)
                            d = [stats(Z, s, a, rng.integers(0, n, n))[key] for _ in range(300)]
                            return st[key], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
                        md.append(f"| {SHOW[a]} | {pct(ci('key'))} | {pct(ci('key_c'))} | {pct(ci('value'))} | {st['js']:.4f} | {st['js_rest']:.4f} | {st['k_loc']:.0%}, {st['v_loc']:.0%} |")
                    md.append("")
            f = CACHE / f"{stem}_agree.json"
            if f.exists():
                A = json.loads(f.read_text(encoding="utf-8"))
                arms = A["arms"]
                md += ["Do two trainings change the cache of the same text in the same way? The cosine between the changes two runs make (trained minus base): 1 the same change, 0 unrelated; "
                       "pooled over tokens, heads and blocks. The two canon runs read the same rows in the same order from different random starts; each scrambled run has its own shuffle. "
                       "Pairs from one start are in brackets and are not used in the contrasts. `text`: canon run 2 with canon run 1, minus with the stories run. "
                       "`text alone`: canon run 2 with scrambled run 1, minus with the stories run. `same order`: the two canon runs, minus a canon run with a scrambled run of the other start; "
                       "round 4 has no two runs of one shuffled order, so this cannot tell the canon's order from any other fixed order. "
                       "`two shuffles`: the two scrambled runs, minus the same. With two runs an arm these are a guide, not a test.", ""]
                for s, D in A["sets"].items():
                    P = D["pairs"]
                    get = lambda x, y, q: np.array(P[f"{x}|{y}"][q] if f"{x}|{y}" in P else P[f"{y}|{x}"][q]).sum()
                    have = lambda *xs: all(x in arms for x in xs)

                    def cos(x, y, q):
                        return float(get(x, y, q) / np.sqrt(get(x, x, q) * get(y, y, q))) if have(x, y) else None
                    f3 = lambda v: "not read" if v is None else f"{v:.3f}"
                    two = lambda a, b: f"{f3(a)}, {f3(b)}"

                    def diff(a, b):
                        return "not read" if a is None or b is None else f"{a - b:+.3f}"
                    C1, C2, S1, S2, T1 = "canon_1", "canon_2", "scrambled_1", "scrambled_2", "stories_1"
                    md += [f"**{s}** ({len(D['jn'])} texts)", "", "| | " + " | ".join(name for _, name in QS) + " |", "|---|" + "---|" * len(QS)]
                    rows = [("the two canon runs", lambda q: f3(cos(C1, C2, q))), ("the two scrambled runs", lambda q: f3(cos(S1, S2, q))),
                            ("a canon run and a scrambled run, different starts", lambda q: two(cos(C1, S2, q), cos(S1, C2, q))),
                            ("(a canon run and a scrambled run, one start)", lambda q: two(cos(C1, S1, q), cos(C2, S2, q))),
                            ("canon run 2, scrambled run 2 with the stories run, different starts", lambda q: two(cos(C2, T1, q), cos(S2, T1, q))),
                            ("(canon run 1, scrambled run 1 with the stories run, one start)", lambda q: two(cos(C1, T1, q), cos(S1, T1, q))),
                            ("text", lambda q: diff(cos(C2, C1, q), cos(C2, T1, q))), ("text alone", lambda q: diff(cos(C2, S1, q), cos(C2, T1, q)))]

                    def cross(q):
                        a, b = cos(C1, S2, q), cos(S1, C2, q)
                        return None if a is None or b is None else 0.5 * (a + b)
                    rows += [("same order", lambda q: diff(cos(C1, C2, q), cross(q))), ("two shuffles", lambda q: diff(cos(S1, S2, q), cross(q)))]
                    for label, fn in rows:
                        md.append(f"| {label} | " + " | ".join(fn(q) for q, _ in QS) + " |")
                    md.append("")
            offs = [(p, json.loads((CACHE / p).read_text(encoding="utf-8"))) for p in (f"{stem}_offset.json", f"{stem}_chat_offset.json") if (CACHE / p).exists()]
            if offs:
                md += ["How much of the change in the cached values is one fixed shift, whatever the text: the share of the whole change that a single mean vector holds, mean over the blocks.", ""]
                sets_ = [(s, j) for _, j in offs for s in j["share"]]
                arms = offs[0][1]["arms"]
                md += ["| Run | " + " | ".join(s for s, _ in sets_) + " |", "|---|" + "---|" * len(sets_)]
                for a in arms:
                    md.append(f"| {SHOW[a]} | " + " | ".join((f"{np.mean(j['share'][s][a]):.0%}" if a in j["share"][s] else "left out" if s == "chat" else "not read") for s, j in sets_) + " |")
                md.append("")
    (OUT / "cache.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("report written:", OUT / "cache.md", len(md), "lines")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("read", "chat"):
        r = sub.add_parser(name)
        r.add_argument("--recipe", required=True, choices=RECIPES)
        r.add_argument("--state", required=True, choices=STATES)
        r.add_argument("--limit", type=int, default=0, help="texts a set, for a trial")
        r.set_defaults(fn=read)
    q = sub.add_parser("run")
    q.add_argument("--limit", type=int, default=0)
    q.set_defaults(fn=run)
    sub.add_parser("report").set_defaults(fn=report)
    args = p.parse_args()
    if args.cmd != "report":
        keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
