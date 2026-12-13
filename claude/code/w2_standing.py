"""Does W2 (round 4) / R3 (round 5) go with a's standing? A check of 13 December 2026, numpy and json only, no model.

    python w2_standing.py   (from the project folder, with this file beside measure_base.py)
    -> runs/w2_standing/standing.json and standing_tables.md

Paths in this public copy: the project's own copy stood in a folder of checks three levels below the project folder (ROOT = HERE.parents[2]). Here the file sits in the project folder itself, so ROOT = HERE, and the output files go to runs/w2_standing/. The header of the tables file it writes names the script as `standing.py`, its name in the project's own folder of checks. Besides the rounds' saved files it reads the OpenBible cross-reference file, through measure_base.py. Nothing it computes differs.

Standing of a verse = the number of distinct verses it is joined to by OpenBible cross-references of 10 or more votes
(measure_base.openbible, as the sets were built). The margin of a triple = body(b after a) - body(b after control), body = the
verse's summed log p without its last token (whole_probe.report's get()). A = body(b after a) - body(b alone);
C = body(b after control) - body(b alone).

Intervals: 95%, 2000 draws resampling whole chapters of b (the triples whose b stands in one chapter move together); the same
draws for every arm, so differences between arms are paired. The published intervals used pairs_probe.shared (pairs sharing any
verse covary); that is recomputed beside the overall means to check the reproduction.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE  # the public copy sits in the project folder, beside measure_base.py (the project's copy was three folders below it, ROOT = HERE.parents[2])
OUT = ROOT / "runs" / "w2_standing"
sys.path.insert(0, str(ROOT))
from measure_base import XREF, expand, openbible, ordered  # no torch at import (torch is imported inside load_model only)

DRAWS = 2000
R4 = ROOT / "runs" / "whole"
R5 = ROOT / "runs" / "order"


def shared(x, members):
    """pairs_probe.shared, copied: mean and 95% interval with items sharing any verse allowed to covary."""
    x = np.asarray(x, dtype=float)
    vs = sorted({v for m in members for v in m})
    col = {v: i for i, v in enumerate(vs)}
    M = np.zeros((len(x), len(vs)))
    for i, m in enumerate(members):
        M[i, [col[v] for v in set(m)]] = 1
    S = (M @ M.T) > 0
    e = x - x.mean()
    sd = float(np.sqrt(max(e @ S @ e, 0.0))) / len(x)
    return float(x.mean()), float(x.mean() - 1.96 * sd), float(x.mean() + 1.96 * sd)


def body(path, key, s):
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    sc = j["scores"][key][s]
    return np.array(sc["nats"]) - np.array(sc["last"]), j["sets_sha256"]


def main():
    S4 = json.loads((R4 / "sets.json").read_text(encoding="utf-8"))
    S5 = json.loads((R5 / "sets.json").read_text(encoding="utf-8"))
    assert S4["w2"] == S5["w2"] and S4["w2_quotations"] == S5["w2_quotations"]
    D5 = json.loads((R5 / "data.json").read_text(encoding="utf-8"))
    apart = np.array(D5["w2_apart"])
    ids, texts = ordered()
    index = {v: i for i, v in enumerate(ids)}
    wc = {v: len(t.split()) for v, t in zip(ids, texts)}
    links, _ = openbible(index)
    partners = defaultdict(set)
    for x, y in links:
        partners[x].add(y)
        partners[y].add(x)
    deg = lambda v: len(partners[v])
    votes = {}  # the most votes any single OpenBible line gives a pair
    for line in open(XREF, encoding="utf-8").read().splitlines()[1:]:
        a, b, n = line.split("\t")[:3]
        for x in expand(a):
            for y in expand(b):
                k = frozenset((x, y))
                votes[k] = max(votes.get(k, 0), int(n))
    # base's loss on every verse in the canon's rows (in context, as training reads it): runs/order/base_verses.json
    BV = json.loads((R5 / "base_verses.json").read_text(encoding="utf-8"))["canon"]["verses"]
    canon_rows = [json.loads(l)["verses"] for l in open(R4 / "canon.jsonl", encoding="utf-8")]
    order = [v for r in canon_rows for v in r]
    assert len(order) == len(BV) == len(ids)
    ctx_loss = {v: (x[0], x[1]) for v, x in zip(order, BV)}  # nats, tokens (line break included)

    # base alone on a or control, where another set happens to score the verse alone
    alone_sets = {"other_BSB": S4["other"], "w1_nt": S4["w1_nt"], "w1_quoting": S4["w1_quoting"]}
    bj = json.loads((R4 / "probe" / "base.json").read_text(encoding="utf-8"))["scores"]["base|1"]
    alone = {}
    for s, vs in alone_sets.items():
        nats = np.array(bj[s]["nats"])
        last = np.array(bj[s]["last"])
        toks = np.array(bj[s]["tokens"])
        for v, n_, l_, t_ in zip(vs, nats, last, toks):
            alone[v] = (float(n_ - l_), int(t_))

    out = {"note": __doc__.strip().splitlines()[0]}
    md = ["# W2 / R3 and the standing of a (check of 13 December 2026)", "", "Generated by `standing.py` from the saved scores; no model was run.", ""]

    def describe(name, items):
        a = np.array([deg(i["a"]) for i in items]); c = np.array([deg(i["control"]) for i in items]); b = np.array([deg(i["b"]) for i in items])
        lv = np.array([votes.get(frozenset((i["a"], i["b"])), 0) for i in items])
        la = np.array([ctx_loss[i["a"]][0] / ctx_loss[i["a"]][1] for i in items]); lc = np.array([ctx_loss[i["control"]][0] / ctx_loss[i["control"]][1] for i in items])
        ta = np.array([ctx_loss[i["a"]][1] for i in items]); tc = np.array([ctx_loss[i["control"]][1] for i in items])
        wa = np.array([wc[i["a"]] for i in items]); wcn = np.array([wc[i["control"]] for i in items]); wb = np.array([wc[i["b"]] for i in items])
        both = [(alone[i["a"]], alone[i["control"]]) for i in items if i["a"] in alone and i["control"] in alone]
        oa = [alone[i["a"]] for i in items if i["a"] in alone]; oc = [alone[i["control"]] for i in items if i["control"] in alone]
        d = {"triples": len(items),
             "xrefs_a": {"median": float(np.median(a)), "mean": float(a.mean()), "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75))},
             "xrefs_control": {"median": float(np.median(c)), "mean": float(c.mean()), "q25": float(np.percentile(c, 25)), "q75": float(np.percentile(c, 75)), "zero": int((c == 0).sum())},
             "xrefs_b": {"median": float(np.median(b)), "mean": float(b.mean())},
             "a_more_than_control": float((a > c).mean()), "a_equal": float((a == c).mean()), "a_fewer": float((a < c).mean()),
             "a_no_more_than_control_n": int((a <= c).sum()),
             "link_votes_a_b": {"median": float(np.median(lv)), "mean": float(lv.mean())},
             "spearman_deg_a_link_votes": float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(lv)))[0, 1]),
             "base_in_context_nats_per_token": {"a_mean": float(la.mean()), "control_mean": float(lc.mean()), "a_lower_share": float((la < lc).mean()),
                                                "a_median": float(np.median(la)), "control_median": float(np.median(lc))},
             "tokens_in_canon_rows": {"a_mean": float(ta.mean()), "control_mean": float(tc.mean())},
             "words": {"a_mean": float(wa.mean()), "control_mean": float(wcn.mean()), "b_mean": float(wb.mean())},
             "base_alone_saved": {"a_scored_alone_somewhere": len(oa), "control_scored_alone_somewhere": len(oc), "both": len(both)}}
        if oa:
            d["base_alone_saved"]["a_nats_per_token_mean"] = float(np.mean([x / t for x, t in oa]))
        if oc:
            d["base_alone_saved"]["control_nats_per_token_mean"] = float(np.mean([x / t for x, t in oc]))
        return d, a, c, la, lc, lv

    sets = {}
    for s in ("w2", "w2_quotations"):
        d, a, c, la, lc, lv = describe(s, S4[s])
        out[f"imbalance_{s}"] = d
        sets[s] = dict(a=a, c=c, la=la, lc=lc, lv=lv, chap=np.array([".".join(i["b"].split(".")[:2]) for i in S4[s]]),
                       members=[(i["a"], i["control"], i["b"]) for i in S4[s]])
        # the same restricted to the 599 apart pairs (round 5)
    d599, *_ = describe("w2 apart", [i for i, k in zip(S4["w2"], apart) if k])
    out["imbalance_w2_599"] = d599

    # scores
    def load(folder, name, s, key="end|1"):
        x, sha = body(folder / f"{name}.json", "base|1" if name == "base" else key, s)
        n = len(x) // 3
        return {"m": x[:n] - x[n:2 * n], "A": x[:n] - x[2 * n:], "C": x[n:2 * n] - x[2 * n:], "alone": x[2 * n:], "rawA": x[:n], "rawC": x[n:2 * n]}
    P4, P5 = R4 / "probe", R5 / "probe"
    r4 = ["base"] + [f"ministral3_8b_{a}_{r}{s}" for a in ("canon", "scrambled") for r in ("all", "qkv") for s in ("", "_s2")] + [f"ministral3_8b_stories_{r}" for r in ("all", "qkv")]
    r5 = [f"ministral3_8b_{a}_{r}{s}" for a in ("chrono", "blocks") for r in ("all", "qkv") for s in ("", "_s2")]
    again = [f"ministral3_8b_canon_{r}{s}" for r in ("all", "qkv") for s in ("", "_s2")]
    short = lambda n: n.replace("ministral3_8b_", "")

    for s in ("w2", "w2_quotations"):
        G = sets[s]
        SC = {short(n): load(P4, n, s) for n in r4}
        SC.update({short(n): load(P5, n, s) for n in r5})
        SC.update({"again:" + short(n): load(P5, n, s) for n in again})
        mask_all = np.ones(len(G["a"]), bool)
        for subset_name, mask in ((("600", mask_all), ("599", apart)) if s == "w2" else (("189", mask_all),)):
            a, c = G["a"][mask], G["c"][mask]
            gap = a - c
            lg = np.log1p(a) - np.log1p(c)
            dl = (G["lc"] - G["la"])[mask]  # base's per-token loss: control minus a; above zero, base predicts a better (in context)
            lvl = np.log1p(G["lv"][mask])
            chap = G["chap"][mask]
            members = [m for m, k in zip(G["members"], mask) if k]
            # thirds of the gap in counts, by rank (ties split by a stable order)
            rk = np.argsort(np.argsort(gap, kind="stable"), kind="stable")
            third = rk * 3 // len(gap)
            le = a <= c
            uniq = sorted(set(chap.tolist()))
            memb = [np.flatnonzero(chap == g) for g in uniq]
            rng = np.random.default_rng(20261213)
            draws = [np.concatenate([memb[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(DRAWS)]
            X1 = np.column_stack([np.ones(len(lg)), lg])
            X2 = np.column_stack([np.ones(len(lg)), lg, dl])
            full = np.arange(len(lg))
            proj = {id(ix): (np.linalg.pinv(X1[ix]), np.linalg.pinv(X2[ix])) for ix in draws + [full]}  # least squares = pinv @ y

            def stats(y):
                def one(ix):
                    yy, t, l_ = y[ix], third[ix], le[ix]
                    p1, p2 = proj[id(ix)]
                    b1, b2 = p1 @ yy, p2 @ yy
                    return [yy.mean()] + [yy[t == k].mean() for k in range(3)] + [yy[l_].mean(), b1[0], b1[1], b2[0], b2[1], b2[2]]
                pt = one(full)
                bs = np.array([one(ix) for ix in draws])
                lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
                keys = ["mean", "third1_low_gap", "third2", "third3_high_gap", "a_no_more_cited", "at_equal_count", "slope_per_log_count",
                        "at_equal_count_and_base_loss", "slope_log_count_given_loss", "slope_base_loss_given_count"]
                r = {k: [round(float(p), 3), round(float(l), 3), round(float(h), 3)] for k, p, l, h in zip(keys, pt, lo, hi)}
                r["mean_shared_interval"] = [round(float(v), 3) for v in shared(y, members)]
                return r
            res = {"n": int(len(gap)), "n_a_no_more_cited": int(le.sum()),
                   "thirds_gap_range": [[int(gap[third == k].min()), int(gap[third == k].max()), int((third == k).sum())] for k in range(3)],
                   "corr_gap_log_with_base_loss_gap": round(float(np.corrcoef(lg, dl)[0, 1]), 3)}
            V = {}
            for n, v in SC.items():
                for part in ("m", "A", "C", "rawA", "rawC"):
                    V[(n, part)] = v[part][mask]
            rows = {}
            names = list(SC)
            for n in names:
                rows[f"{n} | margin"] = stats(V[(n, "m")])
            # differences the records read
            diffs = []
            for r in ("all", "qkv"):
                for k in ("", "_s2"):
                    cn = f"canon_{r}{k}"
                    diffs += [(cn, "base"), (cn, f"scrambled_{r}{k}"), (cn, f"stories_{r}")]
                    diffs += [(f"chrono_{r}{k}", cn), (cn, f"blocks_{r}{k}"), (f"chrono_{r}{k}", f"blocks_{r}{k}")]
                    diffs += [(f"scrambled_{r}{k}", "base"), (f"blocks_{r}{k}", "base"), (f"chrono_{r}{k}", "base"), (f"chrono_{r}{k}", f"stories_{r}"), (f"again:{cn}", cn)]
                diffs += [(f"stories_{r}", "base")]
            for x, y in diffs:
                rows[f"{x} minus {y} | margin"] = stats(V[(x, "m")] - V[(y, "m")])
                if s == "w2":
                    for part in ("A", "C", "rawA", "rawC"):
                        rows[f"{x} minus {y} | {part}"] = stats(V[(x, part)] - V[(y, part)])
            if s == "w2":
                for n in ("base", "canon_all", "canon_qkv"):
                    for part in ("A", "C"):
                        rows[f"{n} | {part}"] = stats(V[(n, part)])
            # does C (b after the control) go with the CONTROL's own standing? (a test of generic priming by a well-known verse)
            if s == "w2":
                pr = {}
                lc_ = np.log1p(c)
                la_ = np.log1p(a)
                for n in ("base", "canon_all", "canon_all_s2", "canon_qkv", "scrambled_all", "stories_all", "chrono_all", "blocks_all"):
                    def slope(y, xcol, ix):
                        X = np.column_stack([np.ones(len(ix)), xcol[ix]])
                        return np.linalg.lstsq(X, y[ix], rcond=None)[0][1]
                    entry = {}
                    for lab, y, xcol in (("C on log(1+control count)", V[(n, "C")], lc_), ("A on log(1+a count)", V[(n, "A")], la_),
                                         ("C on control's base loss (nats/token, in context)", V[(n, "C")], G["lc"][mask]),
                                         ("A on a's base loss (nats/token, in context)", V[(n, "A")], G["la"][mask]),
                                         ("margin on log(1+a-b link votes)", V[(n, "m")], lvl)):
                        pt = slope(y, xcol, np.arange(len(y)))
                        bs = np.array([slope(y, xcol, ix) for ix in draws])
                        entry[lab] = [round(float(pt), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
                    pr[n] = entry
                res["priming_checks"] = pr
            res["rows"] = rows
            out[f"{s}_{subset_name}"] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "standing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # tables
    f = lambda t: f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})"
    for k in ("imbalance_w2", "imbalance_w2_599", "imbalance_w2_quotations"):
        md += [f"## {k}", "", "```", json.dumps(out[k], indent=1), "```", ""]
    cols = ["mean", "third1_low_gap", "third2", "third3_high_gap", "a_no_more_cited", "at_equal_count", "slope_per_log_count", "at_equal_count_and_base_loss"]
    for key in ("w2_600", "w2_599", "w2_quotations_189"):
        r = out[key]
        md += [f"## {key}: n {r['n']}, a no more cited than the control: {r['n_a_no_more_cited']}; thirds of the count gap (min, max, n): {r['thirds_gap_range']}; "
               f"corr(log-count gap, base-loss gap) {r['corr_gap_log_with_base_loss_gap']}", "",
               "| row | " + " | ".join(cols) + " | mean, shared interval |", "|---|" + "---|" * (len(cols) + 1)]
        for name, st in r["rows"].items():
            md.append(f"| {name.replace(' | ', ', ')} | " + " | ".join(f(st[c]) for c in cols) + f" | {f(st['mean_shared_interval'])} |")
        if "priming_checks" in r:
            md += ["", "Slopes (95% interval, b's chapters resampled):", "", "| arm | " + " | ".join(next(iter(r["priming_checks"].values()))) + " |", "|---|" + "---|" * 5]
            for n, e in r["priming_checks"].items():
                md.append(f"| {n} | " + " | ".join(f(v) for v in e.values()) + " |")
        md.append("")
    (OUT / "standing_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("written", OUT / "standing.json", OUT / "standing_tables.md")


if __name__ == "__main__":
    main()
