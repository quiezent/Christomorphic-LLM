"""How far, where and which way training moved the weights, read from the saved adapters of rounds 1 and 2.

Nothing is trained and no model is run. In every run the base weights were frozen (and loaded in 4-bit); training
added to each adapted matrix W a change dW = (alpha / r) B A of rank at most 16. This script reads B and A from
runs/train/*/adapter and the base matrices from the Hugging Face cache.

    python weights_moved.py base      # ||W|| of every adapted base matrix, once a model -> runs/weights/base_{key}.json
    python weights_moved.py measure   # sizes, places and directions -> runs/weights/weights_moved.json, per_matrix.npz
    python weights_moved.py report    # the tables -> runs/weights/report.md
    python weights_moved.py quant     # for scale: how far 4-bit rounding moves the same matrices (Ministral; uses the card)

1. How far. ||dW||_F against ||W||_F of the BF16 base matrix: the median over matrices, and the pooled figure
   sqrt(sum ||dW||^2 / sum ||W||^2).
2. Where. The share of sum ||dW||^2 by block and by kind of matrix, and the relative change of each.
3. Which way.
   a. Same start. The arms of one training run share the seed, so the same initial A. cos(dW_x, dW_y), pooled over
      matrices: sum <dW_x, dW_y> / sqrt(sum ||dW_x||^2 * sum ||dW_y||^2).
   b. Different starts (run 1 against run 2). The cosine is not a fair measure there: A starts random, so each run
      writes through its own 16 input directions. The output side is compared instead. For one matrix,
          out(x, y) = ||dW_x^T dW_y||_F^2 / (||dW_x dW_x^T||_F * ||dW_y dW_y^T||_F),
      which is 1 when both changes write the same output directions with the same weights, and about
      sqrt(pr_x pr_y) / d_out for unrelated ones (pr: the participation ratio of the squared singular values).
      The same on the input side, in(x, y), documents the shared start.

The reading, fixed on 1 December 2026 before any of these numbers existed:
- Sizes, places and same-start cosines are descriptions. No rule is set for them.
- T, can the measure see the text? For a Bible arm X with two runs: out(X run 2, X run 1) minus
  out(X run 2, TinyStories run 1), the mean over matrices. The measure sees the text if the 95% interval
  (whole blocks resampled, 2,000 draws) is above zero.
- O, does the order leave a repeatable mark? For two arms X and C that read the same verses equally often, with two
  runs each: O = 1/2 [out(X1, X2) + out(C1, C2)] - 1/2 [out(X1, C2) + out(C1, X2)], the mean over matrices. The order
  is read as leaving a repeatable mark on the direction of the change if the 95% interval is above zero.
  Contrasts: Ministral round 1 links / scrambled, links / wrong links, wrong links / scrambled; Gemma round 1
  links / scrambled; Ministral round 2 links pairs / rewired control.
  A mark would show that two arms moved the weights differently in a way that repeats. It would not show that the
  difference is the Bible's relations and not any order. No mark would mean only that this measure does not see one.
  Where T fails for a model, O is not read for it.
- Matrices are not independent, and there are two training runs an arm, so the intervals are a guide to how evenly
  a figure holds across the blocks and not a test across trainings.
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).parent
TRAIN = HERE / "runs" / "train"
OUT = HERE / "runs" / "weights"
R = 16
DRAWS = 2000

ARMS = {  # every adapter of rounds 1 and 2; "_s2" is the second training run (another seed)
    "olmo3_7b": ["links", "scrambled", "tinystories"],
    "ministral3_8b": ["links", "links_s2", "scrambled", "scrambled_s2", "wrong", "wrong_s2", "tinystories",
                      "pairs_links", "pairs_links_s2", "pairs_scrambled", "pairs_scrambled_s2", "pairs_tinystories"],
    "gemma4_e4b": ["links", "links_s2", "scrambled", "scrambled_s2", "tinystories", "links_void_45min"],
}
CHECKPOINTS = ["pairs_links", "pairs_links_s2", "pairs_scrambled", "pairs_scrambled_s2", "pairs_tinystories"]  # adapter_25, adapter_50
T_TESTS = {  # model -> [(Bible arm run 2, the same arm run 1, TinyStories run 1)]
    "ministral3_8b": [("links_s2", "links", "tinystories"), ("scrambled_s2", "scrambled", "tinystories"),
                      ("wrong_s2", "wrong", "tinystories"), ("pairs_links_s2", "pairs_links", "pairs_tinystories"),
                      ("pairs_scrambled_s2", "pairs_scrambled", "pairs_tinystories")],
    "gemma4_e4b": [("links_s2", "links", "tinystories"), ("scrambled_s2", "scrambled", "tinystories")],
}
O_TESTS = {  # model -> [(label, X, C)]
    "ministral3_8b": [("round 1 links / scrambled", "links", "scrambled"), ("round 1 links / wrong links", "links", "wrong"),
                      ("round 1 wrong links / scrambled", "wrong", "scrambled"),
                      ("round 2 links pairs / rewired control", "pairs_links", "pairs_scrambled")],
    "gemma4_e4b": [("round 1 links / scrambled", "links", "scrambled")],
}


def kind(name):
    return name.rsplit(".", 1)[-1]


def block(name):
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


def adapter_dir(key, arm, part="adapter"):
    return TRAIN / f"{key}_{arm}" / part


def scale_of(d):
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == R and not cfg.get("use_rslora") and not cfg.get("use_dora"), cfg
    return cfg["lora_alpha"] / cfg["r"]


def factor(d):
    """matrix name -> (L [out, r] = U S, V [in, r], s [r]) with dW = (alpha / r) B A = L V^T. QR and SVD in float64."""
    scale = scale_of(d)
    out = {}
    with safe_open(str(d / "adapter_model.safetensors"), "pt") as f:
        for ka in f.keys():
            if ".lora_A." not in ka:
                continue
            a = f.get_tensor(ka).to(torch.float64)                                   # [r, in]
            b = f.get_tensor(ka.replace(".lora_A.", ".lora_B.")).to(torch.float64)   # [out, r]
            qb, rb = torch.linalg.qr(b)       # b = qb rb
            qa, ra = torch.linalg.qr(a.T)     # a.T = qa ra, so b a = qb (rb ra.T) qa.T
            um, s, vmh = torch.linalg.svd(scale * rb @ ra.T)
            name = ka.replace("base_model.model.", "").replace(".lora_A.weight", "")
            out[name] = ((qb @ um) * s).to(torch.float32), (qa @ vmh.T).to(torch.float32), s
    return out


def raw_a(d):
    with safe_open(str(d / "adapter_model.safetensors"), "pt") as f:
        return {k.replace("base_model.model.", "").replace(".lora_A.weight", ""): f.get_tensor(k).to(torch.float32)
                for k in f.keys() if ".lora_A." in k}


def pair(fx, fy, names):
    """Rows over matrices: <dW_x, dW_y>, ||dW_x||^2, ||dW_y||^2, out, in, out unweighted, in unweighted, chance for out."""
    rows = []
    for n in names:
        lx, vx, sx = fx[n]
        ly, vy, sy = fy[n]
        gl = lx.T.double() @ ly.double()   # Sx Ux^T Uy Sy
        gv = vx.T.double() @ vy.double()   # Vx^T Vy
        e4 = float(torch.sqrt((sx ** 4).sum() * (sy ** 4).sum()))
        ok = (sx[:, None] > 1e-12 * sx[0]) & (sy[None, :] > 1e-12 * sy[0])
        uu = torch.where(ok, gl / (sx[:, None] * sy[None, :]).clamp_min(1e-300), torch.zeros_like(gl))
        prx = float((sx ** 2).sum() ** 2 / (sx ** 4).sum())
        pry = float((sy ** 2).sum() ** 2 / (sy ** 4).sum())
        rows.append((float((gl * gv).sum()), float((sx ** 2).sum()), float((sy ** 2).sum()),
                     float((gl ** 2).sum()) / e4, float(((sx[:, None] * gv * sy[None, :]) ** 2).sum()) / e4,
                     float((uu ** 2).sum()) / R, float((gv ** 2).sum()) / R, (prx * pry) ** 0.5 / lx.shape[0]))
    return np.array(rows)


def interval(d, rng, groups):
    """The mean over matrices, with a 95% interval from resampling whole blocks (a block's matrices stay together)."""
    ids = sorted(set(groups))
    members = [np.flatnonzero(groups == g) for g in ids]
    means = []
    for _ in range(DRAWS):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(ids), size=len(ids))])
        means.append(d[idx].mean())
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def snapshot(key):
    t = json.loads((TRAIN / f"{key}_links" / "train.json").read_text(encoding="utf-8"))
    return Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + t["model"].replace("/", "--")) / "snapshots" / t["revision"]


def base_index(key):
    index = {}
    for sh in sorted(snapshot(key).glob("*.safetensors")):
        with safe_open(str(sh), "pt") as f:
            for k in f.keys():
                index[k] = sh
    assert index, f"no base checkpoint for {key} in {snapshot(key)}"
    return index


def base_key(index, name):
    tail = name[name.index("layers."):] + ".weight"
    cands = [k for k in index if (k == tail or k.endswith("." + tail)) and not re.search(r"vision|audio|multi_modal|embed", k)]
    assert len(cands) == 1, (name, cands)
    return cands[0]


def base(args):
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        index = base_index(key)
        with safe_open(str(adapter_dir(key, "links") / "adapter_model.safetensors"), "pt") as f:
            shapes = {k.replace("base_model.model.", "").replace(".lora_B.weight", ""): None for k in f.keys() if ".lora_B." in k}
            for n in shapes:
                d_out = f.get_slice(f"base_model.model.{n}.lora_B.weight").get_shape()[0]
                d_in = f.get_slice(f"base_model.model.{n}.lora_A.weight").get_shape()[1]
                shapes[n] = (d_out, d_in)
        res = {}
        for i, (n, (d_out, d_in)) in enumerate(sorted(shapes.items())):
            k = base_key(index, n)
            with safe_open(str(index[k]), "pt") as f:
                w = f.get_tensor(k)
            assert tuple(w.shape) == (d_out, d_in), (n, k, tuple(w.shape), d_out, d_in)
            res[n] = {"key": k, "out": d_out, "in": d_in, "norm": float(w.to(torch.float32).double().pow(2).sum().sqrt())}
            if i % 40 == 0:
                print(key, i, len(shapes), n, res[n]["norm"], flush=True)
        (OUT / f"base_{key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(key, "base matrices", len(res), flush=True)


def sizes(f, names, bnorm):
    e = {n: float((f[n][2] ** 2).sum()) for n in names}
    w = {n: bnorm[n]["norm"] ** 2 for n in names}
    rel = np.array([(e[n] / w[n]) ** 0.5 for n in names])
    tot = sum(e.values())
    out = {"abs": tot ** 0.5, "pooled_rel": (tot / sum(w.values())) ** 0.5, "median_rel": float(np.median(rel)),
           "min_rel": float(rel.min()), "max_rel": float(rel.max()),
           "lead": float(np.median([float(f[n][2][0] ** 2 / (f[n][2] ** 2).sum()) for n in names])),
           "by_kind": {}, "by_block": []}
    for k in sorted({kind(n) for n in names}):
        nn = [n for n in names if kind(n) == k]
        out["by_kind"][k] = {"share": sum(e[n] for n in nn) / tot, "rel": (sum(e[n] for n in nn) / sum(w[n] for n in nn)) ** 0.5}
    for b in sorted({block(n) for n in names}):
        nn = [n for n in names if block(n) == b]
        out["by_block"].append({"block": b, "share": sum(e[n] for n in nn) / tot, "rel": (sum(e[n] for n in nn) / sum(w[n] for n in nn)) ** 0.5})
    return out


def measure(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261201)
    res, arrays = {}, {}
    for key in args.keys:
        bnorm = json.loads((OUT / f"base_{key}.json").read_text(encoding="utf-8"))
        arms = ARMS[key]
        fs = {}
        for arm in arms:
            fs[arm] = factor(adapter_dir(key, arm))
            print(key, arm, "read", len(fs[arm]), flush=True)
        names = sorted(fs[arms[0]])
        assert all(sorted(fs[a]) == names for a in arms) and sorted(bnorm) == names
        r = {"matrices": len(names), "adapted_parameters": int(sum(bnorm[n]["out"] * bnorm[n]["in"] for n in names)),
             "adapter_parameters": int(sum(R * (bnorm[n]["out"] + bnorm[n]["in"]) for n in names)),
             "adapters": {a: sizes(fs[a], names, bnorm) for a in arms}, "pairs": {}, "T": [], "O": [], "progress": {}, "A_cos": {}}
        per = {}
        for i, x in enumerate(arms):
            for y in arms[i + 1:]:
                p = pair(fs[x], fs[y], names)
                per[(x, y)] = per[(y, x)] = p
                cosm = p[:, 0] / np.sqrt(p[:, 1] * p[:, 2])
                r["pairs"][f"{x}|{y}"] = {"cos_pooled": float(p[:, 0].sum() / np.sqrt(p[:, 1].sum() * p[:, 2].sum())),
                                           "cos_mean": float(cosm.mean()), "out": float(p[:, 3].mean()), "in": float(p[:, 4].mean()),
                                           "out_unweighted": float(p[:, 5].mean()), "in_unweighted": float(p[:, 6].mean()),
                                           "chance_out": float(p[:, 7].mean()), "chance_unweighted": float(np.mean([R / bnorm[n]["out"] for n in names]))}
                arrays[f"{key}|{x}|{y}|cos"] = cosm
                arrays[f"{key}|{x}|{y}|out"] = p[:, 3]
                arrays[f"{key}|{x}|{y}|in"] = p[:, 4]
        kinds = np.array([kind(n) for n in names])
        blocks = np.array([block(n) for n in names])
        for x2, x1, t1 in T_TESTS.get(key, []):
            d = per[(x2, x1)][:, 3] - per[(x2, t1)][:, 3]
            r["T"].append({"arm": x1, "same_arm": float(per[(x2, x1)][:, 3].mean()), "tinystories": float(per[(x2, t1)][:, 3].mean()),
                           "T": interval(d, rng, blocks), "by_kind": {k: float(d[kinds == k].mean()) for k in sorted(set(kinds))}})
        for label, x, c in O_TESTS.get(key, []):
            x2, c2 = x + "_s2", c + "_s2"
            same = 0.5 * (per[(x, x2)][:, 3] + per[(c, c2)][:, 3])
            cross = 0.5 * (per[(x, c2)][:, 3] + per[(c, x2)][:, 3])
            r["O"].append({"label": label, "same_arm": float(same.mean()), "other_arm": float(cross.mean()), "O": interval(same - cross, rng, blocks),
                           "by_kind": {k: float((same - cross)[kinds == k].mean()) for k in sorted(set(kinds))},
                           "unweighted": interval(0.5 * (per[(x, x2)][:, 5] + per[(c, c2)][:, 5]) - 0.5 * (per[(x, c2)][:, 5] + per[(c, x2)][:, 5]), rng, blocks)})
        if key == "ministral3_8b":  # round 2 kept the adapter at 25% and 50% of the pass
            for arm in CHECKPOINTS:
                rows = {}
                for part in ("adapter_25", "adapter_50"):
                    fc = factor(adapter_dir(key, arm, part))
                    p = pair(fc, fs[arm], names)
                    rows[part] = {"pooled_rel": sizes(fc, names, bnorm)["pooled_rel"],
                                  "cos_with_final": float(p[:, 0].sum() / np.sqrt(p[:, 1].sum() * p[:, 2].sum()))}
                rows["adapter"] = {"pooled_rel": r["adapters"][arm]["pooled_rel"], "cos_with_final": 1.0}
                r["progress"][arm] = rows
        del fs, per
        aa = {a: raw_a(adapter_dir(key, a)) for a in arms}   # the trained A factors themselves: do arms of one run share their start?
        for i, x in enumerate(arms):
            for y in arms[i + 1:]:
                num = sum(float((aa[x][n].double() * aa[y][n].double()).sum()) for n in names)
                den = (sum(float(aa[x][n].double().pow(2).sum()) for n in names) * sum(float(aa[y][n].double().pow(2).sum()) for n in names)) ** 0.5
                r["A_cos"][f"{x}|{y}"] = num / den
        del aa
        res[key] = r
        print(key, "done", flush=True)
    (OUT / "weights_moved.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / "per_matrix.npz", **arrays)


def report(args):
    res = json.loads((OUT / "weights_moved.json").read_text(encoding="utf-8"))
    L = ["# How far, where and which way the adapters moved the weights (rounds 1 and 2)", "",
         "Generated by `weights_moved.py report` from `weights_moved.json`. Nothing was trained and no model was run.", ""]
    pc = lambda v: f"{100 * v:.2f}%"
    for key, r in res.items():
        L += [f"## {key}", "", f"- Adapted matrices: {r['matrices']}, holding {r['adapted_parameters'] / 1e9:.2f} billion frozen weights. "
              f"The adapter adds {r['adapter_parameters'] / 1e6:.1f} million trainable numbers ({100 * r['adapter_parameters'] / r['adapted_parameters']:.2f}% as many).", "",
              "### How far", "", "| Adapter | Change, pooled | Median matrix | Smallest to largest matrix | Share of a change in its first direction (median) |", "|---|---:|---:|---|---:|"]
        for a, s in r["adapters"].items():
            L.append(f"| {a} | {pc(s['pooled_rel'])} | {pc(s['median_rel'])} | {pc(s['min_rel'])} to {pc(s['max_rel'])} | {s['lead']:.2f} |")
        L += ["", "### Where", "", "Share of the whole change (and the relative change) by kind of matrix:", ""]
        ks = sorted(next(iter(r["adapters"].values()))["by_kind"])
        L += ["| Adapter | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
        for a, s in r["adapters"].items():
            L.append(f"| {a} | " + " | ".join(f"{100 * s['by_kind'][k]['share']:.0f}% ({pc(s['by_kind'][k]['rel'])})" for k in ks) + " |")
        nb = len(next(iter(r["adapters"].values()))["by_block"])
        cuts = [0, nb // 3, 2 * nb // 3, nb]
        bnorm = json.loads((OUT / f"base_{key}.json").read_text(encoding="utf-8"))
        wsq = [sum(v["norm"] ** 2 for n, v in bnorm.items() if block(n) == b) for b in range(nb)]
        even = [sum(wsq[lo:hi]) / sum(wsq) for lo, hi in zip(cuts, cuts[1:])]
        L += ["", f"By thirds of the {nb} blocks (the thirds hold {', '.join(str(hi - lo) for lo, hi in zip(cuts, cuts[1:]))} blocks). "
              "The relative change sets each third's change against that third's own size. A share of the whole change depends on the blocks' sizes too: "
              f"a change that moved every block by the same fraction of its size would put {', '.join(f'{100 * e:.1f}%' for e in even)} in the three thirds.", "",
              "| Adapter | Relative change: first, middle, last third | Last over first | Share of the whole change: first, middle, last | Block that moved most (relative) |", "|---|---|---:|---|---|"]
        for a, s in r["adapters"].items():
            bb = s["by_block"]
            esq = [b["share"] for b in bb]   # shares of the adapter's whole squared change
            rels = [(sum(esq[lo:hi]) / sum(wsq[lo:hi])) ** 0.5 for lo, hi in zip(cuts, cuts[1:])]   # up to one common factor per adapter
            k = s["pooled_rel"] / (sum(esq) / sum(wsq)) ** 0.5
            top = max(bb, key=lambda b: b["rel"])
            L.append(f"| {a} | " + ", ".join(pc(k * v) for v in rels) + f" | {rels[2] / rels[0]:.2f} | "
                     + ", ".join(f"{100 * sum(esq[lo:hi]):.1f}%" for lo, hi in zip(cuts, cuts[1:])) + f" | {top['block']} ({pc(top['rel'])}) |")
        L += ["", "### Which way", "", "Every pair of adapters. `cos` is the pooled cosine of the two changes; `out` and `in` are the agreement of their output and input sides (mean over matrices). "
              "Pairs from different runs started from different A, so read their `cos` and `in` as documentation of that, and `out` as the comparison.", "",
              "| Pair | cos | out | in | A factors' cosine | chance for out |", "|---|---:|---:|---:|---:|---:|"]
        for k, p in r["pairs"].items():
            L.append(f"| {k.replace('|', ' / ')} | {p['cos_pooled']:+.3f} | {p['out']:.3f} | {p['in']:.3f} | {r['A_cos'][k]:+.3f} | {p['chance_out']:.4f} |")
        if r["T"]:
            pm = lambda x, y, f: (r["pairs"].get(f"{x}|{y}") or r["pairs"][f"{y}|{x}"])[f]
            L += ["", "**T, can the measure see the text?** Output agreement of a Bible arm's second run with its own first run, against its agreement with TinyStories' run. "
                  "The interval resamples whole blocks: it says how evenly the figure holds across the blocks, and is not a margin over repeated trainings. "
                  "The last column weights all 16 directions of a change equally (no interval was computed for it).", "",
                  "| Arm | With its own first run | With TinyStories | T (95% interval) | T with all directions weighted equally |", "|---|---:|---:|---|---:|"]
            for t, (x2, x1, t1) in zip(r["T"], T_TESTS[key]):
                L.append(f"| {t['arm']} | {t['same_arm']:.3f} | {t['tinystories']:.3f} | {t['T'][0]:+.3f} ({t['T'][1]:+.3f} to {t['T'][2]:+.3f}) | "
                         f"{pm(x2, x1, 'out_unweighted') - pm(x2, t1, 'out_unweighted'):+.4f} |")
        if r["O"]:
            L += ["", "**O, does the order leave a repeatable mark?** Output agreement between two runs of the same arm, against two runs of different arms. "
                  "Each arm was trained twice, so each contrast holds one repeat; the intervals again describe evenness across blocks.", "",
                  "| Contrast | Same arm | Other arm | O (95% interval) | Unweighted (95% interval) |", "|---|---:|---:|---|---|"]
            for o in r["O"]:
                L.append(f"| {o['label']} | {o['same_arm']:.3f} | {o['other_arm']:.3f} | {o['O'][0]:+.4f} ({o['O'][1]:+.4f} to {o['O'][2]:+.4f}) | "
                         f"{o['unweighted'][0]:+.4f} ({o['unweighted'][1]:+.4f} to {o['unweighted'][2]:+.4f}) |")
        if r["progress"]:
            L += ["", "### Within the pass (round 2)", "", "| Adapter | Change at 25% | at 50% | at the end | cos of the 25% change with the final | of the 50% change |", "|---|---:|---:|---:|---:|---:|"]
            for a, rows in r["progress"].items():
                L.append(f"| {a} | {pc(rows['adapter_25']['pooled_rel'])} | {pc(rows['adapter_50']['pooled_rel'])} | {pc(rows['adapter']['pooled_rel'])} | "
                         f"{rows['adapter_25']['cos_with_final']:+.3f} | {rows['adapter_50']['cos_with_final']:+.3f} |")
        L.append("")
    q = OUT / "quant.json"
    if q.exists():
        qq = json.loads(q.read_text(encoding="utf-8"))
        L += ["## For scale: 4-bit rounding (Ministral)", "", f"- Rounding the BF16 matrices to 4 bits (NF4), as every run and base itself did, moves them by {pc(qq['pooled_rel'])} pooled "
              f"(median matrix {pc(qq['median_rel'])}, {pc(qq['min_rel'])} to {pc(qq['max_rel'])}).", ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def quant(args):
    """How far loading in 4-bit (NF4, as in training) moves each adapted Ministral matrix from its BF16 values."""
    import bitsandbytes as bnb
    key = "ministral3_8b"
    bnorm = json.loads((OUT / f"base_{key}.json").read_text(encoding="utf-8"))
    index = base_index(key)
    num, den, rel = 0.0, 0.0, []
    for i, (n, b) in enumerate(sorted(bnorm.items())):
        with safe_open(str(index[b["key"]]), "pt") as f:
            w = f.get_tensor(b["key"])
        p = bnb.nn.Params4bit(w.to(torch.bfloat16), requires_grad=False, compress_statistics=False, quant_type="nf4").to("cuda")
        back = bnb.functional.dequantize_4bit(p.data, p.quant_state).float()
        e = float((back - w.to("cuda").float()).double().pow(2).sum())
        num, den = num + e, den + b["norm"] ** 2
        rel.append((e ** 0.5) / b["norm"])
        if i % 40 == 0:
            print(i, n, rel[-1], flush=True)
        del p, back
    res = {"pooled_rel": (num / den) ** 0.5, "median_rel": float(np.median(rel)), "min_rel": float(min(rel)), "max_rel": float(max(rel)), "matrices": len(rel)}
    (OUT / "quant.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("base", base), ("measure", measure), ("report", report), ("quant", quant)):
        s = sub.add_parser(name)
        s.add_argument("--keys", nargs="+", default=list(ARMS))
        s.set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)
