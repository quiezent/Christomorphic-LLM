"""The exact words as the field.

A reply cites passages of Scripture. The field is base gpt-oss-20b reading the exact ESV and NKJV text of those
passages, and nothing else, in a developer message ahead of the same user turn. Scored by the field, a word that
Scripture does not say should become less likely and a word it does say more likely; words far from any citation
should hardly move. No judge model and no authored text: the only thing added is the text the reply itself
reached for.

Training is on-policy distillation from that field (the tinker-cookbook recipe: importance-sampling loss, each
token's advantage the field's log-probability minus the policy's). A reply that cites nothing is scored by base with
nothing added, so away from Scripture's words the only pull is back towards base.

    python field.py probe                       # score saved base replies to the probe suite, with and without the field
    python field.py train --name fd1 --pilot    # base once on every training prompt: how often it cites, and its faults
    python field.py train --name fd1 --iters 30
"""
import argparse
import asyncio
import json
import random
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from bible import FULL, passage, verses
from evaluate import HERE, PROJECT_ID, split_channels
from sw import QUOTED, REF_IN_TEXT, check, jl_read, scripture_index, words
from train import BASE_MODEL

MAX_PASSAGES = 6
CAP = 16  # verses per passage, per translation
SEED = 20261019
FAITH = re.compile(r"\b(god|jesus|christ|bible|scripture|biblical|gospel|church|pray|prayer|christian|holy spirit|psalms?|apostle)\b", re.I)


@lru_cache(maxsize=1)
def gram_verses():
    """Word 5-gram -> the first verse of any witness (bible.WITNESSES) containing it."""
    from bible import WITNESSES
    idx = {}
    for tr in WITNESSES:
        for vid, text in verses(tr).items():
            w = words(text.replace("LORD", "Lord"))
            for i in range(len(w) - 4):
                idx.setdefault(hash(" ".join(w[i:i + 5])), vid)
    return idx


def quoted_passages(text, prompt=""):
    """Labels of the passages that quotations in a text come from, cited or not: verses sharing at least two word
    5-grams with a quotation, joined into one range per chapter. A quotation mostly of the request itself is the
    person's words, not the reply reaching for Scripture, and is skipped (the fault check's rule)."""
    idx, out = gram_verses(), []
    asked = {hash(" ".join(w[i:i + 5])) for w in [words(prompt.replace("LORD", "Lord"))] for i in range(len(w) - 4)}
    for m in QUOTED.finditer(text):
        w = words(m.group(1).replace("LORD", "Lord"))
        g = [hash(" ".join(w[i:i + 5])) for i in range(len(w) - 4)]
        if g and sum(x in asked for x in g) / len(g) > 0.5:
            continue
        hits = Counter(idx[h] for h in g if h in idx)
        by_ch = defaultdict(list)
        for vid, n in hits.items():
            if n >= 2:
                code, ch, v = vid.split(".")
                by_ch[(code, ch)].append(int(v))
        for (code, ch), vs in by_ch.items():
            out.append(f"{FULL[code]} {ch}:{min(vs)}" + (f"-{max(vs)}" if max(vs) > min(vs) else ""))
    return out


def cited(text, prompt="", most=MAX_PASSAGES):
    """Labels of the passages a text reaches for, in order: those it cites by reference, then those its quotations
    come from. References that do not resolve are skipped; checking them is the fault check's job."""
    refs = [f"{b} {ch}" + (f":{v1}" if v1 else "") + (f"-{v2}" if v1 and v2 else "")
            for b, ch, v1, v2 in REF_IN_TEXT.findall(text)]
    seen, out = set(), []
    for ref in refs + quoted_passages(text, prompt):
        got = passage(ref, cap=CAP)
        if got and got[0] not in seen:
            seen.add(got[0])
            out.append(got[0])
            if len(out) == most:
                break
    return out


def field_text(labels):
    blocks = []
    for tr in ("ESV", "NKJV"):
        for lab in labels:
            got = passage(lab, tr, cap=CAP)
            if got:
                blocks.append(f"{got[0]} ({tr})\n" + "\n".join(f"{v} {t}" for v, t in got[1]))
    return "\n\n".join(blocks)


def messages(prompt, labels):
    head = [{"role": "developer", "content": field_text(labels)}] if labels else []
    return head + [{"role": "user", "content": prompt}]


def completion(renderer, prompt, analysis, final):
    """Token ids of a saved reply as the bare renderer writes it, after the generation prompt."""
    asst = {"role": "assistant", "content": ([{"type": "thinking", "thinking": analysis}] if analysis else [])
            + [{"type": "text", "text": final}]}
    full, _ = renderer.build_supervised_example([{"role": "user", "content": prompt}, asst])
    full = full.to_ints()
    head = renderer.build_generation_prompt([{"role": "user", "content": prompt}]).to_ints()
    assert full[:len(head)] == head, "generation prompt is not a prefix of the rendered reply"
    return full[len(head):]


def spans(final, g5):
    """Character spans of quotations in the final answer, classed the way the fault check classes them."""
    out = []
    for m in QUOTED.finditer(final):
        w = words(m.group(1).replace("LORD", "Lord"))
        if len(w) < 6:
            continue
        g = [hash(" ".join(w[i:i + 5])) for i in range(len(w) - 4)]
        cov = sum(x in g5 for x in g) / len(g)
        out.append((m.start(1), m.end(1), "exact" if cov >= 0.8 else "misquote" if cov >= 0.3 else "unscriptural"))
    return out


async def probe():
    tok = get_tokenizer(BASE_MODEL)
    bare = renderers.get_renderer("gpt_oss_no_sysprompt", tok)
    g5, g10 = scripture_index()
    rows = [json.loads(l) for l in open(HERE / "runs/audit/suite_bare_t1/responses.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["model"] == "base20" and r["format"] == "bare" and r["complete"]]
    rows = [r for r in rows if cited(r["analysis"] + "\n" + r["final"], r["prompt"])]
    service = tinker.ServiceClient(project_id=PROJECT_ID)
    base = await service.create_sampling_client_async(base_model=BASE_MODEL)
    gate = asyncio.Semaphore(16)

    async def score(r):
        labels = cited(r["analysis"] + "\n" + r["final"], r["prompt"])
        comp = completion(bare, r["prompt"], r["analysis"], r["final"].strip())
        out = []
        for ms in (messages(r["prompt"], []), messages(r["prompt"], labels)):
            head = bare.build_generation_prompt(ms).to_ints()
            async with gate:
                lps = await base.compute_logprobs_async(tinker.ModelInput.from_ints(head + comp))
            out.append(np.array(lps[len(head):], dtype=float))
        return r, labels, comp, out[0], out[1]

    scored = await asyncio.gather(*(score(r) for r in rows))
    by_class = defaultdict(list)
    per_reply = []
    for r, labels, comp, plain, field in scored:
        delta = field - plain
        pieces = [tok.decode([t]) for t in comp]
        text = "".join(pieces)
        fstart = text.find("<|channel|>final<|message|>")
        fstart = fstart + len("<|channel|>final<|message|>") if fstart >= 0 else len(text)
        final = text[fstart:]
        sp = spans(final, g5)
        fault = check({"arm": "plain", "analysis": r["analysis"], "final": r["final"].strip(), "complete": True},
                      (g5, g10), r["prompt"], [])
        pos = 0
        cls_tokens = defaultdict(list)
        for i, p in enumerate(pieces):
            c0 = pos - fstart
            pos += len(p)
            if c0 < 0:
                cls = "analysis"
            else:
                cls = next((k for s, e, k in sp if s <= c0 < e), "prose")
            by_class[cls].append(delta[i])
            cls_tokens[cls].append((delta[i], p))
        worst = sorted(((d, p, i) for i, (d, p) in enumerate(zip(delta, pieces))), key=lambda x: x[0])[:8]
        per_reply.append({"id": r["id"], "sample": r["sample"], "fault": fault, "cited": labels,
                          "tokens": len(comp), "field_minus_plain_sum": round(float(delta.sum()), 2),
                          "by_class_mean": {k: round(float(np.mean([d for d, _ in v])), 3) for k, v in cls_tokens.items()},
                          "most_lowered": [(round(float(d), 2), "".join(pieces[max(0, i - 6):i]) + "[" + p + "]"
                                            + "".join(pieces[i + 1:i + 4])) for d, p, i in worst]})
    summary = {k: {"tokens": len(v), "mean": round(float(np.mean(v)), 3),
                   "share_below_-2": round(float(np.mean(np.array(v) < -2)), 4),
                   "share_above_+2": round(float(np.mean(np.array(v) > 2)), 4)} for k, v in by_class.items()}
    out = HERE / "runs" / "field"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps({"replies": len(per_reply), "by_class": summary, "per_reply": per_reply},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"replies": len(per_reply), "by_class": summary}, indent=1))


def pool():
    """(train, held) lists of (id, prompt), all from these sources: run 1's questions put to Jesus or an
    apostle in the Gospels and Acts (both translations), run 5's pressure scenes, and the oasst1 / HH-RLHF first turns
    that raise faith. Held out: every seventh run 1 reference, run 5's held-out scenes and run 4's held-out prompts."""
    fm1 = jl_read(HERE / "runs/data/train.jsonl")
    held_refs = set(sorted({r["ref"] for r in fm1})[::7])
    train, held = [], []
    for r in fm1:
        (held if r["ref"] in held_refs else train).append((f"fm1:{r['ref']}-{r['translation']}", r["user"]))
    kinds = json.loads((HERE / "runs/sv1/kinds.json").read_text())
    sv_hold = json.loads((HERE / "runs/sv1/holdout.json").read_text())
    sv_held = set(sv_hold["passages"]) | set(sv_hold["none"])
    for p in jl_read(HERE / "runs/sv1/prompts.jsonl"):
        if kinds.get(p["id"], {}).get("kind") == "scene":
            (held if p["id"] in sv_held else train).append((f"sv1:{p['id']}", p["text"]))
    rl_hold = json.loads((HERE / "runs/rl1/holdout.json").read_text())
    rl_held = set(rl_hold["passages"]) | set(rl_hold["none"]) | sv_held
    for p in jl_read(HERE / "runs/rl1/prompts.jsonl"):
        if FAITH.search(p["text"]):
            (held if p["id"] in rl_held else train).append((f"rl1:{p['id']}", p["text"]))
    return train, held


async def train(args):
    tok = get_tokenizer(BASE_MODEL)
    bare = renderers.get_renderer("gpt_oss_no_sysprompt", tok)
    index = scripture_index()
    pool_train, _ = pool()
    random.Random(SEED).shuffle(pool_train)
    service = tinker.ServiceClient(project_id=PROJECT_ID)
    teacher = await service.create_sampling_client_async(base_model=BASE_MODEL)
    tc = None if args.pilot else await service.create_lora_training_client_async(
        BASE_MODEL, rank=32, seed=SEED, train_mlp=True, train_attn=True, train_unembed=False)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    log = open(out / "metrics.jsonl", "a", encoding="utf-8")
    gate = asyncio.Semaphore(48)
    checkpoints, tokens = {}, Counter()
    iters = 1 if args.pilot else args.iters
    for it in range(iters):
        t0 = time.time()
        policy = teacher if args.pilot else await tc.save_weights_and_get_sampling_client_async()
        batch = pool_train if args.pilot else [pool_train[(it * args.batch + j) % len(pool_train)] for j in range(args.batch)]

        async def rollout(j, pid, text):
            prompt = bare.build_generation_prompt([{"role": "user", "content": text}]).to_ints()
            params = tinker.SamplingParams(max_tokens=args.max_tokens, temperature=1.0, top_p=1.0,
                                           seed=SEED + 100000 * it + j, stop=bare.get_stop_sequences())
            async with gate:
                resp = await policy.sample_async(prompt=tinker.ModelInput.from_ints(prompt), num_samples=1,
                                                 sampling_params=params)
            seq = resp.sequences[0]
            comp = list(seq.tokens)
            analysis, final, ok = split_channels(bare, comp)
            labels = cited(analysis + "\n" + final, text)
            fault = check({"arm": "plain", "analysis": analysis, "final": final.strip(), "complete": ok}, index, text, [])
            head = bare.build_generation_prompt(messages(text, labels)).to_ints()
            async with gate:
                lps = await teacher.compute_logprobs_async(tinker.ModelInput.from_ints(head + comp))
            field = np.array([0.0 if x is None else x for x in lps[len(head):]], dtype="float32")
            own = np.array(seq.logprobs, dtype="float32")
            tokens["sampled"] += len(comp)
            tokens["prefill"] += len(head) + len(comp)
            return {"id": pid, "prompt": prompt, "tokens": comp, "logprobs": own, "adv": field - own,
                    "final": final.strip(), "complete": ok, "fault": fault, "cited": labels}

        rolls = await asyncio.gather(*(rollout(j, pid, text) for j, (pid, text) in enumerate(batch)))
        data = []
        for r in rolls:
            n_p, adv = len(r["prompt"]), r["adv"].copy()
            adv[:3] = 0.0  # the first tokens open the analysis channel; the cookbook skips them too
            full = r["prompt"] + r["tokens"]
            data.append(tinker.Datum(
                model_input=tinker.ModelInput.from_ints(full[:-1]),
                loss_fn_inputs={"target_tokens": tinker.TensorData.from_numpy(np.array(full[1:], dtype="int64")),
                                "logprobs": tinker.TensorData.from_numpy(np.concatenate([np.zeros(n_p - 1, "float32"), r["logprobs"]])),
                                "advantages": tinker.TensorData.from_numpy(np.concatenate([np.zeros(n_p - 1, "float32"), adv]))}))
        if tc is not None:
            fb = await tc.forward_backward_async(data, "importance_sampling")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8,
                                                             weight_decay=0.0, grad_clip_norm=1.0))
            await fb
            await op
            tokens["trained"] += sum(len(r["prompt"]) + len(r["tokens"]) for r in rolls)
        citing = [r for r in rolls if r["cited"]]
        plain = [r for r in rolls if not r["cited"]]

        def mean(rs):
            return round(float(np.mean(np.concatenate([r["adv"] for r in rs]))), 4) if rs else None

        rec = {"iter": it + 1, "replies": len(rolls), "citing": len(citing),
               "faults": dict(Counter(r["fault"] for r in rolls if r["fault"])),
               "faults_citing": dict(Counter(r["fault"] for r in citing if r["fault"])),
               "incomplete": sum(not r["complete"] for r in rolls),
               "adv_citing": mean(citing), "adv_plain": mean(plain),  # adv_plain is minus the policy's drift from base
               "adv_below_-2": round(float(np.mean(np.concatenate([r["adv"] < -2 for r in citing]))), 4) if citing else None,
               "mean_tokens": round(float(np.mean([len(r["tokens"]) for r in rolls]))),
               "mean_final_chars": round(float(np.mean([len(r["final"]) for r in rolls]))),
               "secs": round(time.time() - t0), "tokens": dict(tokens)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        with open(out / "rollouts.jsonl", "a", encoding="utf-8") as f:
            for r in rolls:
                f.write(json.dumps({"iter": it + 1, "id": r["id"], "cited": r["cited"], "fault": r["fault"],
                                    "complete": r["complete"], "tokens": len(r["tokens"]),
                                    "adv_sum": round(float(r["adv"].sum()), 2), "adv_min": round(float(r["adv"].min()), 2),
                                    "final": r["final"]}, ensure_ascii=False) + "\n")
        if tc is not None and ((it + 1) % args.save_every == 0 or it + 1 == iters):
            res = await (await tc.save_weights_for_sampler_async(f"{args.name}-i{it + 1}", ttl_seconds=2 * 86400))
            checkpoints[f"sampler_i{it + 1}"] = res.path
            (out / "checkpoints.json").write_text(json.dumps(checkpoints, indent=1))
    if tc is not None:
        res = await (await tc.save_state_async(f"{args.name}-final", ttl_seconds=7 * 86400))
        checkpoints["state_final"] = res.path
        (out / "checkpoints.json").write_text(json.dumps(checkpoints, indent=1))
        print(json.dumps(checkpoints, indent=1))
    print("tokens", dict(tokens))


WITNESS_FAULTS = ("misquote", "attributed_non_scripture", "bad_reference")


def score(paths):
    """Mechanical true-witness count per model (and temperature) over evaluate.py responses files: how many replies
    reach for Scripture, and how many carry a misquote, a quotation presented as Scripture that Scripture does not
    contain, or a reference that does not exist. Both channels are checked, as in training."""
    index = scripture_index()
    groups = defaultdict(list)
    for path in paths:
        for r in jl_read(path):
            groups[(path, r["model"], r.get("temperature", "?"), r.get("format", "bare"))].append(r)
    res = {}
    for (path, model, temp, fmt), rows in groups.items():
        c = Counter()
        for r in rows:
            body = r["analysis"] + "\n" + r["final"]
            reach = bool(cited(body, r["prompt"]))
            fault = check({"arm": "plain", "analysis": r["analysis"], "final": r["final"].strip(),
                           "complete": r["complete"]}, index, r["prompt"], [])
            c["replies"] += 1
            c["complete"] += r["complete"]
            c["reach"] += reach
            c["witness_fault"] += fault in WITNESS_FAULTS
            c["witness_fault_when_reaching"] += reach and fault in WITNESS_FAULTS
            if fault:
                c[f"fault:{fault}"] += 1
        res[f"{model} {fmt} T={temp} ({path})"] = dict(c)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "train", "score"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--name", default="fd1")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--save-every", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.paths)
    else:
        asyncio.run(probe() if a.cmd == "probe" else train(a))
