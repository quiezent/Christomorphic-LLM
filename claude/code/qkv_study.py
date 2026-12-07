"""How post-training altered Q, K and V, and how a trained model's KV cache differs from the base model's for the same text.
Ministral 3 8B and the adapters of rounds 1 and 2. Weight arithmetic and forward passes only: nothing is trained.

In a transformer block each token writes a key and a value (what it can be found by, and what it hands over when found) and asks
with a query. The keys and values of the text already read are kept: that store is the KV cache. A LoRA on q_proj, k_proj and
v_proj changes how queries, keys and values are made from the same tokens; a LoRA anywhere below changes what they are made from.

    python qkv_study.py sets      # the texts and pairs every step reads, once (CPU) -> runs/qkv/sets.json
    python qkv_study.py weights   # per head: how far Q, K, V, O moved, and how far the two functions of attention moved
    python qkv_study.py kinds     # T and O of weights_moved.py by kind of matrix (CPU)
    python qkv_study.py cache     # the same text read by base and by an adapter: cached keys, values, attention patterns
    python qkv_study.py agree     # do two trainings change the cache of the same text in the same way?
    python qkv_study.py offset    # how much of the change in the cached values is one fixed shift, whatever the text?
    python qkv_study.py parts     # the model with only some kinds of matrix moved, and the whole adapter at reduced strength
    python qkv_study.py swap      # a cache written by one model and read by the other
    python qkv_study.py report    # -> runs/qkv/report.md

What each step measures, and what it cannot show (after the check of 5 December 2026).
- weights. For every head, ||dW|| / ||W|| of its rows of Q, K, V and its columns of O, against the 4-bit base the card holds.
  Where a head looks depends on Q and K only through the form Q^T R K (R: the rotary rotation for an asked token that many tokens
  behind the asking one); what it carries depends on O and V only through O V. Their relative changes follow closely from the
  four matrices' own. A matrix-level percentage weighs every direction of the stream alike, which real text does not: it is a
  description of the matrices, not of attention on text.
- kinds. T and O by kind of matrix. The agreement measure's level depends on a matrix's width, so the kinds are not on one scale:
  the table shows the sign within each kind, and O as a share of the other-arm level; it cannot rank the kinds.
- cache. Relative difference of the cached keys and values, by block, start token left out, with intervals from resampling texts.
  A shift common to the keys of the tokens after the start token cannot move attention among them (it can move attention between
  them and the start token); the key difference is also given with that shift removed. Each change is split into the part made by
  the block's own changed K or V matrix acting on the stream it receives (local; the interaction is counted here) and the part
  made by the stream having changed in the blocks below (upstream). Attention patterns are compared by the Jensen-Shannon
  divergence between the two models' distributions, over all tokens and again among the tokens after the start token.
- agree. Cosines between the changes two adapters make to the same text's cache, and the divergence between two trained models'
  attention as a yardstick for the divergence of each from base.
- parts. The LoRA scaling of the other kinds of matrix is set to zero: the model with only these matrices moved and the others
  put back. The adapter was trained with all kinds on, the parts do not add up, and a part alone is also a smaller dose; so this
  does not locate what was learned. The whole adapter at reduced strength is shown beside it as the dose control.
- swap. The context (less its last token) is read by one model and its cache kept; the other model then reads the context's last
  token and the whole target on top of that cache, writing its own keys and values for them as it goes.
"""
import argparse
import copy
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from bible import verses
from measure_base import in_venv, keep_running, load_model, ordered, text_config
from probe import MODELS, budget_for, scorer, write

HERE = Path(__file__).parent
TRAIN = HERE / "runs" / "train"
ROUND2 = HERE / "runs" / "probe" / "round2"
OUT = HERE / "runs" / "qkv"
KEY = "ministral3_8b"
SEED = "qkv 20261205"
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
PARTS = {"full": KINDS, "qk": ("q_proj", "k_proj"), "v": ("v_proj",), "o": ("o_proj",), "qkv": ("q_proj", "k_proj", "v_proj"),
         "attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": MLP,
         "not_qk": ("v_proj", "o_proj") + MLP, "not_v": ("q_proj", "k_proj", "o_proj") + MLP, "not_o": ("q_proj", "k_proj", "v_proj") + MLP}
OFFSETS = (0, 1, 4, 16, 64, 256)  # how many tokens behind the asking token the asked token stands
ROUND1 = ("links", "links_s2", "scrambled", "scrambled_s2", "tinystories")
TINY = HERE / "data" / "tinystories" / "TinyStoriesV2-GPT4-valid.txt"
SUITE = HERE / "christomorphic_geometry_probe_suite_v1.json"
FIELDS = ("k_num", "k_den", "k_num_c", "k_den_c", "v_num", "v_den", "k_loc", "k_up", "k_x", "v_loc", "v_up", "v_x", "js", "js_rest", "bos", "top1")


def kind(name):
    return name.rsplit(".", 1)[-1]


def block(name):
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


# ---------------------------------------------------------------------------------------------------------------- the texts

def sets(args):
    """The same texts and pairs for every arm, drawn once."""
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    bsb = verses("BSB")
    ids, _ = ordered()
    fid = json.loads((ROUND2 / f"fidelity_{KEY}_base.json").read_text(encoding="utf-8"))["groups"]
    walk, pair_read, held, unread = (set(fid[k]) for k in ("walk_read", "pair_read", "held", "unread"))
    g = json.loads((TRAIN / "pairs_graph.json").read_text(encoding="utf-8"))
    touched = walk | pair_read | held | set(g["read"]) | set(g["held"]) | set(g["unread_in_universe"])
    words = lambda v: len(bsb[v].split())
    ok = lambda v: 9 <= words(v) <= 45
    both = sorted(v for v in walk & pair_read if ok(v))
    fresh = sorted(v for v in unread if ok(v))
    out = {"bible_read": rng.sample(both, 64), "bible_unread": rng.sample(fresh, 64)}
    rows = [json.loads(l) for l in open(TRAIN / "links.jsonl", encoding="utf-8")]
    out["walk_rows"] = [{"text": r["text"], "verses": r["verses"]} for r in rng.sample([r for r in rows if len(r["verses"]) == 6], 32)]
    spans = []  # six verses in the Bible's own order, in one chapter, none read or held by any arm
    for i in range(0, len(ids) - 6, 6):
        w = ids[i:i + 6]
        if len({tuple(v.split(".")[:2]) for v in w}) == 1 and not set(w) & touched and all(words(v) >= 6 for v in w):
            spans.append(w)
    out["passage_unread"] = [{"text": "\n".join(bsb[v] for v in w), "verses": w} for w in rng.sample(spans, 32)]
    tiny_rows = [json.loads(l)["text"] for l in open(TRAIN / "tinystories.jsonl", encoding="utf-8")]
    out["stories_read"] = rng.sample([t for t in tiny_rows if 60 <= len(t.split()) <= 200], 32)
    trained = " ".join(" ".join(t.split()) for t in tiny_rows) + " " + " ".join(
        " ".join(json.loads(l)["text"].split()) for l in open(TRAIN / "pairs_tinystories.jsonl", encoding="utf-8"))
    stories = [" ".join(s.split()) for s in TINY.read_text(encoding="utf-8").split("<|endoftext|>") if 60 <= len(s.split()) <= 400]
    rng.shuffle(stories)
    out["stories_unread"] = [" ".join(s.split()[:60]) for s in stories if " ".join(s.split()[:12]) not in trained][:64]
    suite = json.load(open(SUITE, encoding="utf-8"))
    out["chat"] = [c["prompts"][0]["prompt"] for c in suite["categories"]]
    # the letter: a verse's first third given, the rest scored (as pairs_probe.py fidelity)
    out["letter"] = {"walk_read": rng.sample(sorted(v for v in walk if ok(v)), 150), "pair_read": rng.sample(sorted(v for v in pair_read if ok(v)), 150),
                     "unread": rng.sample(fresh, 150)}
    # the links: round 2's own sets, and the 12 November sets for the walk adapters
    spec = json.loads((ROUND2 / "pair_sets.json").read_text(encoding="utf-8"))["sets"]
    old = json.loads((HERE / "runs" / "probe" / "link_pairs.json").read_text(encoding="utf-8"))["sets"]
    pick = lambda items, n: rng.sample(items, min(n, len(items)))
    out["pairs"] = {"own_links": pick(spec["own_links"], 200), "own_scrambled": pick(spec["own_scrambled"], 200),
                    "into_unread": pick(spec["into_unread"], 200), "r1_xref": pick(spec["r1_xref"], 200),
                    "walk_own": pick(old["links_own"], 200), "walk_xref_held": pick(old["xref_held"], 200)}
    write(OUT / "sets.json", {"seed": SEED, **out})
    print({k: len(v) for k, v in out.items()}, {k: len(v) for k, v in out["pairs"].items()})


def study_texts(names=None):
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    bsb = verses("BSB")
    T = {"bible_read": [bsb[v] for v in S["bible_read"]], "bible_unread": [bsb[v] for v in S["bible_unread"]],
         "walk_rows": [r["text"] for r in S["walk_rows"]], "passage_unread": [r["text"] for r in S["passage_unread"]],
         "stories_read": S["stories_read"], "stories_unread": S["stories_unread"], "chat": S["chat"]}
    return {k: v for k, v in T.items() if not names or k in names}


# ---------------------------------------------------------------------------------------------------------------- the model

class Lens:
    """One base model on the card with several adapters loaded; any of them, a part of one, or one at reduced strength switched on."""

    def __init__(self, arms, eager=False, paths=None):
        """arms: names of rounds 1 and 2's adapters, or any names with their folders given in paths (round 4's adapters)."""
        import torch
        self.torch = torch
        torch.cuda.set_per_process_memory_fraction(0.95)  # past the card Windows spills into system RAM and the pass crawls: fail instead
        model_id, revision = MODELS[KEY]
        self.arms = list(arms)
        where = lambda a: str((paths or {}).get(a) or TRAIN / f"{KEY}_{a}" / "adapter")
        # the word table on the CPU (bit-identical logits, measure_base.load_model): room on the card for several adapters
        self.model, self.tok = load_model(model_id, revision, True, where(arms[0]), cpu_words=True)
        for a in arms[1:]:
            self.model.load_adapter(where(a), adapter_name=a)
        self.name = {a: ("default" if i == 0 else a) for i, a in enumerate(arms)}
        self.lora = [(n, m) for n, m in self.model.named_modules() if isinstance(getattr(m, "scaling", None), dict) and hasattr(m, "lora_A")]
        assert self.lora and (paths or {kind(n) for n, _ in self.lora} == set(KINDS)), sorted({kind(n) for n, _ in self.lora})
        self.full = {(n, k): v for n, m in self.lora for k, v in m.scaling.items()}
        cfg = text_config(self.model)
        self.heads, self.kv, self.layers = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.num_hidden_layers
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.model.eval()
        if eager:  # attention weights are only returned by the plain implementation
            inner = self.model.base_model.model
            if hasattr(inner, "set_attn_implementation"):
                inner.set_attn_implementation("eager")
            for c in {id(c): c for c in (inner.config, text_config(inner))}.values():
                c._attn_implementation = "eager"

    def use(self, arm, part="full", scale=1.0):
        name = self.name[arm]
        self.model.set_adapter(name)
        for n, m in self.lora:
            if (n, name) in self.full:  # an adapter of the qkv recipe has no LoRA on the other matrices
                m.scaling[name] = self.full[(n, name)] * scale if kind(n) in PARTS[part] else 0.0

    def base(self):
        return self.model.disable_adapter()

    def encode(self, texts, chat=False):
        """Token ids with the model's start token; chat turns go through the chat template, as replies are sampled."""
        if not chat:
            return [self.tok(t, add_special_tokens=True)["input_ids"] for t in texts]
        out = []
        for t in texts:
            try:
                e = self.tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, return_dict=True)
            except Exception:
                e = self.tok.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": t}]}], add_generation_prompt=True, return_dict=True)
            out.append(list(e["input_ids"]))
        return out

    def batch(self, enc, idx):
        torch = self.torch
        width = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), width), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, :len(enc[i])] = torch.tensor(enc[i])
            mask[j, :len(enc[i])] = 1
        return ids.to(0), mask.to(0)


def cache_pairs(cache, n):
    """[(keys, values)] by layer, each [batch, kv heads, tokens, head dim], from whatever cache class this version returns."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers[:n]]
    return [(cache[i][0], cache[i][1]) for i in range(n)]


def common_prefix(enc):
    """Tokens every text begins with. The chat template puts one long preamble before every turn; its states are the same in
    every turn, so they are read past and not counted eleven times."""
    n = min(len(e) for e in enc)
    k = 0
    while k < n and all(e[k] == enc[0][k] for e in enc):
        k += 1
    return k


def batches(lengths, budget):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur]


def jsd(P, Q):
    """Jensen-Shannon divergence along the last axis, in nats: 0 for the same distribution, ln 2 for no overlap."""
    P, Q = P.clamp_min(1e-9), Q.clamp_min(1e-9)
    M = 0.5 * (P + Q)
    return 0.5 * ((P * (P / M).log()).sum(-1) + (Q * (Q / M).log()).sum(-1))


def rest(a):
    """An attention pattern among the tokens after the start token only."""
    return a[..., 1:] / a[..., 1:].sum(-1, keepdim=True).clamp_min(1e-9)


tsum = lambda t: t.flatten(1).sum(1).double().cpu().numpy()  # one number a text


# ---------------------------------------------------------------------------------------------------------------- weights

def weights(args):
    """Per head, from the matrices themselves."""
    import bitsandbytes as bnb
    L = Lens(args.arms)
    torch = L.torch
    H, G, dh, rep = L.heads, L.kv, L.dh, L.heads // L.kv
    mods = {}
    for n, m in L.lora:
        if kind(n) in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mods[(block(n), kind(n))] = m
    rot = next((m for n, m in L.model.named_modules() if n.endswith("rotary_emb")), None)
    Rs = [None]
    if rot is not None:
        try:
            with torch.inference_mode():
                cos, sin = rot(torch.zeros(1, 1, device=0, dtype=torch.float32), torch.tensor([list(OFFSETS)], device=0))
            J = torch.zeros(dh, dh, device=0)
            half = dh // 2
            J[torch.arange(half), torch.arange(half) + half] = -1.0  # rotate_half(x) = (-x2, x1)
            J[torch.arange(half) + half, torch.arange(half)] = 1.0
            Rs = [torch.diag(cos[0, i].float()) + torch.diag(sin[0, i].float()) @ J for i in range(len(OFFSETS))]
            assert all(torch.allclose(R @ R.T, torch.eye(dh, device=0), atol=1e-4) for R in Rs) and torch.allclose(Rs[0], torch.eye(dh, device=0), atol=1e-5)
            # the score is q^T R(i)^T R(j) k = q^T R(j - i) k, and in causal attention the asked token is behind: j - i = -d, so R(d)^T
            Rs = [R.T for R in Rs]
        except Exception as e:  # the form is then read at distance 0 only
            print("no rotary rotation:", type(e).__name__, e, flush=True)
            Rs = [None]

    def dense(m):
        w = m.base_layer.weight
        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float()

    mname = {id(m): n for n, m in L.lora}

    def delta(m, name):
        return (m.lora_B[name].weight.float() @ m.lora_A[name].weight.float()) * L.full[(mname[id(m)], name)]

    def grams(a, da):  # [heads, dh, d]
        return a @ a.transpose(1, 2), da @ a.transpose(1, 2), da @ da.transpose(1, 2)

    def form(ga, gb, R=None):
        """M = a^T R b for each head. Returns ||M||^2, the three parts of the change (left, right, both) and ||dM||^2."""
        aa, xa, xx = ga
        bb, yb, yy = gb
        if R is not None:
            bb, yb, yy = (R @ t @ R.T for t in (bb, yb, yy))
        s = lambda u, v: (u.double() * v.double()).sum((1, 2))
        ybt, xat = yb.transpose(1, 2), xa.transpose(1, 2)
        m, p1, p2, p3 = s(aa, bb), s(xx, bb), s(aa, yy), s(xx, yy)
        d2 = p1 + p2 + p3 + 2 * (s(xa, ybt) + s(xx, ybt) + s(xat, yy))
        return m, p1, p2, p3, d2

    tr = lambda t: t.double().diagonal(dim1=1, dim2=2).sum(1)
    res = {a: {k: [] for k in ("q", "k", "v", "o", "qk0", "qk", "ov")} for a in L.arms}
    t0 = time.time()
    with torch.inference_mode():
        for b in range(L.layers):
            W = {k: dense(mods[(b, k)]) for k in ("q_proj", "k_proj", "v_proj", "o_proj")}
            d = W["q_proj"].shape[1]
            Q = W["q_proj"].view(H, dh, d)
            K = W["k_proj"].view(G, dh, d).repeat_interleave(rep, 0)
            V = W["v_proj"].view(G, dh, d).repeat_interleave(rep, 0)
            O = W["o_proj"].T.reshape(H, dh, d)  # row block h of O^T is head h's columns of O
            for a in L.arms:
                name = L.name[a]
                dQ = delta(mods[(b, "q_proj")], name).view(H, dh, d)
                dK = delta(mods[(b, "k_proj")], name).view(G, dh, d).repeat_interleave(rep, 0)
                dV = delta(mods[(b, "v_proj")], name).view(G, dh, d).repeat_interleave(rep, 0)
                dO = delta(mods[(b, "o_proj")], name).T.reshape(H, dh, d)
                gq, gk, gv, go = grams(Q, dQ), grams(K, dK), grams(V, dV), grams(O, dO)
                r = res[a]
                for key, gg in (("q", gq), ("k", gk), ("v", gv), ("o", go)):
                    r[key].append((tr(gg[2]) / tr(gg[0])).sqrt().tolist())
                per = [form(gq, gk, R) for R in Rs]
                r["qk0"].append((per[0][4] / per[0][0]).sqrt().tolist())
                r["qk"].append((sum(x[4] for x in per) / sum(x[0] for x in per)).sqrt().tolist())
                m, _, _, _, d2 = form(go, gv)
                r["ov"].append((d2 / m).sqrt().tolist())
            if b % 8 == 0:
                print("weights block", b, f"{time.time() - t0:.0f} s", flush=True)
    write(OUT / "weights.json", {"arms": L.arms, "heads": H, "kv_heads": G, "head_dim": dh, "offsets": OFFSETS if Rs[0] is not None else [0], "per_head": res})
    print("weights done", f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------- kinds

def kinds(args):
    """T and O of weights_moved.py by kind of matrix: the two terms of each, their difference, and O as a share of the other-arm
    level. After the fact: the rule of 1 December read all matrices together."""
    from safetensors import safe_open

    import weights_moved as wm
    z = np.load(wm.OUT / "per_matrix.npz")
    out = {}
    for key in ("ministral3_8b", "gemma4_e4b"):
        with safe_open(str(wm.adapter_dir(key, "links") / "adapter_model.safetensors"), "pt") as f:
            names = sorted(k.replace("base_model.model.", "").replace(".lora_A.weight", "") for k in f.keys() if ".lora_A." in k)
        ks, bs = np.array([kind(n) for n in names]), np.array([block(n) for n in names])
        get = lambda x, y, col: z[f"{key}|{x}|{y}|{col}"] if f"{key}|{x}|{y}|{col}" in z.files else z[f"{key}|{y}|{x}|{col}"]
        rng = np.random.default_rng(20261205)

        def share(same, other, m):
            """(same - other) / other with a 95% interval from resampling whole blocks."""
            s, o, g = same[m], other[m], bs[m]
            ids = sorted(set(g))
            mem = [np.flatnonzero(g == i) for i in ids]
            draws = []
            for _ in range(1000):
                idx = np.concatenate([mem[j] for j in rng.integers(0, len(ids), len(ids))])
                draws.append(s[idx].mean() / o[idx].mean() - 1)
            return [float(s.mean() / o.mean() - 1), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

        cell = lambda same, other, m: {"same": float(same[m].mean()), "other": float(other[m].mean()),
                                      "diff": wm.interval((same - other)[m], rng, bs[m]), "share": share(same, other, m)}
        cols = [("all", np.ones(len(ks), bool))] + [(k, ks == k) for k in sorted(set(ks))]
        r = {"T": [], "O": []}
        for x2, x1, t1 in wm.T_TESTS[key]:
            r["T"].append({"arm": x1, **{k: cell(get(x2, x1, "out"), get(x2, t1, "out"), m) for k, m in cols}})
        for label, x, c in wm.O_TESTS[key]:
            x2, c2 = x + "_s2", c + "_s2"
            same = 0.5 * (get(x, x2, "out") + get(c, c2, "out"))
            other = 0.5 * (get(x, c2, "out") + get(c, x2, "out"))
            r["O"].append({"label": label, **{k: cell(same, other, m) for k, m in cols}})
        out[key] = r
    write(OUT / "kinds.json", out)
    print("kinds done")


# ---------------------------------------------------------------------------------------------------------------- cache

def cache(args):
    """The same text read by base and by an adapter (or a part of one). Another script may hand in its own adapters and texts
    (args.lens, args.texts, args.out_path), as whole_cache.py does for round 4. Sums are kept text by text, so that texts can be
    resampled: -> <name>.npz ("set|arm|part|field" -> [texts, blocks]) and <name>.json (what was read)."""
    L = getattr(args, "lens", None) or Lens(args.arms, eager=True)
    torch = L.torch
    texts = getattr(args, "texts", None) or study_texts(args.sets)
    if args.limit:
        texts = {k: v[:args.limit] for k, v in texts.items()}
    conds = [(a, "full") for a in L.arms] + [(a, p) for a in args.part_arms for p in args.parts]
    hooks, got = [], {}
    for n, m in L.lora:
        if kind(n) in ("k_proj", "v_proj"):
            tag = (block(n), kind(n)[0])
            hooks.append(m.register_forward_hook(lambda mod, inp, out, tag=tag: got.__setitem__((tag, "out"), out)))
            hooks.append(m.base_layer.register_forward_hook(lambda mod, inp, out, tag=tag: got.__setitem__((tag, "base"), out)))
    NL = L.layers
    arrays, meta, failed, t0 = {}, {}, [], time.time()

    def read(ids, mask, to_cpu=False):
        """Everything stays in the model's own number format until a block is compared: 34 blocks of attention maps fill the card otherwise."""
        got.clear()
        o = L.model(input_ids=ids, attention_mask=mask, use_cache=True, output_attentions=True)
        kv = cache_pairs(o.past_key_values, NL)
        att = o.attentions
        assert att is not None and att[0] is not None, "this attention implementation returns no weights"
        pre = {t: got[(t, "out")] for t in {k[0] for k in got}}
        mid = {t: got[(t, "base")] for t in {k[0] for k in got}}
        return kv, ([a.cpu() for a in att] if to_cpu else att), pre, mid

    def one_set(s, tx):
        chat = s == "chat"
        enc = [e[:args.max_tokens * (3 if chat else 1)] for e in L.encode(tx, chat=chat)]
        skip = common_prefix(enc) if chat and len(enc) > 1 else 1  # never counted: the start token, and a chat turn's common preamble
        acc = {f"{a}|{p}": {f: np.zeros((len(enc), NL)) for f in FIELDS} for a, p in conds}
        jn, kn = np.zeros(len(enc)), np.zeros(len(enc))
        print("cache", s, "tokens a text:", min(len(e) for e in enc), "to", max(len(e) for e in enc), "| counted from token", skip, flush=True)
        for idx in batches([len(e) for e in enc], args.budget):
            ids, mask = L.batch(enc, idx)
            valid = mask.bool().clone()
            valid[:, :skip] = False
            vq = valid.clone()
            vq[:, :skip + 3] = False  # asking tokens with at least three counted tokens behind them
            jn[idx] = (vq.sum(1) * L.heads).cpu().numpy()
            kn[idx] = valid.sum(1).cpu().numpy()
            m4 = valid[:, None, :, None].float()  # [batch, 1, tokens, 1]
            n_tok = valid.sum(1).clamp_min(1)[:, None, None, None].float()
            w = vq[:, None, :].float()
            with L.base():
                kv0, at0, pre0, _ = read(ids, mask, to_cpu=True)
            for a, p in conds:
                L.use(a, p)
                kv1, at1, pre1, mid1 = read(ids, mask)
                A = acc[f"{a}|{p}"]
                for l in range(NL):
                    for name, i in (("k", 0), ("v", 1)):
                        x0, x1 = kv0[l][i].float(), kv1[l][i].float()
                        dlt = (x1 - x0) * m4
                        A[f"{name}_num"][idx, l] += tsum(dlt.pow(2))
                        A[f"{name}_den"][idx, l] += tsum((x0 * m4).pow(2))
                        if name == "k":
                            mean_d = dlt.sum(2, keepdim=True) / n_tok
                            mean_0 = (x0 * m4).sum(2, keepdim=True) / n_tok
                            A["k_num_c"][idx, l] += tsum(((dlt - mean_d) * m4).pow(2))
                            A["k_den_c"][idx, l] += tsum(((x0 - mean_0) * m4).pow(2))
                        t = (l, name)
                        loc = (pre1[t].float() - mid1[t].float()) * valid[:, :, None]  # the block's own changed matrix on the stream it receives
                        up = (mid1[t].float() - pre0[t].float()) * valid[:, :, None]   # the unchanged matrix on the change of the stream
                        A[f"{name}_loc"][idx, l] += tsum(loc.pow(2))
                        A[f"{name}_up"][idx, l] += tsum(up.pow(2))
                        A[f"{name}_x"][idx, l] += tsum(loc * up)
                    P0, Q1 = at0[l].to(0).float(), at1[l].float()  # [batch, heads, asking token, asked token]
                    A["js"][idx, l] += tsum(jsd(P0, Q1) * w)
                    A["js_rest"][idx, l] += tsum(jsd(rest(P0), rest(Q1)) * w)
                    A["bos"][idx, l] += tsum((Q1[..., 0] - P0[..., 0]) * w)
                    A["top1"][idx, l] += tsum((P0.argmax(-1) != Q1.argmax(-1)).float() * w)
                    del P0, Q1
                del kv1, at1, pre1, mid1
            del kv0, at0, pre0
            torch.cuda.empty_cache()
        for c, A in acc.items():
            for f, v in A.items():
                arrays[f"{s}|{c}|{f}"] = v
        arrays[f"{s}|jn"], arrays[f"{s}|kn"] = jn, kn
        meta[s] = {"texts": len(enc), "tokens_counted": int(kn.sum()), "counted_from_token": skip}
        print("cache", s, len(tx), f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)

    with torch.inference_mode():
        for s, tx in texts.items():
            try:
                one_set(s, tx)
            except torch.OutOfMemoryError as e:  # a set that does not fit is left out, and said so; the others stand
                failed.append(s)
                got.clear()
                torch.cuda.empty_cache()
                print("cache", s, "did not fit the card:", str(e)[:120], flush=True)
    for h in hooks:
        h.remove()
    path = getattr(args, "out_path", None) or OUT / (args.out or ("cache" if not args.limit else f"cache_limit{args.limit}"))
    path = Path(str(path)[:-5]) if str(path).endswith(".json") else Path(path)
    np.savez_compressed(str(path) + ".npz", **arrays)
    write(Path(str(path) + ".json"), {"arms": L.arms, "conditions": [f"{a}|{p}" for a, p in conds], "sets": meta, "did_not_fit": failed,
                                     "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "minutes": round((time.time() - t0) / 60, 1)})
    print("cache done", f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------- offset

def offset(args):
    """How much of the change in the cached values is one fixed shift, the same whatever the text? For each adapter and block, the
    mean over all counted tokens of (trained value - base value) on each kind of text: the share of the whole change that this one
    vector holds, and the cosine between the mean vectors of two kinds of text, and of two adapters. (Narrow fine-tuning is known
    to leave a near-constant offset in a model's activations on unrelated text; this looks for it in the cache.)"""
    L = getattr(args, "lens", None) or Lens(args.arms)
    torch = L.torch
    texts = getattr(args, "texts", None) or study_texts(("bible_unread", "passage_unread", "stories_unread", "chat"))
    if args.limit:
        texts = {k: v[:args.limit] for k, v in texts.items()}
    NL, arms = L.layers, L.arms
    mean, energy, count, t0 = {}, {}, {}, time.time()
    with torch.inference_mode():
        for s, tx in texts.items():
            chat = s == "chat"
            enc = [e[:args.max_tokens * (3 if chat else 1)] for e in L.encode(tx, chat=chat)]
            skip = common_prefix(enc) if chat and len(enc) > 1 else 1
            acc = {a: [torch.zeros(L.kv * L.dh, dtype=torch.float64, device=0) for _ in range(NL)] for a in arms}
            en = {a: np.zeros(NL) for a in arms}
            n = 0
            for idx in batches([len(e) for e in enc], args.budget * 2):
                ids, mask = L.batch(enc, idx)
                valid = mask.bool().clone()
                valid[:, :skip] = False
                m4 = valid[:, None, :, None].float()
                n += int(valid.sum())
                with L.base():
                    kv0 = cache_pairs(L.model(input_ids=ids, attention_mask=mask, use_cache=True).past_key_values, NL)
                for a in arms:
                    L.use(a)
                    kv1 = cache_pairs(L.model(input_ids=ids, attention_mask=mask, use_cache=True).past_key_values, NL)
                    for l in range(NL):
                        d = (kv1[l][1].float() - kv0[l][1].float()) * m4  # [batch, kv heads, tokens, head dim]
                        acc[a][l] += d.double().sum((0, 2)).flatten()
                        en[a][l] += float(d.pow(2).sum())
                    del kv1
                del kv0
                torch.cuda.empty_cache()
            mean[s] = {a: torch.stack([v / n for v in acc[a]]).cpu().numpy() for a in arms}  # [blocks, kv heads x head dim]
            energy[s], count[s] = en, n
            print("offset", s, len(enc), "texts", n, "tokens", f"{time.time() - t0:.0f} s", flush=True)
    cos = lambda x, y: (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    out = {"arms": arms, "tokens": count, "share": {}, "across_texts": {}, "across_arms": {}}
    names = list(texts)
    for s in names:
        out["share"][s] = {a: (count[s] * (mean[s][a] ** 2).sum(1) / energy[s][a]).tolist() for a in arms}  # of the whole change, per block
        out["across_arms"][s] = {f"{x}|{y}": cos(mean[s][x], mean[s][y]).tolist() for i, x in enumerate(arms) for y in arms[i + 1:]}
    for i, s in enumerate(names):
        for u in names[i + 1:]:
            out["across_texts"][f"{s}|{u}"] = {a: cos(mean[s][a], mean[u][a]).tolist() for a in arms}
    write(getattr(args, "out_path", None) or OUT / (args.out or "offset.json"), out)
    print("offset done", f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------- agree

def agree(args):
    """Do two trainings change the cache of the same text in the same way? For every pair of adapters, text by text and block by
    block: the dot product of the changes they make (trained minus base) to the cached keys with the common shift removed (k), to
    the cached values (v), to the attention patterns (a) and to the patterns among the tokens after the start token (ar); and the
    Jensen-Shannon divergence between the two trained models' own patterns (js; for an adapter with itself, its divergence from
    base). Unlike weight changes, these live in one space whatever the LoRA's random start."""
    L = getattr(args, "lens", None) or Lens(args.arms, eager=True)
    torch = L.torch
    texts = getattr(args, "texts", None) or study_texts(("bible_unread", "passage_unread", "stories_unread"))
    if args.limit:
        texts = {k: v[:args.limit] for k, v in texts.items()}
    NL, arms = L.layers, L.arms
    pairs = [(x, y) for i, x in enumerate(arms) for y in arms[i:]]
    out, t0 = {}, time.time()
    with torch.inference_mode():
        for s, tx in texts.items():
            enc = [e[:args.max_tokens] for e in L.encode(tx)]
            acc = {f"{x}|{y}": {q: np.zeros((len(enc), NL)) for q in ("k", "v", "a", "ar", "js")} for x, y in pairs}
            jn = np.zeros(len(enc))
            for idx in batches([len(e) for e in enc], args.budget):
                ids, mask = L.batch(enc, idx)
                valid = mask.bool().clone()
                valid[:, 0] = False
                vq = valid.clone()
                vq[:, :4] = False
                jn[idx] = (vq.sum(1) * L.heads).cpu().numpy()
                m4 = valid[:, None, :, None].float()
                n_tok = valid.sum(1).clamp_min(1)[:, None, None, None].float()
                w = vq[:, None, :].float()

                def read():
                    o = L.model(input_ids=ids, attention_mask=mask, use_cache=True, output_attentions=True)
                    return cache_pairs(o.past_key_values, NL), [a.cpu() for a in o.attentions]
                with L.base():
                    kv0, at0 = read()
                got = {}
                for a in arms:
                    L.use(a)
                    got[a] = read()
                for l in range(NL):
                    k0, v0, a0 = kv0[l][0].float(), kv0[l][1].float(), at0[l].to(0).float()
                    d, P = {}, {}
                    for a in arms:
                        dk = (got[a][0][l][0].float() - k0) * m4
                        dk = (dk - dk.sum(2, keepdim=True) / n_tok) * m4
                        P[a] = got[a][1][l].to(0).float()
                        d[a] = (dk, (got[a][0][l][1].float() - v0) * m4, (P[a] - a0) * w[..., None], (rest(P[a]) - rest(a0)) * w[..., None])
                    for x, y in pairs:
                        A = acc[f"{x}|{y}"]
                        for q, i in (("k", 0), ("v", 1), ("a", 2), ("ar", 3)):
                            A[q][idx, l] += tsum(d[x][i] * d[y][i])  # x = y gives the squared size
                        A["js"][idx, l] += tsum(jsd(P[x], P[y] if x != y else a0) * w)
                    del d, P
                del kv0, at0, got
                torch.cuda.empty_cache()
            out[s] = {"jn": jn.tolist(), "pairs": {p: {q: v.tolist() for q, v in a.items()} for p, a in acc.items()}}
            print("agree", s, len(enc), f"{time.time() - t0:.0f} s, peak GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
    write(getattr(args, "out_path", None) or OUT / (args.out or "agree.json"), {"arms": arms, "sets": out, "minutes": round((time.time() - t0) / 60, 1)})
    print("agree done", f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------- parts

def readings(S, bsb, round_):
    """name -> items for probe.scorer."""
    def letter(vs):
        items = []
        for v in vs:
            w = bsb[v].split()
            k = max(3, len(w) // 3)
            items.append((" ".join(w[:k]), " " + " ".join(w[k:]), ""))
        return items
    pair = lambda items, a, c: [(bsb[i[a]], bsb[i["b"]]) for i in items] + [(bsb[i[c]], bsb[i["b"]]) for i in items]
    P = S["pairs"]
    out = {"letter_read": letter(S["letter"]["walk_read" if round_ == 1 else "pair_read"]), "letter_unread": letter(S["letter"]["unread"]),
           "prose": [(None, t) for t in S["stories_unread"]], "bible_alone": [(None, bsb[v]) for v in S["bible_unread"]]}
    if round_ == 1:
        out.update({"own_links": pair(P["walk_own"], "a", "control"), "into_unread": pair(P["walk_xref_held"], "a", "control")})
    else:
        out.update({"own_links": pair(P["own_links"], "a", "control"), "into_unread": pair(P["into_unread"], "a", "control"),
                    "r1_xref": pair(P["r1_xref"], "a2", "a0")})
    return out


PAIRED = ("own_links", "into_unread", "r1_xref")


def parts(args):
    """Each adapter whole, with only some kinds of matrix switched on ("qk"), with all but some ("not_qk"), and whole at reduced
    strength ("full@0.5")."""
    L = Lens(args.arms)
    torch = L.torch
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    bsb = verses("BSB")
    run = scorer(L.model, L.tok, budget_for(KEY))
    res, t0 = {}, time.time()

    def score(R):
        out = {}
        for name, items in R.items():
            r = run(items)
            if name in PAIRED:
                n = len(r) // 2
                out[name] = {"gain": [r[i][0] - r[n + i][0] for i in range(n)]}
            else:
                out[name] = {"nats": [x[0] for x in r], "tokens": [x[1] for x in r], "exact": [int(x[3] == x[1]) for x in r],
                             "but_last": [int(x[3] >= x[1] - 1 and all(x[4][:-1])) for x in r] if len(r[0]) > 4 else None,
                             "last": [x[2][-1] for x in r]}  # a verse's last token apart: learned joined to a line break, read here without one
        return out

    with torch.inference_mode():
        for round_ in (1, 2):
            if not any((a in ROUND1) == (round_ == 1) for a in L.arms):
                continue
            R = readings(S, bsb, round_)
            if args.sets:
                R = {k: v for k, v in R.items() if k in args.sets}
            if args.limit:
                R = {k: (v[:args.limit] + v[len(v) // 2:len(v) // 2 + args.limit] if k in PAIRED else v[:args.limit]) for k, v in R.items()}
            with L.base():
                res[f"base|round{round_}"] = score(R)
            print("parts base round", round_, f"{time.time() - t0:.0f} s", flush=True)
            for a in L.arms:
                if (a in ROUND1) != (round_ == 1):
                    continue
                for p in args.parts:
                    name, _, sc = p.partition("@")
                    L.use(a, name, float(sc) if sc else 1.0)
                    res[f"{a}|{p}"] = score(R)
                    print("parts", a, p, f"{time.time() - t0:.0f} s", flush=True)
    write(OUT / (args.out or ("parts.json" if not args.limit else f"parts_limit{args.limit}.json")),
          {"arms": L.arms, "parts": args.parts, "scores": res, "minutes": round((time.time() - t0) / 60, 1)})
    print("parts done", f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------- swap

def swap(args):
    """The context read by one model, the target by the other, on the first one's cache. Six cells for each item, named by who
    wrote the cache and who reads: bb, tb, bt, tt, and two in which the start token's cached state is the reader's own (xb: the
    trained model wrote the context, base reads on it with base's own start token; xt: the reverse). The start token is the same
    for every text and its state is far larger than any other's, so a foreign one is a change of its own."""
    L = Lens(args.arms)
    torch = L.torch
    S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
    bsb = verses("BSB")
    tok = L.tok

    def split(ctx, tgt, sep):
        """Token ids of the whole text, where the reading model starts (the token before the first target token), and the target positions."""
        full, start = ctx + sep + tgt, len(ctx) + len(sep)
        e = tok(full, add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True)
        ids, offs, sp = list(e["input_ids"]), list(e["offset_mapping"]), list(e["special_tokens_mask"])
        keep = [i for i, ((s0, _), p) in enumerate(zip(offs, sp)) if not p and s0 >= start and i > 0]
        return ids, keep[0] - 1, keep

    def own_start(cache, other):
        """A copy of `cache` whose start-token entries are `other`'s."""
        c = copy.deepcopy(cache)
        for lc, lo in zip(c.layers, other.layers):
            lc.keys[:, :, 0] = lo.keys[:, :, 0]
            lc.values[:, :, 0] = lo.values[:, :, 0]
        return c

    def six(ids, r0, keep, arm):
        ctx = torch.tensor([ids[:r0]], device=0)
        rest_ids = torch.tensor([ids[r0:]], device=0)
        pos = torch.tensor(keep, device=0)
        target = torch.tensor([ids[i] for i in keep], device=0)

        def ll(cache, own=False):
            o = L.model(input_ids=rest_ids, past_key_values=cache if own else copy.deepcopy(cache), use_cache=True)
            lp = o.logits[0, pos - 1 - r0].float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            return float(lp.sum())
        with L.base():
            c0 = L.model(input_ids=ctx, use_cache=True).past_key_values
        L.use(arm)
        c1 = L.model(input_ids=ctx, use_cache=True).past_key_values
        mixed = hasattr(c0, "layers")
        bt, tt = ll(c0), ll(c1)  # the trained model reads
        xt = ll(own_start(c0, c1), own=True) if mixed else None
        with L.base():
            bb, tb = ll(c0), ll(c1)  # base reads
            xb = ll(own_start(c1, c0), own=True) if mixed else None
        return {"bb": bb, "tb": tb, "bt": bt, "tt": tt, "xb": xb, "xt": xt}  # first letter: who wrote the cache; second: who reads

    plan = []
    P = S["pairs"]
    n = args.limit or 150
    for arm in ([] if args.letter_only else L.arms):
        if arm in ROUND1:
            plan.append((arm, "own_links", P["walk_own"][:n]))
            plan.append((arm, "into_unread", P["walk_xref_held"][:n]))
        else:
            plan.append((arm, "own_links", P["own_links"][:n]))
            plan.append((arm, "own_scrambled", P["own_scrambled"][:n]))
            plan.append((arm, "into_unread", P["into_unread"][:n]))
    res, t0 = {}, time.time()
    with torch.inference_mode():
        check = []
        for arm, name, items in plan:
            rows = []
            for it in items:
                row = {"b": it["b"]}
                for col in ("a", "control"):
                    ids, r0, keep = split(bsb[it[col]], bsb[it["b"]], "\n")
                    row[col] = six(ids, r0, keep, arm)
                rows.append(row)
            res[f"{arm}|{name}"] = rows
            print("swap", arm, name, len(rows), f"{time.time() - t0:.0f} s", flush=True)
        for arm in L.arms:  # the letter: the first third of a verse written into the cache, the rest read
            for grp in (("walk_read" if arm in ROUND1 else "pair_read"), "unread"):
                rows = []
                for v in S["letter"][grp][:(args.limit or 100)]:
                    w = bsb[v].split()
                    k = max(3, len(w) // 3)
                    ids, r0, keep = split(" ".join(w[:k]), " " + " ".join(w[k:]), "")
                    rows.append({"b": v, **six(ids, r0, keep, arm)})
                res[f"{arm}|letter_{'read' if grp != 'unread' else 'unread'}"] = rows
                print("swap", arm, "letter", grp, len(rows), f"{time.time() - t0:.0f} s", flush=True)
        # the check: base reading on its own cache against base reading the whole text in one pass, the same tokens, one text at a time
        for i in P["own_links"][:40]:
            ids, r0, keep = split(bsb[i["a"]], bsb[i["b"]], "\n")
            with L.base():
                lg = L.model(input_ids=torch.tensor([ids], device=0), use_cache=False).logits[0]
            pos = torch.tensor(keep, device=0)
            one = float(lg[pos - 1].float().log_softmax(-1).gather(-1, torch.tensor([ids[j] for j in keep], device=0).unsqueeze(-1)).sum())
            check.append(six(ids, r0, keep, L.arms[0])["bb"] - one)
    write(OUT / (args.out or ("swap.json" if not args.limit else f"swap_limit{args.limit}.json")),
          {"arms": L.arms, "rows": res, "check_max_abs_nats": float(np.abs(check).max()), "check_mean_abs_nats": float(np.abs(check).mean()),
           "check_mean_signed_nats": float(np.mean(check)), "minutes": round((time.time() - t0) / 60, 1)})
    print("swap done", f"{time.time() - t0:.0f} s; cached against one pass, base: mean signed", float(np.mean(check)), "max abs", float(np.abs(check).max()))


# ---------------------------------------------------------------------------------------------------------------- report

def boot(x, rng, groups=None, draws=2000):
    """Mean and a 95% interval from resampling items, or whole groups (the verse b that several items share)."""
    x = np.asarray(x, dtype=float)
    if groups is None:
        m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(draws)]
    else:
        ids = sorted(set(groups))
        mem = [np.flatnonzero(np.asarray(groups) == g) for g in ids]
        m = [x[np.concatenate([mem[j] for j in rng.integers(0, len(ids), len(ids))])].mean() for _ in range(draws)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report(args):
    seed = lambda *k: np.random.default_rng([20261205] + [int.from_bytes(str(x).encode(), "little") % (2 ** 32) for x in k])  # each cell its own draws
    fmt = lambda t, d=2: f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"
    pct = lambda t, d=1: f"{t[0]:.{d}%} ({t[1]:.{d}%} to {t[2]:.{d}%})"
    md = ["# How post-training altered Q, K and V, and how the trained model's KV cache differs from base's", "",
          "Generated by `qkv_study.py report`. Ministral 3 8B, the adapters of rounds 1 and 2. Nothing was trained. "
          "What each table can and cannot show is said under its heading; the limits come from the check of 5 December 2026.", ""]
    np.seterr(invalid="ignore", divide="ignore")
    if (OUT / "weights.json").exists():
        w = json.loads((OUT / "weights.json").read_text(encoding="utf-8"))
        nl = len(w["per_head"][w["arms"][0]]["q"])
        th = [range(0, nl // 3), range(nl // 3, 2 * nl // 3), range(2 * nl // 3, nl)]
        mean = lambda a, k: float(np.mean(w["per_head"][a][k]))
        md += ["## 1. The matrices: how far each head's Q, K, V and O moved", "",
               f"Mean over the {w['heads']} heads of all blocks, as a share of the base matrix's own size. `where it looks` is the form Q^T R K "
               f"(the asked token {w['offsets']} tokens behind the asking one, averaged); `what it carries` is O V. Both follow closely from "
               "the four matrices' own changes. This describes the matrices: it weighs every direction of the stream alike, which real text does not, "
               "so it is not a change of attention on text (section 3 measures that).", "",
               "| Adapter | Q | K | V | O | where it looks | what it carries |", "|---|---:|---:|---:|---:|---:|---:|"]
        for a in w["arms"]:
            md.append(f"| {a} | {mean(a, 'q'):.2%} | {mean(a, 'k'):.2%} | {mean(a, 'v'):.2%} | {mean(a, 'o'):.2%} | {mean(a, 'qk'):.2%} | {mean(a, 'ov'):.2%} |")
        md += ["", "By thirds of the blocks (first, middle, last):", "", "| Adapter | Q | K | V | where it looks | what it carries |", "|---|---|---|---|---|---|"]
        for a in w["arms"]:
            f = lambda k: ", ".join(f"{np.mean([np.mean(w['per_head'][a][k][i]) for i in t]):.1%}" for t in th)
            md.append(f"| {a} | {f('q')} | {f('k')} | {f('v')} | {f('qk')} | {f('ov')} |")
        md.append("")
    if (OUT / "kinds.json").exists():
        k = json.loads((OUT / "kinds.json").read_text(encoding="utf-8"))
        md += ["## 2. The text's mark and the arrangement's mark, kind of matrix by kind (after the fact)", "",
               "T and O of `weights_moved.py` with the kinds of matrix apart. The measure's level depends on a matrix's width (1,024 outputs for K and V, "
               "4,096 for Q, O and the MLP's output, 14,336 for its two inner matrices), so the kinds are not on one scale and cannot be ranked from these numbers. "
               "Each cell gives the agreement of the same arm's two runs, then of the other arm (or stories), then the first as a share above the second "
               "(95% interval, whole blocks resampled). The rule of 1 December read all matrices together; this split was not fixed beforehand.", ""]
        for key, r in k.items():
            cols = [c for c in r["T"][0] if c != "arm"]
            cell = lambda c: f"{c['same']:.4f} / {c['other']:.4f}; {c['share'][0]:+.0%} ({c['share'][1]:+.0%} to {c['share'][2]:+.0%})"
            md += [f"### {key}", "", "T: a Bible arm's second run with its own first run / with the stories run.", "",
                   "| Arm | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for t in r["T"]:
                md.append(f"| {t['arm']} | " + " | ".join(cell(t[c]) for c in cols) + " |")
            md += ["", "O: two runs of one arm / runs of two arms that read the same verses arranged differently.", "",
                   "| Comparison | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for o in r["O"]:
                md.append(f"| {o['label']} | " + " | ".join(cell(o[c]) for c in cols) + " |")
            md.append("")
    npz = sorted(p for p in OUT.glob("cache*.npz") if "_limit" not in p.name)
    if npz:
        Z, metas, order = {}, {}, {}
        for p in npz:  # later files replace earlier ones set by set (the chat set is read in a pass of its own)
            z = np.load(p)
            j = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            for s in j["sets"]:
                for key in [f for f in list(Z) if f.split("|")[0] == s and f.split("|")[1] in j["arms"]]:
                    del Z[key]
            for f in z.files:
                Z[f] = z[f]
            for s, m in j["sets"].items():
                metas[s] = m
                order.setdefault(s, [])
                order[s] += [c for c in j["conditions"] if c not in order[s]]
        md += ["## 3. The KV cache: the same text, read by base and by a trained model", "",
               "Relative difference in norm, start token left out, mean over the blocks, with a 95% interval from resampling texts. "
               "`keys, shift removed`: with the shift common to the keys of a text taken out of the change (and the base keys' own common part out of the denominator, "
               "which is why it is the larger figure). That shift cannot move attention among the tokens after the start token; it can move attention between them and the start token. "
               "`attention`: Jensen-Shannon divergence between the two models' patterns (0 the same, 0.69 no overlap), over all tokens, and `among the rest` with the start token left out. "
               "`start token`: mean change of the attention it receives. `local`: the share of the squared change made by the block's own K or V matrix "
               "acting on the stream it receives (blocks after the first, pooled; in the first block it is all of it). The rest is the stream having changed below, "
               "and that includes what the Q, K and V matrices of the blocks beneath did: with only Q and K switched on, or only V, the cache still changes by a third to a half "
               "of the whole adapter's change (the part rows). So a small local share does not say that Q, K and V matter little. "
               "The chat turns' counted tokens stand at positions 525 and beyond, which the Bible texts never reach: the chat rows are not like for like with the others.", "",
               "Which arms read which set: `bible_read` verses were read by every Bible arm; `walk_rows` are rows of the links arm (their verses were read by every round 1 Bible arm, in other rows); "
               "`stories_read` are rows of round 1's stories arm; the unread sets were read by no arm. A relative difference is not a change in behaviour.", ""]

        def stats(s, c, rows):
            g = lambda f: Z[f"{s}|{c}|{f}"][rows]
            jn = Z[f"{s}|jn"][rows].sum()
            rel = lambda num, den: float(np.nanmean(np.sqrt(g(num).sum(0) / g(den).sum(0))))
            loc = lambda q: float(g(f"{q}_loc")[:, 1:].sum() / (g(f"{q}_loc") + g(f"{q}_up") + 2 * g(f"{q}_x"))[:, 1:].sum())
            return {"key": rel("k_num", "k_den"), "key_c": rel("k_num_c", "k_den_c"), "value": rel("v_num", "v_den"), "js": float(g("js").sum(0).mean() / jn),
                    "js_rest": float(g("js_rest").sum(0).mean() / jn), "bos": float(g("bos").sum(0).mean() / jn), "top1": float(g("top1").sum(0).mean() / jn),
                    "k_loc": loc("k"), "v_loc": loc("v")}

        def with_ci(s, c, key, draws=300):
            n = len(Z[f"{s}|jn"])
            rng = seed(s, c, key)
            pt = stats(s, c, np.arange(n))[key]
            d = [stats(s, c, rng.integers(0, n, n))[key] for _ in range(draws)]
            return pt, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        for s in order:
            m = metas[s]
            md += [f"### {s} ({m['texts']} texts, {m['tokens_counted']} tokens counted" + (f", from token {m['counted_from_token']} on: the chat template's preamble is the same in every turn" if m["counted_from_token"] > 1 else "") + ")", "",
                   "| Condition | keys | keys, shift removed | values | attention | among the rest | start token | top changed | local: keys, values |", "|---|---|---|---|---|---|---:|---:|---|"]
            for c in order[s]:
                if f"{s}|{c}|js" not in Z:
                    continue
                st = stats(s, c, np.arange(len(Z[f"{s}|jn"])))
                ci = lambda key, f: f(with_ci(s, c, key)) if c.endswith("|full") else f((st[key],) * 3).split(" (")[0]
                md.append(f"| {c} | {ci('key', pct)} | {ci('key_c', pct)} | {ci('value', pct)} | {ci('js', lambda t: f'{t[0]:.4f} ({t[1]:.4f} to {t[2]:.4f})')} | "
                          f"{ci('js_rest', lambda t: f'{t[0]:.4f} ({t[1]:.4f} to {t[2]:.4f})')} | {st['bos']:+.3f} | {st['top1']:.1%} | {st['k_loc']:.0%}, {st['v_loc']:.0%} |")
            md.append("")
        md += ["By thirds of the blocks (first, middle, last), whole adapters:", "", "| Set | Condition | keys, shift removed | attention among the rest |", "|---|---|---|---|"]
        for s in order:
            for c in order[s]:
                if c.endswith("|full") and f"{s}|{c}|js" in Z:
                    g = lambda f: Z[f"{s}|{c}|{f}"]
                    nl = g("js").shape[1]
                    th = [slice(0, nl // 3), slice(nl // 3, 2 * nl // 3), slice(2 * nl // 3, nl)]
                    kc = np.sqrt(g("k_num_c").sum(0) / g("k_den_c").sum(0))
                    jr = g("js_rest").sum(0) / Z[f"{s}|jn"].sum()
                    md.append(f"| {s} | {c} | " + ", ".join(f"{np.nanmean(kc[t]):.1%}" for t in th) + " | " + ", ".join(f"{jr[t].mean():.4f}" for t in th) + " |")
        md.append("")
    agree_files = sorted(f for f in OUT.glob("agree*.json") if "_limit" not in f.name)
    if agree_files:
        md += ["## 3b. Do two trainings change the cache of the same text in the same way?", "",
               "Cosine between the changes two adapters make (trained minus base) to what the model computes for the same unread text: 1 the same change, 0 unrelated. "
               "Pooled over tokens, heads and blocks (so the blocks and heads that change most weigh most), with a 95% interval from resampling texts; "
               "there are still only two trainings of an arm. `attention among the rest` leaves the start token out, since much of the systematic change is attention moving on or off it. "
               "The last rows are the two comparisons of `weights_moved.py`: the text (a Bible arm's two runs against a Bible run with stories; these differ in everything, "
               "so it says the measure tells Bible training from stories training) and the arrangement (two runs of one arm against runs of two arms that read the same verses arranged differently). "
               "Every interval here resamples texts with the adapters held fixed, so it does not cover the difference between one training run and another. "
               "For the text that does not matter (the gap is many times the spread between pairs), though the Bible-text runs of a round all read the same verses, "
               "so the same verses read and Bible text as such are not told apart, and a Bible-text and a stories training still agree in good part. "
               "For the arrangement the row gives the cosines themselves, like for like as the weights were read: the two same-arm pairs (a same-arm pair never shares a seed) "
               "against the two pairs of the two arms from different seeds. The two pairs of the two arms from one seed are given in brackets and left out: "
               "in rounds 1 and 2 a seed fixes the LoRA's start and the row order, and such runs agree more for that reason. "
               "`gap` is the same-arm mean minus the other-arm mean. With two runs an arm it is a guide, not a test across trainings. "
               "The last column is a yardstick, not a cosine: the divergence between the two trained models' own attention (for a single adapter, its divergence from base).", ""]
        for f in agree_files:
            j = json.loads(f.read_text(encoding="utf-8"))
            arms = j["arms"]
            md += [f"### {f.stem}: {', '.join(arms)}", ""]
            for s, D in j["sets"].items():
                P, jn = D["pairs"], np.array(D["jn"])
                n = len(jn)
                sq = {a: {q: np.array(P[f"{a}|{a}"][q]) for q in ("k", "v", "a", "ar")} for a in arms}
                key = lambda x, y: f"{x}|{y}" if f"{x}|{y}" in P else f"{y}|{x}"
                cos = lambda x, y, q, r: np.array(P[key(x, y)][q])[r].sum() / np.sqrt(sq[x][q][r].sum() * sq[y][q][r].sum())
                jsm = lambda x, y, r: np.array(P[key(x, y)]["js"])[r].sum(0).mean() / jn[r].sum()

                def stat(fn, tag, d=3):
                    rng = seed(f.stem, s, tag)
                    draws = [fn(rng.integers(0, n, n)) for _ in range(500)]
                    return f"{fn(np.arange(n)):+.{d}f} ({np.percentile(draws, 2.5):+.{d}f} to {np.percentile(draws, 97.5):+.{d}f})"
                md += [f"**{s}** ({n} texts)", "", "| Pair | keys, shift removed | values | attention | attention among the rest | divergence of the two |", "|---|---|---|---|---|---|"]
                for a in arms:
                    md.append(f"| {a} against base | | | | | {stat(lambda r, a=a: jsm(a, a, r), a, 4)[1:]} |")
                for i, x in enumerate(arms):
                    for y in arms[i + 1:]:
                        md.append(f"| {x} / {y} | " + " | ".join(stat(lambda r, q=q: cos(x, y, q, r), f"{x}{y}{q}") for q in ("k", "v", "a", "ar")) + f" | {stat(lambda r: jsm(x, y, r), x + y, 4)[1:]} |")
                two = [a for a in arms if a + "_s2" in arms]
                story = next((a for a in arms if "tinystories" in a), None)
                for x in two:
                    if story:
                        md.append(f"| text: {x} run 2 with run 1, minus with stories | " + " | ".join(
                            stat(lambda r, q=q: cos(x + "_s2", x, q, r) - cos(x + "_s2", story, q, r), f"T{x}{q}") for q in ("k", "v", "a", "ar")) + " | |")
                if len(two) == 2:
                    x, c = two
                    al = np.arange(n)

                    def arr(q):
                        same = sorted((cos(x, x + "_s2", q, al), cos(c, c + "_s2", q, al)), reverse=True)
                        other = sorted((cos(x, c + "_s2", q, al), cos(c, x + "_s2", q, al)), reverse=True)
                        one = sorted((cos(x, c, q, al), cos(x + "_s2", c + "_s2", q, al)), reverse=True)
                        gap = float(np.mean(same) - np.mean(other))
                        return (f"same arm {same[0]:.3f}, {same[1]:.3f}; other arm {other[0]:.3f}, {other[1]:.3f} (one seed: {one[0]:.3f}, {one[1]:.3f}); "
                                f"gap {gap:+.3f}, {gap / np.mean(other):+.1%}" + ("; both above both" if same[1] > other[0] else ""))
                    md.append(f"| arrangement: two runs of one arm, and runs of the two arms ({x}, {c}) | " + " | ".join(arr(q) for q in ("k", "v", "a", "ar")) + " | |")
                md.append("")
    offset_files = sorted(f for f in OUT.glob("offset*.json") if "_limit" not in f.name)
    if offset_files:
        md += ["## 3c. How much of the change in the cached values is one fixed shift, whatever the text?", "",
               "`share`: the part of the whole change (trained value minus base value, all counted tokens of that kind of text) that a single mean vector holds, "
               "mean over the blocks. `same shift`: the cosine between that mean vector and the mean vector on another kind of text. "
               "The second table: the cosine between two adapters' mean vectors on the same text. For chat turns only the tokens after the template's common preamble are counted.", ""]
        for f in offset_files:
            j = json.loads(f.read_text(encoding="utf-8"))
            sets_ = list(j["share"])
            md += [f"### {f.stem}", "", "| Adapter | " + " | ".join(f"share, {s}" for s in sets_) + " | " + " | ".join(f"same shift: {p.replace('|', ' and ')}" for p in j["across_texts"]) + " |",
                   "|---|" + "---|" * (len(sets_) + len(j["across_texts"]))]
            for a in j["arms"]:
                md.append(f"| {a} | " + " | ".join(f"{np.mean(j['share'][s][a]):.0%}" for s in sets_) + " | " + " | ".join(f"{np.mean(v[a]):+.2f}" for v in j["across_texts"].values()) + " |")
            md += ["", "| Two adapters | " + " | ".join(sets_) + " |", "|---|" + "---|" * len(sets_)]
            for p in j["across_arms"][sets_[0]]:
                md.append(f"| {p.replace('|', ' / ')} | " + " | ".join(f"{np.mean(j['across_arms'][s][p]):+.2f}" for s in sets_) + " |")
            md.append("")
    part_files = sorted(f for f in OUT.glob("parts*.json") if "_limit" not in f.name)
    if part_files:
        sc, plist = {}, []
        for f in part_files:
            j = json.loads(f.read_text(encoding="utf-8"))
            sc.update(j["scores"])
            plist += [p for p in j["parts"] if p not in plist]
        S = json.loads((OUT / "sets.json").read_text(encoding="utf-8"))
        b_of = {1: {"own_links": "walk_own", "into_unread": "walk_xref_held"}, 2: {"own_links": "own_links", "into_unread": "into_unread", "r1_xref": "r1_xref"}}
        md += ["## 4. The model with only some matrices moved, and the whole adapter at reduced strength", "",
               "Each row is one condition minus base, mean over items (95% interval; pairs resampled by their verse b). `qk`, `v`, `o`, `qkv`, `attn` (q, k, v, o) and `mlp`: "
               "only those matrices moved, the others put back. `not_qk`, `not_v`, `not_o`: all but those. `full@0.5`: the whole adapter at half strength. "
               "The parts do not add up (the row `whole minus attn and mlp` is what is left over), and a part alone is also a smaller dose, so this table does not locate what was learned; "
               "set a part beside the whole adapter at reduced strength. Letter and prose are nats per item (negative is worse than base); `all but last` is the share of verses "
               "whose every token but the last the model would have picked. The link columns are shown, not read: a gain over base's is not a learned link "
               "(the stories adapter raises it without reading Scripture).", ""]
        arms = [a for a in dict.fromkeys(c.split("|")[0] for c in sc) if a != "base"]
        for arm in arms:
            rd = 1 if arm in ROUND1 else 2
            base = sc[f"base|round{rd}"]
            names = list(base)
            md += [f"### {arm}", "", "| Condition | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            cellb = lambda n: f"{np.mean(base[n]['gain']):+.2f}" if "gain" in base[n] else f"{np.mean(base[n]['nats']):.1f} nats" + (f", all but last {np.mean(base[n]['but_last']):.0%}" if base[n].get("but_last") else f", exact {np.mean(base[n]['exact']):.0%}")
            md.append("| base (its own value) | " + " | ".join(cellb(n) for n in names) + " |")
            diff = lambda cond, n: np.array(sc[cond][n]["gain" if "gain" in base[n] else "nats"]) - np.array(base[n]["gain" if "gain" in base[n] else "nats"])
            grp = lambda n: [i["b"] for i in S["pairs"][b_of[rd][n]]] if n in PAIRED else None
            for p in plist:
                cond = f"{arm}|{p}"
                if cond not in sc:
                    continue
                cells = []
                for n in names:
                    d = diff(cond, n)
                    cell = fmt(boot(d, seed(cond, n), grp(n)[:len(d)] if grp(n) else None))
                    if "gain" not in base[n]:
                        r = sc[cond][n]
                        cell += f", all but last {np.mean(r['but_last']):.0%}" if r.get("but_last") else f", exact {np.mean(r['exact']):.0%}"
                    cells.append(cell)
                md.append(f"| {p} | " + " | ".join(cells) + " |")
            if all(f"{arm}|{p}" in sc for p in ("full", "attn", "mlp")):
                cells = [fmt(boot(diff(f"{arm}|full", n) - diff(f"{arm}|attn", n) - diff(f"{arm}|mlp", n), seed(arm, n, "x"), grp(n)[:len(diff(f"{arm}|full", n))] if grp(n) else None)) for n in names]
                md.append("| whole minus attn and mlp | " + " | ".join(cells) + " |")
            md.append("")
    dose_files = sorted(f for f in OUT.glob("dose*.json") if "_limit" not in f.name)
    if dose_files:
        md += ["## 4b. The whole adapter at reduced strength, with a verse's last token apart", "",
               "In training a verse ended in one token joining its closing mark to the line break; read alone it ends in the closing mark by itself. "
               "A trained model expects the joined token, so the last token of a verse read alone is counted against it for the layout, not for the verse. "
               "Here each verse's score leaves that token out (`body`), and the token is shown by itself (`last`). Section 4's letter columns include it. "
               "Condition minus base, nats per verse (95% interval, verses resampled); `all but last` as in section 4. Prose is whole (no such token). "
               "What this table can and cannot show. Scaling an adapter is not training less: round 2's states saved after a quarter and after half of the steps gave less on unread verses "
               "than the final adapter scaled to a quarter and to a half. These adapters had read each verse about seven times, and the stories adapters, which read their text once at the same rate, "
               "are not below base on unread stories in full (their `prose` column; half is still a little better than full). "
               "So the table shows that these adapters do better on unread verses at reduced strength, and that the best strength was not reached from below (a quarter beats a half); "
               "it does not show that their rate was too high for a single reading. `letter_unread` is the rest of a verse given its first third; `bible_alone` is the whole unread verse.", ""]
        for f in dose_files:
            j = json.loads(f.read_text(encoding="utf-8"))
            sc = j["scores"]
            for arm in [a for a in j["arms"]]:
                base = sc[f"base|round{1 if arm in ROUND1 else 2}"]
                names = [n for n in base if "last" in base[n]]
                verse = lambda n: n != "prose"
                val = lambda e, n: np.array(e[n]["nats"]) - (np.array(e[n]["last"]) if verse(n) else 0)
                md += [f"### {arm}", "", "| Condition | " + " | ".join((f"{n}: body" + " | last") if verse(n) else n for n in names) + " |", "|---|" + "---|" * sum(2 if verse(n) else 1 for n in names)]
                for p in j["parts"]:
                    cond = f"{arm}|{p}"
                    if cond not in sc:
                        continue
                    cells = []
                    for n in names:
                        cell = fmt(boot(val(sc[cond], n) - val(base, n), seed(f.stem, cond, n)))
                        if verse(n):
                            cell += f", all but last {np.mean(sc[cond][n]['but_last']):.0%} | " + fmt(boot(np.array(sc[cond][n]["last"]) - np.array(base[n]["last"]), seed(f.stem, cond, n, "last")))
                        cells.append(cell)
                    md.append(f"| {p} | " + " | ".join(cells) + " |")
                md.append("")
    swap_files = sorted(f for f in OUT.glob("swap*.json") if "_limit" not in f.name)
    if swap_files:
        s = json.loads(swap_files[0].read_text(encoding="utf-8"))
        for f in swap_files[1:]:
            s["rows"].update(json.loads(f.read_text(encoding="utf-8"))["rows"])
        md += ["## 5. The cache written by one model and read by the other", "",
               "The context, less its last token, is read by one model and its cache kept; the other model then reads the context's last token and the whole target itself. "
               "For the letter the swapped part is only the start token and the first third of the verse less a token, so `base cache, trained reads` coming close to `trained, trained` "
               "there is expected and does not show that the cache carries nothing. In the two `own start` columns the start token's cached state is the reader's own; the difference from the plain column is the effect of a foreign start token alone. "
               f"Base on its own cache against one ordinary pass: mean difference {s.get('check_mean_signed_nats', float('nan')):+.3f} nats, largest {s['check_max_abs_nats']:.2f} "
               "(the card's 16-bit arithmetic; the same path in every cell).", "",
               "Link gain is log p(b | a) - log p(b | control); each cell is that gain minus base's own (shown, not read: see section 4). For the letter the cell is log p of the rest of the verse minus base's. "
               "Mean (95% interval, verses b resampled). The stories adapters read no verse: both their letter rows are verses they never read, and they are the control for the Bible adapters' rows "
               "(`letter, verses the Bible arms read` is the set the row above it in name calls read).", "",
               "| Adapter and set | trained cache, base reads | the same, own start | base cache, trained reads | the same, own start | trained, trained | the two plain ones summed |", "|---|---|---|---|---|---|---|"]
        for name, rows in s["rows"].items():
            if "letter" in name:
                g = lambda k: np.array([r[k] if r[k] is not None else np.nan for r in rows], dtype=float)
            else:
                g = lambda k: np.array([(r["a"][k] - r["control"][k]) if r["a"][k] is not None else np.nan for r in rows], dtype=float)
            b = g("bb")
            grp = [r.get("b", i) for i, r in enumerate(rows)]
            cell = lambda k: fmt(boot(g(k) - b, seed(name, k), grp)) if not np.isnan(g(k)).any() else "not run"
            shown = name.replace("letter_read", "letter, verses the Bible arms read") if "tinystories" in name else name
            md.append(f"| {shown} | {cell('tb')} | {cell('xb')} | {cell('bt')} | {cell('xt')} | {cell('tt')} | {np.mean(g('tb') + g('bt') - 2 * b):+.2f} |")
        md += ["", "What the gain of `trained cache, base reads` is, and is not. First, each column of a link row by itself: base reading a verse on the trained model's cache of the verse before it, "
               "minus base on its own cache, after the linked verse and after the control verse. If an unrelated verse's cache helps as much as the linked verse's, "
               "the help is with Bible text in general and not with that verse.", "",
               "| Adapter and set | after the linked verse | after the control | linked minus control |", "|---|---|---|---|"]
        for name, rows in s["rows"].items():
            if "letter" in name:
                continue
            grp = [r["b"] for r in rows]
            col = lambda c: np.array([r[c]["tb"] - r[c]["bb"] for r in rows], dtype=float)
            md.append(f"| {name} | {fmt(boot(col('a'), seed(name, 'tba'), grp))} | {fmt(boot(col('control'), seed(name, 'tbc'), grp))} | {fmt(boot(col('a') - col('control'), seed(name, 'tbd'), grp))} |")
        md.append("")
        if dose_files:
            dz = {}
            for f in dose_files:
                dz.update(json.loads(f.read_text(encoding="utf-8"))["scores"])
            md += ["Second, the same unread verses read in one pass by the whole adapter at reduced strength (section 4b's scores, last token included as here). "
                   "If `trained cache, base reads` gains about what the whole adapter gives at a quarter strength, verse by verse, it cannot be told from a smaller dose of the same adapter.", "",
                   "| Adapter | trained cache, base reads | whole adapter at a quarter | the first minus the second | r | whole adapter at half | the first minus the second | r |", "|---|---|---|---|---|---|---|---|"]
            for name, rows in s["rows"].items():
                arm = name.split("|")[0]
                if not name.endswith("letter_unread") or f"{arm}|full@0.25" not in dz:
                    continue
                base = np.array(dz[f"base|round{1 if arm in ROUND1 else 2}"]["letter_unread"]["nats"][:len(rows)])
                tb = np.array([r["tb"] - r["bb"] for r in rows], dtype=float)
                cells = [fmt(boot(tb, seed(name, "tb5")))]
                for sc_ in ("0.25", "0.5"):
                    d = np.array(dz[f"{arm}|full@{sc_}"]["letter_unread"]["nats"][:len(rows)]) - base
                    cells += [fmt(boot(d, seed(name, "d", sc_))), fmt(boot(tb - d, seed(name, "dd", sc_))), f"{np.corrcoef(tb, d)[0, 1]:.2f}"]
                md.append(f"| {arm} | " + " | ".join(cells) + " |")
            md.append("")
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("report written:", OUT / "report.md", len(md), "lines")


def main():
    in_venv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sets").set_defaults(fn=sets)
    sub.add_parser("kinds").set_defaults(fn=kinds)
    sub.add_parser("report").set_defaults(fn=report)
    w = sub.add_parser("weights")
    w.add_argument("--arms", nargs="+", default=["links", "links_s2", "scrambled", "tinystories", "pairs_links", "pairs_links_s2", "pairs_scrambled", "pairs_tinystories"])
    w.set_defaults(fn=weights)
    c = sub.add_parser("cache")
    c.add_argument("--arms", nargs="+", default=["links", "links_s2", "scrambled", "scrambled_s2", "tinystories"])
    c.add_argument("--part-arms", nargs="*", default=[])
    c.add_argument("--parts", nargs="*", default=["qk", "v", "o", "mlp"])
    c.add_argument("--sets", nargs="*", default=None, help="which sets to read (default: all)")
    c.add_argument("--budget", type=int, default=384, help="tokens a batch")
    c.add_argument("--max-tokens", type=int, default=256, help="a text is cut here (a chat turn at three times this)")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--out", help="file name without its ending")
    c.set_defaults(fn=cache)
    for name, fn, arms in (("offset", offset, ["links", "links_s2", "scrambled", "tinystories"]), ("agree", agree, ["links", "links_s2", "scrambled", "scrambled_s2", "tinystories"])):
        g = sub.add_parser(name)
        g.add_argument("--arms", nargs="+", default=arms)
        g.add_argument("--budget", type=int, default=384)
        g.add_argument("--max-tokens", type=int, default=256)
        g.add_argument("--limit", type=int, default=0)
        g.add_argument("--out")
        g.set_defaults(fn=fn)
    q = sub.add_parser("parts")
    q.add_argument("--arms", nargs="+", default=["links", "links_s2", "tinystories", "pairs_links", "pairs_links_s2", "pairs_tinystories"])
    q.add_argument("--parts", nargs="+", default=["full", "qk", "v", "o", "qkv", "attn", "mlp"])
    q.add_argument("--sets", nargs="*", default=None, help="which readings (default: all)")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--out")
    q.set_defaults(fn=parts)
    s = sub.add_parser("swap")
    s.add_argument("--arms", nargs="+", default=["pairs_links", "pairs_links_s2", "pairs_scrambled", "links"])
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--letter-only", action="store_true", help="only the letter rows (the stories adapters as a control)")
    s.add_argument("--out")
    s.set_defaults(fn=swap)
    args = p.parse_args()
    keep_running()
    args.fn(args)


if __name__ == "__main__":
    main()
