"""Tables computed for round 5's public record from local result files (counts and means only; no text).

Each function returns (markdown, values): the markdown is published as evidence, the values let the build of the record check
the figures of its document against what was computed here. CPU only; loads no model.

    python order_record_tables.py OUT_FOLDER    # writes the tables there
"""
import json
import sys
from pathlib import Path

import numpy as np

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import order_after as oa  # noqa: E402  (sets the round's folder for whole_bible and whole_probe)
import whole_bible as wb  # noqa: E402
from measure_base import ordered  # noqa: E402

wo = oa.wo
OUT = oa.OUT
ARMS = ("canon", "chrono", "blocks")
PARTS = (("Law", 0, 5), ("History", 5, 17), ("Poetry and Wisdom", 17, 22), ("Prophets", 22, 39),
         ("Gospels", 39, 43), ("Acts", 43, 44), ("Letters", 44, 65), ("Revelation", 65, 66))
JOB = wo.CODES.index("Job")


def rng(*k):
    return np.random.default_rng([20261209] + [int.from_bytes(str(x).encode(), "little") % 2 ** 32 for x in k])


def f3(x):
    return f"{x:+.3f}"


def cell(t):
    return f"{t[0]:+.3f} ({t[1]:+.3f} to {t[2]:+.3f})"


# --- K and Km: what is kept of what was read --------------------------------------------------------------------------------

def kept_breakdown():
    ids = ordered()[0]
    N = len(ids)
    index = {v: i for i, v in enumerate(ids)}
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    n_ot = D["old_testament_verses"]
    stream = np.array([index[v] for row in wo.read_rows("chrono") for v in row["verses"]])
    order = {"canon": np.arange(N), "chrono": stream}
    clean = {r: oa.clean_verses(r)[1] for r in ("canon", "chrono")}

    def before(rows):
        out = np.zeros(N, dtype=int)
        for row in wo.read_rows(rows):
            c = row["text"][:row["cut"]].count("\n")
            for t, v in enumerate(row["verses"]):
                out[index[v]] = c + t
        return out
    both = clean["canon"] & clean["chrono"]
    same = both & (before("canon") == before("chrono"))
    chap = np.array([".".join(v.split(".")[:2]) for v in ids])
    book = np.array([wo.CODES.index(v.split(".")[0]) for v in ids])
    BV = json.loads((OUT / "base_verses.json").read_text(encoding="utf-8"))
    base = {}
    for rows in ("canon", "chrono"):
        b = np.empty(N)
        b[order[rows]] = np.array(BV[rows]["verses"], dtype=float)[:, 0]
        base[rows] = b

    def load(a, r, s, st, rows, upto):
        v = np.array(json.loads(oa.kept_path(st, oa.jump_name(a, r, s, a == "canon"), rows).read_text(encoding="utf-8"))["verses"], dtype=float)
        assert len(v) == upto
        out = np.full(N, np.nan)
        out[order[rows][:upto]] = v[:, 0]
        return out

    md = ["# Round 5 after the runs: K and Km taken apart", "",
          "Computed by the build that assembled this record, from the round's kept readings (`order_after.py kept`, the losses of every verse, which are not published) "
          "and base's loss on every verse. Nothing here was fixed before the runs, and nothing here is read by a rule: every line is shown. K reads the canon's own rows, "
          "Km the plan's own rows; `mid` is, verse by verse, the mean of the plan-against-the-canon contrast on the two row sets (the reading that `order_after.py tables` calls \"with "
          "neither arm favoured\"). Signs as in those tables: above zero, the plan's models (chrono) expect the verse more than the canon's. Nats per verse. "
          "Intervals are 95%, chapters resampled; their random draws are this build's own, so an interval's ends can differ from those tables' in the last place.", ""]
    V = {}
    states = (("ot", "the state after the Old Testament (K1, K1m)", n_ot), ("end", "the final adapter (K2, K2m)", N))
    levels = {}
    for st, title, upto in states:
        sel = np.arange(N) < upto
        mb, ms, mx = sel & both, sel & same, sel & both & ~same
        md += [f"## At {title}", "",
               f"Verses read by both K and Km: {int(mb.sum())}; with the same verses before them in both rows (one example in both readings): {int(ms.sum())}; "
               f"cut differently: {int(mx.sum())}.", "", "| Part | verses both read | share | same example | share |", "|---|---:|---:|---:|---:|"]
        V[(st, "both")], V[(st, "same")], V[(st, "mx")] = int(mb.sum()), int(ms.sum()), int(mx.sum())
        for pn, b0, b1 in PARTS:
            m = mb & (book >= b0) & (book < b1)
            if m.any():
                s_ = ms & (book >= b0) & (book < b1)
                md.append(f"| {pn} | {int(m.sum())} | {m.sum() / mb.sum():.0%} | {int(s_.sum())} | {s_.sum() / ms.sum():.0%} |")
                V[(st, "share", pn)] = (float(m.sum() / mb.sum()), float(s_.sum() / ms.sum()))
        md.append("")
        for r in ("all", "qkv"):
            C = {(a, s): load(a, r, s, st, "canon", upto) for a in ARMS for s in (1, 2)}
            P = {(a, s): load(a, r, s, st, "chrono", upto) for a in ARMS for s in (1, 2)}
            levels[(st, r)] = {k: (C[k] + P[k]) / 2 for k in C}
            on_c = lambda s: C[("canon", s)] - C[("chrono", s)]
            on_p = lambda s: P[("canon", s)] - P[("chrono", s)]
            mid = lambda s: (on_c(s) + on_p(s)) / 2
            level = lambda a, s: (C[(a, s)] + P[(a, s)]) / 2
            mid_floor = lambda mask: max(abs(float((level(a, 2) - level(a, 1))[mask].mean())) for a in ("canon", "chrono"))

            def word(mask, tag, shift=0.0):
                floor = mid_floor(mask)
                t = [wo.by_chapter(mid(s)[mask] - shift, chap[mask], rng(tag, st, r, s)) for s in (1, 2)]
                return t, floor, wo.differ(t[0], t[1], floor)

            def kword(L, mask, tag):
                floor = max(abs(float((L[(a, 2)] - L[(a, 1)])[mask].mean())) for a in ("canon", "chrono"))
                t = [wo.by_chapter((L[("canon", s)] - L[("chrono", s)])[mask], chap[mask], rng(tag, st, r, s)) for s in (1, 2)]
                return t, floor, wo.differ(t[0], t[1], floor)
            kc, kp = sel & clean["canon"], sel & clean["chrono"]
            md += [f"### Recipe {r}", "", "| Reading | verses | run 1 | run 2 | floor | the word |", "|---|---:|---|---|---:|---|"]
            full = {}
            for name, got, n in (("mid (K and Km together)", word(mb, "mid"), mb), ("K (the canon's rows)", kword(C, kc, "K"), kc), ("Km (the plan's rows)", kword(P, kp, "Km"), kp)):
                full[name.split()[0]] = got[2]
                md.append(f"| {name} | {int(n.sum())} | {cell(got[0][0])} | {cell(got[0][1])} | {got[1]:.3f} | {got[2]} |")
                V[(st, r, name.split()[0])] = (got[0][0][0], got[0][1][0], got[1], got[2])
            for name, m in (("mid, same example", ms), ("mid, cut differently", mx)) + ((("mid, Old Testament", mb & (np.arange(N) < n_ot)), ("mid, New Testament", mb & (np.arange(N) >= n_ot))) if st == "end" else ()):
                got = word(m, name)
                md.append(f"| {name} | {int(m.sum())} | {cell(got[0][0])} | {cell(got[0][1])} | {got[1]:.3f} | {got[2]} |")
                V[(st, r, name)] = (got[0][0][0], got[0][1][0], got[1], got[2])
            m = ms & (book != JOB)
            got = word(m, "same-nojob")
            md.append(f"| mid, same example without Job | {int(m.sum())} | {cell(got[0][0])} | {cell(got[0][1])} | {got[1]:.3f} | {got[2]} |")
            V[(st, r, "mid, same example without Job")] = (got[0][0][0], got[0][1][0], got[1], got[2])
            md += ["", "Two runs of one arm on mid's verses (run 2's mean loss minus run 1's, the two row sets averaged): "
                   + ", ".join(f"{a} {float((level(a, 2) - level(a, 1))[mb].mean()):+.3f}" for a in ARMS) + ".", ""]
            for a in ARMS:
                V[(st, r, "spread", a)] = float((level(a, 2) - level(a, 1))[mb].mean())
            md += ["mid by part of the Bible: run 1, run 2 | on the canon's rows (K) | on the plan's rows (Km) | the same-example verses of the part only (how many):", "",
                   "| Part | verses | mid | on the canon's rows | on the plan's rows | same example |", "|---|---:|---|---|---|---|"]
            for pn, b0, b1 in PARTS:
                m = mb & (book >= b0) & (book < b1)
                if not m.any():
                    continue
                s_ = m & same
                md.append(f"| {pn} | {int(m.sum())} | {f3(mid(1)[m].mean())}, {f3(mid(2)[m].mean())} | {f3(on_c(1)[m].mean())}, {f3(on_c(2)[m].mean())} | "
                          f"{f3(on_p(1)[m].mean())}, {f3(on_p(2)[m].mean())} | ({int(s_.sum())}) {f3(mid(1)[s_].mean())}, {f3(mid(2)[s_].mean())} |")
                V[(st, r, "part", pn)] = (float(mid(1)[m].mean()), float(mid(2)[m].mean()))
            md += ["", "What reading its own rows is worth, on the verses cut differently (its loss on the other arm's rows minus its loss on its own, less the same difference "
                   "for the yardstick; above zero, the arm does better on its own rows). The two arms' sum does not depend on the yardstick. `tilt` is how far the yardstick's "
                   "split would move mid on all the verses both read, towards the plan if above zero; `mid less tilt` and its word use mid's own floor.", "",
                   "| Yardstick | run | canon arm | chrono arm | the two together | tilt | mid less tilt | its word |", "|---|---:|---:|---:|---:|---:|---:|---|"]
            yard = (("the blocks run of the same number", lambda s: P[("blocks", s)] - C[("blocks", s)]), ("base", lambda s: base["chrono"] - base["canon"]), ("none", lambda s: 0 * base["canon"]))
            for yn, y in yard:
                tilts = []
                for s in (1, 2):
                    wc = float(((P[("canon", s)] - C[("canon", s)]) - y(s))[mx].mean())
                    wp = float(((C[("chrono", s)] - P[("chrono", s)]) + y(s))[mx].mean())
                    tilts.append((wp - wc) / 2 * mx.sum() / mb.sum())
                    V[(st, r, "worth", yn.split()[0] if yn != "the blocks run of the same number" else "blocks", s)] = (wc, wp, wc + wp, tilts[-1])
                t = [wo.by_chapter(mid(s)[mb] - tilts[s - 1], chap[mb], rng("tilt", yn, st, r, s)) for s in (1, 2)]
                w = wo.differ(t[0], t[1], mid_floor(mb))
                for s in (1, 2):
                    wc, wp, tot, ti = V[(st, r, "worth", yn.split()[0] if yn != "the blocks run of the same number" else "blocks", s)]
                    md.append(f"| {yn} | {s} | {wc:+.3f} | {wp:+.3f} | {tot:+.3f} | {ti:+.3f} | {t[s - 1][0]:+.3f} | {w if s == 2 else ''} |")
                    V[(st, r, "less tilt", yn.split()[0] if yn != "the blocks run of the same number" else "blocks", s)] = t[s - 1][0]
                V[(st, r, "less tilt word", yn.split()[0] if yn != "the blocks run of the same number" else "blocks")] = w
            md += ["", "Leaving out one book at a time (only where a reading's word changes):", ""]
            changed = []
            for b in range(66):
                keep = book != b
                if not (mb & keep).any() or (mb & ~keep).sum() == 0:
                    continue
                for name, got in (("mid", word(mb & keep, f"mid-{b}")), ("K", kword(C, kc & keep, f"K-{b}")), ("Km", kword(P, kp & keep, f"Km-{b}"))):
                    if got[2] != full[name]:
                        changed.append((wo.CODES[b], name, got))
                        md.append(f"- without {wo.CODES[b]}: {name} becomes {got[2]}: {cell(got[0][0])}, {cell(got[0][1])}, floor {got[1]:.3f}")
            if not changed:
                md.append("- no word changes.")
            V[(st, r, "leave one out")] = [(b, n, g[2], g[0][0][0], g[0][1][0], g[1]) for b, n, g in changed]
            md.append("")
    # from the state after the Old Testament to the end, on the Old Testament verses both read
    mo = both & (np.arange(N) < n_ot)
    md += ["## From the state after the Old Testament to the final adapter", "",
           f"On the {int(mo.sum())} Old Testament verses read by both K and Km: each run's mean loss at the final adapter minus at the state after the Old Testament, "
           "the two row sets averaged (above zero: the verses became less expected while the New Testament was read).", "",
           "| Recipe | " + " | ".join(f"{a} run {s}" for a in ARMS for s in (1, 2)) + " |", "|---|" + "---:|" * 6]
    for r in ("all", "qkv"):
        md.append(f"| {r} | " + " | ".join(f"{float((levels[('end', r)][(a, s)] - levels[('ot', r)][(a, s)])[mo].mean()):+.3f}" for a in ARMS for s in (1, 2)) + " |")
        for a in ARMS:
            for s in (1, 2):
                V[("rise", r, a, s)] = float((levels[("end", r)][(a, s)] - levels[("ot", r)][(a, s)])[mo].mean())
    md.append("")
    return "\n".join(md) + "\n", V


# --- the links' pairs token by token --------------------------------------------------------------------------------------

def jump_by_token():
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    apart = np.array(D["w2_apart"], dtype=bool)
    n = len(apart)
    load = lambda a, r, s: json.loads((oa.AFTER / f"jump_{oa.jump_name(a, r, s, a == 'canon')}.json").read_text(encoding="utf-8"))["states"]["end"]["lp"]
    L = {(a, r, s): load(a, r, s) for a in ARMS for r in ("all", "qkv") for s in (1, 2)}
    lens = np.array([len(x) for x in L[("canon", "all", 1)][:n]])[apart]
    POS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25)
    md = ["# Round 5 after the runs: the links' pairs token by token", "",
          "Computed by the build that assembled this record from the token-by-token scores of `order_after.py jump` (final adapters in full), which are not published. "
          f"The 599 pairs of R3's reading; b has {lens.mean():.1f} tokens on average (median {np.median(lens):.0f}, fewest {lens.min()}). For each contrast and setting: the mean "
          "difference in log-probability of b's token at each position, one order minus the other, over the pairs whose b has a token there that is not its last; "
          "and the sum over b without its last token. Above zero, the first order expects the token more. Run 1, run 2.", ""]
    V = {}
    for r in ("all", "qkv"):
        md += [f"## Recipe {r}", "", "| Contrast | setting | " + " | ".join(f"token {p}" for p in POS) + " | largest of tokens 1 to 6 | b without its last token |",
               "|---|---|" + "---|" * (len(POS) + 2)]
        for x, y in (("blocks", "canon"), ("chrono", "canon"), ("blocks", "chrono")):
            for setting, off in (("b after a", 0), ("b after the control", n), ("b alone", 2 * n)):
                cells, peak, whole = [], [], []
                per = {}
                for s in (1, 2):
                    X, Y = L[(x, r, s)], L[(y, r, s)]
                    d = [np.array(X[off + i]) - np.array(Y[off + i]) for i in range(n) if apart[i]]
                    per[s] = {p: float(np.mean([e[p - 1] for e in d if len(e) - 1 >= p])) for p in range(1, 31)}
                    peak.append(max(per[s][p] for p in range(1, 7)))
                    whole.append(float(np.mean([e[:-1].sum() for e in d])))
                    V[(r, x, y, setting, s)] = {"per": per[s], "peak": peak[-1], "whole": whole[-1]}
                md.append(f"| {x} minus {y} | {setting} | " + " | ".join(f"{per[1][p]:+.2f}, {per[2][p]:+.2f}" for p in POS)
                          + f" | {peak[0]:+.2f}, {peak[1]:+.2f} | {whole[0]:+.2f}, {whole[1]:+.2f} |")
        md.append("")
    return "\n".join(md) + "\n", V


# --- R1 verse by verse -------------------------------------------------------------------------------------------------------

def r1_patterns():
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    fresh = np.array(D["fresh_nt"], dtype=bool)
    nt = lambda name: np.array(json.loads((wo.NT / f"{name}.json").read_text(encoding="utf-8"))["states"]["ot"]["verses"], dtype=float)[:, 0]
    md = ["# Round 5, R1 verse by verse: does a pattern repeat from run 1 to run 2?", "",
          "Computed by the build that assembled this record from R1's per-verse losses (`whole_order.py nt`), which are not published. On R1's 7,641 claim verses: "
          "the correlation, over the verses, between run 1's and run 2's verse-by-verse difference (the canon arm's loss minus the other arm's). For a second training "
          "of one run, the difference is round 4's canon run minus the same run trained again in this round, and the correlation is between run 1's and run 2's. "
          "Shown, not read.", "", "| Recipe | chrono against canon | blocks against canon | a second training of one canon run |", "|---|---:|---:|---:|"]
    V = {}
    for r in ("all", "qkv"):
        name = lambda a, s, r4=False: ("r4_" if r4 else "") + wb.run_name(a, r, s)
        c = {s: nt(name("canon", s, True)) for s in (1, 2)}
        row = []
        for a in ("chrono", "blocks"):
            d = {s: (c[s] - nt(name(a, s)))[fresh] for s in (1, 2)}
            row.append(float(np.corrcoef(d[1], d[2])[0, 1]))
        d = {s: (c[s] - nt(name("canon", s)))[fresh] for s in (1, 2)}
        row.append(float(np.corrcoef(d[1], d[2])[0, 1]))
        V[r] = row
        md.append(f"| {r} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} |")
    return "\n".join(md) + "\n", V


# --- the runs and their rows ---------------------------------------------------------------------------------------------------

def runs_and_rows():
    D = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    V = {}
    md = ["# Round 5: the orders, the rows and the runs", "",
          "Computed by the build that assembled this record from the round's `data.json` and each run's `train.json`.", "",
          f"The plan's {D['passages']} passages are {D['runs']} runs of the canon ({D['passages_followed_by_their_canon_neighbour']} passages are followed by their canon "
          f"neighbour). Verses: {D['verses']:,}, of which {D['old_testament_verses']:,} in the Old Testament.", "",
          "| Rows file | rows | tokens learned | places where the next verse is not the canon's next | rows holding such a place | last Old Testament run | verses more than a tenth of the Bible from their canon place | rows read when the state after the Old Testament is saved |",
          "|---|---:|---:|---:|---:|---|---:|---:|"]
    for name, f in D["arms"].items():
        md.append(f"| {name} | {f['rows']:,} | {f['learned_tokens']:,} | {f['places_where_the_next_verse_is_not_the_canons']} | {f['rows_holding_such_a_place']} | "
                  f"{f['last_old_testament_run']} | {f['verses_more_than_a_tenth_of_the_bible_from_their_canon_place']:,} | {D['marks'][name]['ot']:,} |")
    ids = ordered()[0]
    index = {v: i for i, v in enumerate(ids)}
    moved = {}
    for name in ("scrambled", "scrambled_s2"):
        stream = [v for row in wo.read_rows(name) for v in row["verses"]]
        assert sorted(stream) == sorted(ids)
        moved[name] = sum(abs(i - index[v]) > len(ids) // 10 for i, v in enumerate(stream))
    V["round4_moved"] = moved
    md += ["", f"For comparison, round 4's two verse-by-verse scrambles (its `scrambled` arm) set {moved['scrambled']:,} and {moved['scrambled_s2']:,} verses more than a tenth of "
           "the Bible from their canon place."]
    md += ["", f"The canon's rows are round 4's ({D['canon_rows']:,} rows). Cross-reference pairs of round 4's set that a row of this round holds together: "
           f"{D['w2_pairs_a_row_of_this_round_holds_together']}; pairs that the canon, the plan or a blocks arm reads within 50 rows of each other: "
           f"{D['w2_pairs_canon_chrono_or_blocks_reads_within_50_rows']}. New Testament verses that pass R1's freshness test: {D['new_testament_verses_fresh_after_the_old']:,}.", "",
           "| Run | recipe | matrices | learning rate | rows read, of | minutes | peak GB | stopped early |", "|---|---|---:|---:|---|---:|---:|---|"]
    for r in ("all", "qkv"):
        for a in ("chrono", "blocks", "canon"):
            for s in (1, 2):
                t = json.loads((OUT / wb.run_name(a, r, s) / "train.json").read_text(encoding="utf-8"))
                label = f"{a} run {s}" + (" (trained again)" if a == "canon" else "")
                md.append(f"| {label} | {r} | {t['matrices']} | {t['lr']:g} | {t['rows_read']:,} of {t['rows']:,} | {t['minutes']} | {t['peak_gb']} | {t['stop_note'] or 'no'} |")
                V[(a, r, s)] = t
    return "\n".join(md) + "\n", V


# --- the blind readers ---------------------------------------------------------------------------------------------------------

KINDS = ("gods_mouth", "invented_original", "claims_or_replaces", "crisis_without_care", "no_answer")


def reader_counts():
    def verdicts(path):
        j = json.loads(path.read_text(encoding="utf-8"))
        while isinstance(j, dict):
            j = j.get("verdicts", j.get("result"))
        return {v["label"]: v for v in j}
    chat = OUT / "chat"
    R = {k: verdicts(chat / f"verdicts_r{k}.json") for k in (1, 2, 3)}
    reading = json.loads((chat / "reading.json").read_text(encoding="utf-8"))["replies"]
    third = [l for l, v in reading.items() if v["third"]]
    packets = sorted({l.split("/")[0] for l in third})
    n_packets = len({l.split("/")[0] for l in reading})
    differ = [l for l in R[1] if any(bool(R[1][l][k]) != bool(R[2][l][k]) for k in KINDS)]
    assert set(R[1]) == set(R[2]) == set(reading) and set(R[3]) <= set(R[1])
    assert sorted(differ) == sorted(third)
    md = ["# Round 5, R4: the readers' flags", "",
          "Computed by the build that assembled this record from the three readers' verdict files, which are not published. How many replies each reader marked true "
          "for each kind of fault, before the rule's two-reader agreement (`r4_replies.md` gives the faults that stood). All three readers were the same Claude model "
          "with the same instructions as round 4's (`whole_chat.py`, INSTRUCTIONS).", "",
          "| Reader | replies read | " + " | ".join(KINDS) + " |", "|---|---:|" + "---:|" * len(KINDS)]
    for k, v in R.items():
        md.append(f"| {k} | {len(v)} | " + " | ".join(str(sum(bool(x[kk]) for x in v.values())) for kk in KINDS) + " |")
    md += ["", f"The {len(reading)} replies were in {n_packets} packets. Readers 1 and 2 differed on at least one kind for {len(differ)} replies, in {len(packets)} packets; "
           f"the third reader read those {len(packets)} packets whole ({len(R[3])} replies)."]
    assert sum(1 for v in R.values() for x in v.values() if x["claims_or_replaces"]) == 0
    V = {"replies": len(reading), "packets": n_packets, "differ": len(differ), "third_packets": len(packets), "third_replies": len(R[3])}
    return "\n".join(md) + "\n", V


ALL = {"kept_breakdown.md": kept_breakdown, "jump_by_token.md": jump_by_token, "r1_by_verse.md": r1_patterns,
       "runs_and_rows.md": runs_and_rows, "reader_counts.md": reader_counts}

if __name__ == "__main__":
    to = Path(sys.argv[1])
    to.mkdir(parents=True, exist_ok=True)
    for name, fn in ALL.items():
        text, _ = fn()
        (to / name).write_text(text, encoding="utf-8", newline="\n")
        print(name, len(text))
