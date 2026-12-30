#!/usr/bin/env python3
"""Stage120 MemSys x BitNet: ternary trit weight findings for MemSys
inference at 3B/4B scale, on the canonical corpus5445 training/
retrieval data. Questions: (1) what do FP16 vs I2_S vs base243
weight encodings cost at the 3.322B BitNet config (vocab32768,
dim3072, 32 layers, TQ2_0 0.844GB, FP16 emb 0.188GB, from the
brain_4b budget run Cloud supplied 2026-12-30)? (2) does a
two-stage MemSys retrieval (trit scan gate-320 -> dual-parity
Tanimoto rerank / circumference rerank) beat or match the canonical
single-stage scorer on same-domain@5 (hold 0.5209)? (3) scan cost
at 100k rows. Stdlib only, trit-only no SVD, JUNIOR_SVD=0.
Labels: x86 Python-vs-Python timings; M4 figures cited not measured.
NO email/commits/pushes (pack staging; repo push is separate Cloud
directive)."""
from __future__ import annotations
import json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corpus_refresh117_bench import same_domain_at5, masks, key

def decode(hexs):
    out=[]
    for b in bytes.fromhex(hexs):
        for j in range(4):
            c=(b>>(2*j))&3
            out.append(0 if c==0 else 1 if c==1 else -1)
    return out[:64]
from fractions import Fraction

def dot_ham_list(a, b):
    return sum(x * y for x, y in zip(a, b)), sum(abs(x - y) for x, y in zip(a, b))

def tanimoto(a, b):
    agree = dis = ea = eb = 0
    for x, y in zip(a, b):
        if x: ea += 1
        if y: eb += 1
        if x and y:
            if x == y: agree += 1
            else: dis += 1
    den = ea + eb - agree - dis
    return Fraction(agree - dis, den) if den else Fraction(0, 1)

def phase(v):
    p = sum(1 for x in v if x == 1); n = sum(1 for x in v if x == -1)
    return None if p == 0 and n == 0 else math.atan2(p, n)

def circ(a, b):
    ta, tb = phase(a), phase(b)
    if ta is None or tb is None: return 0.0
    d = abs(ta - tb) % (2 * math.pi)
    return -min(d, 2 * math.pi - d)

def at5_two_stage(records, vecs, trits, rerank, topn=50):
    qs = list(range(0, len(records), 17))
    hits = 0
    for q in qs:
        scored = sorted(((key(vecs[q], vecs[i]), i) for i in range(len(records)) if i != q),
                        reverse=True)[:topn]
        top = sorted(scored, key=lambda kv: rerank(trits[q], trits[kv[1]]), reverse=True)[:5]
        hits += sum(1 for _, j in top if records[j]["domain"] == records[q]["domain"])
    return round(hits / (5 * len(qs)), 4), len(qs)

def main():
    t0 = time.perf_counter()
    records = [json.loads(l) for l in open(os.path.join(HERE, "corpus/corpus.jsonl"))]
    assert len(records) == 5445
    vecs = [masks(r["i2s_hex"]) for r in records]
    trits = [decode(r["i2s_hex"]) for r in records]
    pool = list(range(len(records)))
    base, nq = same_domain_at5(records, vecs, pool)
    tan, _ = at5_two_stage(records, vecs, trits, tanimoto)
    cir, _ = at5_two_stage(records, vecs, trits, circ)
    # weight storage findings (exact arithmetic, brain_4b config)
    vocab, dim, params = 32768, 3072, 3221225472
    emb_fp16 = vocab * dim * 2
    emb_i2s = vocab * dim // 4
    emb_b243 = round(vocab * dim * 1.6 / 8)
    rec = {"fp16_dim64_B": 128, "i2s_dim64_B": 16, "base243_dim64_B": 13}
    idx = {k: v * len(records) for k, v in rec.items()}
    # scale scan: seeded synthetic dim64 trit rows
    rng = random.Random(120)
    rows = [[rng.choice((-1, 0, 1)) for _ in range(64)] for _ in range(100000)]
    q = rows[0]
    t1 = time.perf_counter()
    def mkey(a, b):
        d, h = dot_ham_list(a, b); return 11 * d - 9 * h
    kept = sum(1 for r in rows if mkey(q, r) >= -320)
    scan_s = time.perf_counter() - t1
    out = {
        "slice": "memsys_bitnet120", "records": len(records),
        "same_domain_at5": {"canonical_trit_hold": 0.5209,
                            "canonical_trit_measured": base, "queries_stride17": nq,
                            "two_stage_tanimoto_rerank": tan,
                            "two_stage_circumference_rerank": cir},
        "weights_3b_4b": {
            "config": {"vocab": vocab, "dim": dim, "layers": 32,
                       "ternary_params": params,
                       "tq2_0_weights_GB_reported": 0.844,
                       "total_model_GB_reported": 1.032},
            "embedding_table_bytes": {"fp16": emb_fp16, "i2s": emb_i2s,
                                      "base243": emb_b243,
                                      "i2s_vs_fp16_ratio": emb_fp16 // emb_i2s},
            "memsys_index_bytes_5445": idx,
            "per_record_dim64": rec},
        "scan_100k_dim64": {"kept_gate-320": kept,
                            "seconds_x86_python": round(scan_s, 3),
                            "rows_per_s": round(100000 / scan_s)},
        "training_data_findings": [
            "MathForge scale115: data-scale +0.0641 masked acc is the win, not lambda tuning",
            "curated cap256 @5 0.3738 << full 0.5209: training diversity != retrieval index",
            "candidate6097 @5 0.5148 < canonical 0.5209: more data, worse retrieval (not adopted)"],
        "verdict": "two-stage rerank candidates only if >= canonical; "
                   "I2_S index storage 8x under FP16 at equal dim; "
                   "TQ2_0 2-bit/trit is the 4B weight format, MemSys "
                   "index aligns to the same packing",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "watts_measured": False}
    p = os.path.join(HERE, "results/memsys_bitnet120.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
