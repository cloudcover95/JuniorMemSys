# MemSys x BitNet ternary trit enhancement — stage120 report

Data: canonical corpus5445 (stride-17 leave-one-out, 321 queries,
same protocol as the 0.5209 hold). Config: Junior BitNet 4B target
from the brain_4b budget run (vocab 32768, dim 3072, 32 layers,
3,221,225,472 ternary params, TQ2_0 weights 0.844 GB reported,
total model 1.032 GB reported). Stdlib only, trit-only, no SVD.

## Findings

1. Two-stage MemSys retrieval WINS: trit scan (key 11*dot-9*ham_L1,
   top-50) followed by dual-parity signed-ternary Tanimoto rerank
   scores same-domain@5 0.5315 vs canonical single-stage 0.5209
   (+0.0106). Candidate enhancement, not a silent default: the
   Tanimoto lane was a parallel lane at model scale (P@8 ordering
   tan < sym on the M4 dual-parity bench), so this rerank win is
   specific to the two-stage MemSys composition and needs a
   held-out confirmation before adoption.
2. Circumference-distance rerank is FALSIFIED for this job: 0.4798,
   below canonical. The defined phase-arc metric stays a viewport
   diagnostic, not a retrieval rerank.
3. Weight storage at 3B/4B: the 32768x3072 embedding table costs
   201,326,592 B in FP16 vs 25,165,824 B in I2_S (exactly 8x) and
   ~20,132,659 B in base243. The MemSys dim64 index over 5445
   records costs 696,960 B FP16 vs 87,120 B I2_S vs 70,785 B
   base243. TQ2_0 2-bit-per-trit is the 4B weight format; aligning
   the MemSys index to the same I2_S packing means one decoder
   serves both model weights and retrieval index.
4. Scan scale: 100,000 seeded dim64 trit rows scan in 0.858 s in
   pure Python on this x86 VM (116,606 rows/s, labelled
   Python-vs-Python; M4 raw gate measured separately at
   17.4-17.7 us/row for the compiled path), gate -320 keeps 3,904.
5. Training-data findings carried in: data scale beat lambda
   tuning on MathForge (+0.0641); curated training subsets are not
   a retrieval index (0.3738 vs 0.5209); the larger candidate6097
   corpus retrieved worse (0.5148) and was not adopted — MemSys
   enhancement is a rerank + packing change, not a data change.

## Files
- bench/memsys_bitnet120_bench.py (reproduces every number)
- bench/results/memsys_bitnet120.json (bench data)
- tests/test_memsys_bitnet120.py (5 tests pinning the findings)

Protocol goldend-osai-omega/1, rate 0.05, loopback, flags false,
watts_measured=false. Report generated 2026-12-30.
