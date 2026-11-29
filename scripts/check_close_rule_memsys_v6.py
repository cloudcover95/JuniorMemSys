#!/usr/bin/env python3
"""Close-rule self-check v6 for JuniorMemSys-Suite (offline, stdlib only).

Close rule: sha256(prev || pack || text)[:16]; trit rate 0.05.
Ports touched: none (no quant). Flags: mint, socket, layer_one, fetch, ue5_launch all False.
"""
import hashlib, random, sys

RATE = 0.05
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
BIND = "127.0.0.1"


def close(prev: bytes, pack: bytes, text: bytes) -> str:
    return hashlib.sha256(prev + pack + text).hexdigest()[:16]


def close_ref(prev: bytes, pack: bytes, text: bytes) -> str:
    h = hashlib.sha256()
    for part in (prev, pack, text):
        h.update(part)
    return h.hexdigest()[:16]


def trit_pack(vals, rate=RATE):
    t = [0 if abs(v) <= rate else (1 if v > 0 else -1) for v in vals]
    return bytes((x + 1) for x in t)


def selftest(n=500, seed=6):
    rng = random.Random(seed)
    prev = b""
    for _ in range(n):
        vals = [rng.uniform(-1, 1) for _ in range(rng.randint(1, 64))]
        pack = trit_pack(vals)
        text = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 32)))
        a, b = close(prev, pack, text), close_ref(prev, pack, text)
        assert a == b and len(a) == 16, "close rule engines disagree"
        prev = a.encode()
    assert RATE == 0.05 and BIND == "127.0.0.1" and not any(FLAGS.values())
    return n


if __name__ == "__main__":
    print("OK cases=%d rate=%s bind=%s" % (selftest(), RATE, BIND))
    sys.exit(0)
