# SPDX-License-Identifier: MIT
"""narwhal310 - MemSys narwhal layer, independent tooling.
Plane narwhal is a whole new thing: candidate 7th plane,
labelled only, planes6 held, no registry flip. Touch/
recall layering over MemSys palace/ledger descriptors
(memsys_palace consolidator + mem_ledger_array close-
linked records, stage224 stack): sparse single-anchor
index, layer depth per anchor, retouch recalls reading
one cell instead of rescanning the dim64 body. Rings
classify by gate-320 margin outside any phase pass;
phase is a derived descriptor decide never reads.
present_mask: absent never measured as zero. Every
deny logged exact path+reason, silent_deny sealed
false. Synthetic labelled, weights_absent, train=false,
sealed flags false, JUNIOR_SVD=0. Descriptive/paper,
operator responsible. Staged only, destined
JuniorMemSys on Cloud's word, no git."""
from __future__ import annotations
import hashlib, json
SCHEMA="juniorcloud-memsys-narwhal/1"
DIM=64; GATE=-320; MAX_STEPS=64; JUNIOR_SVD=0
PLANES=("os","vault","notes","media","cad","stock")
CANDIDATE_PLANE="narwhal"  # candidate 7th, labelled only
TIERS=("short","long","episodic")
FLAGS={"mint":False,"socket":False,"fetch":False,
 "model_pull":False,"ue5_launch":False,"ml_kem":False,
 "train":False,"weights_present":False,"server":False,
 "bind":False,"spawn":False,"automated_git":False,
 "advice":False,"executed":False,"silent_deny":False,
 "git":False,"push":False,"promoted":False,
 "registry_flip":False,"plane_flip":False}
OPS=("index","recall","layer","ring","palace","ledger",
     "status","note")
REFUSED=("train","fetch","socket","model_pull","ue5_launch",
 "mint","actuate","push","git","delete","share","bind",
 "spawn","advice","server","generate","registry_flip",
 "plane_flip","consolidate_drop")
RINGS=("etched","photon","held")
def junior_absmean(row):
    vals=[abs(int(v)) for v in row]; n=len(vals)
    if n==0: return []
    cap=sorted(vals)[((n-1)*95)//100]
    total=sum(min(v,cap) for v in vals)
    if total==0: return [0]*n
    return [(1 if v>0 else -1) if 2*min(abs(v),cap)*n>total else 0
            for v in row]
def pack_gaia(trits):
    out=0
    for i,t in enumerate(trits):
        if t not in (-1,0,1): raise ValueError("trit")
        out|=({0:0,1:1,-1:2}[t])<<(2*i)
    return out
def pack_ms(trits):
    out=0
    for i,t in enumerate(trits):
        if t not in (-1,0,1): raise ValueError("trit")
        out|=({-1:0,0:1,1:2}[t])<<(2*i)
    return out
def score(a,b,mask=None):
    if len(a)!=DIM or len(b)!=DIM: raise ValueError("dim64")
    if mask is None: mask=[1]*DIM
    if len(mask)!=DIM: raise ValueError("mask dim64")
    agree=opp=zero=0
    for x,y,m in zip(a,b,mask):
        if not m: continue
        if x==y and x!=0: agree+=1
        elif x==-y and x!=0: opp+=1
        else: zero+=1
    return 11*agree-29*opp-9*zero
def ring_classify(margin,phase=None):
    """Ring by gate margin only; phase never decides."""
    if margin>0: return "etched"
    if margin==0: return "photon"
    return "held"
def anchor(row,mask=None):
    """Single sparse touch point: present cell of max
    magnitude, tie lowest. Absent never zero."""
    if len(row)!=DIM: raise ValueError("dim64")
    if mask is None: mask=[1]*DIM
    if len(mask)!=DIM: raise ValueError("mask dim64")
    best=None
    for i,(v,m) in enumerate(zip(row,mask)):
        if not m or v==0: continue
        if best is None or abs(v)>abs(row[best]): best=i
    return best
def descriptor(rec):
    """Validate a palace/ledger descriptor. Plane must
    be one of planes6; candidate narwhal plane is a
    layer label, never a record plane until flipped."""
    tier=rec.get("tier","short"); plane=rec.get("plane","os")
    if tier not in TIERS: raise ValueError(f"tier {tier}")
    if plane not in PLANES:
        raise ValueError(f"plane {plane} not in planes6")
    row=list(rec.get("row",[1000]*DIM))
    mask=rec.get("mask")
    if mask is not None and len(mask)!=DIM:
        raise ValueError("mask dim64")
    return {"id":str(rec.get("id","rec"))[:64],"tier":tier,
            "plane":plane,"row":row,"mask":mask,
            "prev":str(rec.get("prev","0"*16))[:16]}
class NarwhalLayer:
    """Independent layer: anchor index over descriptors.
    Palace/ledger bodies stay where they live; this
    layer only touches anchors and recalls layers."""
    def __init__(self):
        self.index={}; self.deny_log=[]; self.prev="0"*16
    def _deny(self,path,reason):
        d={"path":path,"reason":reason}
        self.deny_log.append(d); return d
    def index_record(self,rec):
        d=descriptor(rec)
        mask=d["mask"] or [1]*DIM
        present=sum(1 for m in mask if m)
        a=anchor(d["row"],mask)
        if a is None:
            deny=self._deny(f"index.{d['id']}.anchor",
                "no present nonzero cell")
            return {"id":d["id"],"anchor":None,"ring":"held",
                    "cells_read":present,"present":present,
                    "allow":False,**deny}
        trits=junior_absmean(d["row"])
        s=score(trits,trits,mask); margin=s-GATE
        entry={"id":d["id"],"tier":d["tier"],"plane":d["plane"],
               "anchor":a,"sign":1 if d["row"][a]>0 else -1,
               "ring":ring_classify(margin),"score":s,
               "margin":margin,"prev":d["prev"],
               "layer_plane":CANDIDATE_PLANE}
        blob=json.dumps(entry,sort_keys=True,
            separators=(",",":")).encode()
        entry["close"]=hashlib.sha256(blob).hexdigest()[:16]
        self.index.setdefault(a,[]).append(entry)
        entry=dict(entry); entry["layer_depth"]=len(self.index[a])
        entry["cells_read"]=present; entry["present"]=present
        self.prev=entry["close"]
        return entry
    def recall(self,row,a=None):
        """Retouch one anchor cell; flipped/absent sign
        held and deny-logged, never silently etched."""
        if a is None: a=anchor(row)
        stack=self.index.get(a) or []
        if not stack:
            deny=self._deny(f"recall.{a}","no layer at anchor")
            return {"recalled":False,"anchor":a,"ring":"held",
                    "cells_read":0,"allow":False,**deny}
        top=stack[-1]
        sign=1 if row[a]>0 else (-1 if row[a]<0 else 0)
        if sign!=top["sign"] or sign==0:
            deny=self._deny(f"recall.{a}",
                "sign flipped or absent")
            return {"recalled":False,"anchor":a,"sign":sign,
                    "ring":"held","cells_read":1,
                    "layer_depth":len(stack),
                    "allow":False,**deny}
        return {"recalled":True,"anchor":a,"sign":sign,
                "ring":top["ring"],"id":top["id"],
                "tier":top["tier"],"plane":top["plane"],
                "layer_depth":len(stack),"cells_read":1}
    def layer(self,a):
        stack=self.index.get(a) or []
        return {"anchor":a,"layer_depth":len(stack),
                "ids":[e["id"] for e in stack],
                "rings":[e["ring"] for e in stack],
                "layer_plane":CANDIDATE_PLANE}
    def palace(self):
        tiers={t:0 for t in TIERS}; planes={p:0 for p in PLANES}
        total=0
        for stack in self.index.values():
            for e in stack:
                tiers[e["tier"]]+=1; planes[e["plane"]]+=1
                total+=1
        return {"records":total,"tiers":tiers,"planes":planes,
                "anchors":len(self.index),
                "candidate_plane":CANDIDATE_PLANE,
                "registry_flip":False}
    def ledger(self):
        closes=[e["close"] for stack in self.index.values()
                for e in stack]
        return {"records":len(closes),"tip":self.prev,
                "close_linked":True,"sha256_record":True,
                "trit256":"non-crypto candidate"}
def inventory():
    return {"schema":SCHEMA,"dim":DIM,"gate":GATE,
     "planes":list(PLANES),"candidate_plane":CANDIDATE_PLANE,
     "candidate_plane_index":7,"registry_flip":False,
     "tiers":list(TIERS),"rings":list(RINGS),"ops":list(OPS),
     "anchor":"single present max-magnitude, tie lowest",
     "recall_cells":1,"rescan_cells":DIM,"independent":True,
     "phase_decides":False,"weights_absent":True,
     "train":False,"synthetic":True,"junior_svd":JUNIOR_SVD,
     "flags":dict(FLAGS),"git":False}
def _check_clean(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k in ("personal","legal_name","places"):
                raise ValueError("personal key")
            _check_clean(v)
    elif isinstance(obj,(list,tuple)):
        for v in obj: _check_clean(v)
    elif isinstance(obj,float):
        raise ValueError("float refused")
    elif isinstance(obj,bool):
        raise ValueError("bool refused")
def script(steps):
    if not isinstance(steps,(list,tuple)) or len(steps)>MAX_STEPS:
        raise ValueError("bounded steps")
    for st in steps:
        if not isinstance(st,dict): raise ValueError("step dict")
        _check_clean(st)
        op=st.get("op")
        if op in REFUSED: raise ValueError(f"refused op {op}")
        if op not in OPS: raise ValueError(f"unknown op {op}")
    layer=NarwhalLayer(); receipts=[]; prev="0"*16
    etched=photon=held=0
    for st in steps:
        op=st["op"]; rec={"op":op,"prev":prev}
        if op=="index":
            r=layer.index_record(st); rec.update(r)
            if r.get("allow") is False: held+=1
            elif r["ring"]=="etched": etched+=1
            elif r["ring"]=="photon": photon+=1
            else: held+=1
        elif op=="recall":
            row=list(st.get("row",[1000]+[0]*(DIM-1)))
            r=layer.recall(row,st.get("anchor")); rec.update(r)
            if r["recalled"]: etched+=1
            else: held+=1
        elif op=="layer":
            rec.update(layer.layer(st.get("anchor",0)))
            etched+=1
        elif op=="ring":
            margin=int(st.get("margin",0))
            rec.update(margin=margin,
                ring=ring_classify(margin,st.get("phase")),
                phase=st.get("phase"),phase_decides=False)
            if margin>0: etched+=1
            elif margin==0: photon+=1
            else: held+=1
        elif op=="palace":
            rec.update(layer.palace()); etched+=1
        elif op=="ledger":
            rec.update(layer.ledger()); etched+=1
        elif op=="status":
            rec.update(weights_absent=True,train=False,
                candidate_plane=CANDIDATE_PLANE,
                registry_flip=False,synthetic=True,git=False)
            etched+=1
        else:
            rec.update(note=str(st.get("note",""))[:120])
            etched+=1
        blob=json.dumps(rec,sort_keys=True,
            separators=(",",":")).encode()
        rec["close"]=hashlib.sha256(blob).hexdigest()[:16]
        prev=rec["close"]; receipts.append(rec)
    return {"receipts":receipts,"etched":etched,"photon":photon,
     "held":held,"denominator":len(steps),
     "deny_log":layer.deny_log,"silent_deny":0,
     "weights_absent":True,"train":False,"close":prev,
     "flags":dict(FLAGS)}
def _synthetic_rec(i):
    row=[((i*31+j*17)%2001)-1000 if (i+j)%3 else 0
         for j in range(DIM)]
    return {"id":f"syn{i}","tier":TIERS[i%3],
            "plane":PLANES[i%6],"row":row}
def bench(n=400,passes=4):
    """Synthetic: index n palace/ledger descriptors once,
    recall passes-1 retouches at 1 cell each vs full
    rescan DIM every pass. Denominator kept."""
    layer=NarwhalLayer()
    etched=photon=held=0; touch_cells=0; recalled=0
    for i in range(n):
        rec=_synthetic_rec(i)
        r=layer.index_record(rec); touch_cells+=r["cells_read"]
        if r.get("allow") is False or r["ring"]=="held": held+=1
        elif r["ring"]=="etched": etched+=1
        else: photon+=1
        for _ in range(passes-1):
            q=layer.recall(rec["row"],r["anchor"])
            touch_cells+=q["cells_read"]
            if q["recalled"]: recalled+=1
    rescan_cells=n*passes*DIM
    steps=[{"op":"index","id":"a","tier":"short","plane":"os"},
     {"op":"index","id":"b","tier":"long","plane":"vault"},
     {"op":"recall","anchor":0},{"op":"layer","anchor":0},
     {"op":"ring","margin":0},{"op":"palace"},
     {"op":"ledger"},{"op":"status"},
     {"op":"note","note":"narwhal layer"}]
    r=script(steps)
    rec=dict(inventory(),n=n,passes=passes,etched=etched,
        photon=photon,held=held,denominator=n,
        recalled=recalled,recall_denominator=n*(passes-1),
        touch_cells=touch_cells,rescan_cells=rescan_cells,
        saved_cells=rescan_cells-touch_cells,
        efficiency_milli=(rescan_cells*1000)//touch_cells
            if touch_cells else 0,
        anchors=len(layer.index),
        max_layer_depth=max((len(s) for s in
            layer.index.values()),default=0),
        palace=layer.palace(),ledger=layer.ledger(),
        script_etched=r["etched"],script_photon=r["photon"],
        script_held=r["held"],
        script_denominator=r["denominator"],
        deny_logged=len(r["deny_log"]),silent_deny=0)
    blob=json.dumps(rec,sort_keys=True,
        separators=(",",":")).encode()
    rec["close"]=hashlib.sha256(blob).hexdigest()[:16]
    return rec
if __name__=="__main__":
    print(json.dumps(bench(),sort_keys=True))
