"""Prototype: unit-normalising, context-scored numeric extractor (drop-in candidate for Model1Hybrid._extract_*)."""
import re
NUM=r"(\d+(?:\.\d+)?)"
_UNITS=[(r"\b(kilobytes?|kibibytes?|kbytes?|kb)\b","kb"),(r"\b(megabytes?|mebibytes?|mbytes?|mb)\b","mb"),
        (r"\b(gigabytes?|gibibytes?|gbytes?|gb)\b","gb"),(r"\b(milliseconds?|millisecs?|msecs?|ms)\b","ms")]
def normalize(text):
    t=re.sub(r"(?<=\d),(?=\d{3}\b)","",text.lower())
    t=re.sub(r"(\d)\s*[×]\s*",r"\1x ",t)
    for pat,rep in _UNITS: t=re.sub(r"(?<=\d)\s*"+pat,rep and " "+rep,t)
    t=re.sub(r"(\d)\s*/\s*(item|request|image|file|message|job|op|operation)",r"\1 per \2",t)
    return t
MEM_W=r"memory|ram\b|working[- ]?set|working memory|resident|footprint|in-flight|inflight|active|concurrent (?:operation|job|item|task|request)|per concurrent"
PAY_W=r"payload|moving|moved|per operation|per op\b|per query|per job|per task|data|input|per unit|each unit|crossing|carries|carrying|arrives?|units? of|transfer|block|image|picture|frame|size|each item|per item|item is|items are|per message|per request|sized"
LAT_W=r"latency|response|deadline|within|under|no more than|target|budget|sla|p9\d|end-to-end|turnaround|respond"
def _clause(t,i,j):
    a=max(t.rfind(".",0,i),t.rfind(";",0,i),t.rfind(",",0,i)); b=[x for x in (t.find(".",j),t.find(";",j),t.find(",",j)) if x!=-1]
    return t[a+1:(min(b) if b else len(t))]
def _nearest(clause,pos,pat):
    best=None
    for m in re.finditer(pat,clause):
        d=min(abs(m.start()-pos),abs(m.end()-pos)); best=d if best is None or d<best else best
    return best
_STRONG_MEM=re.compile(r"^\s*(?:of\s+)?(?:\w+\s+){0,2}?(?:working\s+)?(?:memory|ram)\b")
_STRONG_PAY=re.compile(r"^\s*(?:\w+\s+){0,1}?(?:moving|moved|crossing|transferred|transmitted)\b")
def _gap(m_start,m_end,k_start,k_end):
    return max(0,k_start-m_end,m_start-k_end)
def _nearest_span(clause,s,e,pat):
    best=None
    for k in re.finditer(pat,clause):
        d=_gap(s,e,k.start(),k.end()); best=d if best is None or d<best else best
    return best
def size_fields(text):
    t=normalize(text); cands=[]
    for m in re.finditer(NUM+r"\s*(kb|mb|gb)\b",t):
        v=float(m.group(1)); u=m.group(2); mb=v*{"kb":1/1024,"mb":1,"gb":1024}[u]
        cl=_clause(t,m.start(),m.end()); off=t.find(cl) if cl in t else 0
        s0=m.start()-off; e0=m.end()-off
        tail=t[m.end():m.end()+32]
        dm=_nearest_span(cl,s0,e0,MEM_W); dp=_nearest_span(cl,s0,e0,PAY_W)
        if _STRONG_MEM.search(tail): role="mem"; dm=-1
        elif _STRONG_PAY.search(tail): role="pay"
        elif dm is not None and (dp is None or dm<=dp): role="mem"
        elif dp is not None: role="pay"
        else: role="mem" if u=="gb" else "pay"
        cands.append([role,dm,v*{"kb":1,"mb":1024,"gb":1048576}[u],mb])
    mems=[c for c in cands if c[0]=="mem"]
    if len(mems)>1:
        keep=min(mems,key=lambda c:(c[1] if c[1] is not None else 1e9))
        for c in mems:
            if c is not keep: c[0]="pay"
    mem=next((c[3] for c in cands if c[0]=="mem"),None); pay=next((c[2] for c in cands if c[0]=="pay"),None)
    return mem,pay
def latency_ms(text):
    t=normalize(text)
    for m in re.finditer(NUM+r"\s*(ms|seconds?|secs?|s)\b(?!\s*(?:per|each|every|/))",t):
        cl=_clause(t,m.start(),m.end())
        if m.group(2)=="ms": 
            if not re.search(r"every|interval|each\s+\d",cl): return float(m.group(1))
        elif re.search(LAT_W,cl) and not re.search(r"every\s+"+NUM,cl): return float(m.group(1))*1000
    return None
def concurrency(text):
    t=normalize(text)
    for p in (r"concurrency\s*(?:of\s*)?"+NUM, NUM+r"\s+(?:concurrent|in-flight|parallel)"):
        m=re.search(p,t)
        if m: return int(round(float(m.group(1))))
    return None
_W={"twice":2.0,"double":2.0,"triple":3.0,"thrice":3.0,"quadruple":4.0}
def burst_factor(text,base_rate=None):
    t=normalize(text)
    B=r"(?:burst|spike|surge|peak|jump|flash)\w*"
    m=re.search(NUM+r"\s*(?:x|times)\b(?:\s+(?:the|its|our))?\s*(?:\w+\s+){0,3}?(?:rate|average|normal|baseline|steady|usual|load|traffic|volume|level)?",t)
    if m and re.search(B,t): return float(m.group(1))
    m=re.search(r"\b(twice|double|triple|thrice|quadruple)\b",t)
    if m and re.search(B,t): return _W[m.group(1)]
    if base_rate:
        m=re.search(B+r"[^.]{0,45}?(?:up to|to|of|at|reach\w*|as high as|as much as)\s*(?:about|around|roughly)?\s*"+NUM+r"\s*(?:\w+\s+){0,2}?(?:per\s*second|/s|/sec|rps|each second)",t)
        if m and float(m.group(1))>base_rate: return round(float(m.group(1))/base_rate,3)
    return None
