"""StudyRAG: stateless FastAPI with per-user accounts, Redis storage and hosted embeddings."""
import base64, contextvars, hashlib, hmac, json, os, random, re, secrets, time, urllib.request, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from openai import OpenAI
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
FAST = os.getenv("LLM_FAST_MODEL", MODEL)
EMB = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
EMB_DIM = int(os.getenv("EMBED_DIM", "1024"))   # 128-2048 for this model; 0 = model default
RERANK = os.getenv("RERANK", "1") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "nvidia/nemotron-3.5-rerank-1b")
SIG = f"{EMB}:{EMB_DIM}:t"   # vectors from a different model or size are never mixed
MIN_COSINE = float(os.getenv("MIN_COSINE", "0.30"))
THINK = os.getenv("NVIDIA_THINKING", "0") == "1"
SUMMARY_CHARS = int(os.getenv("SUMMARY_CHARS", "14000"))   # text per summarising call
MAX_FILE = int(float(os.getenv("MAX_FILE_MB", "50")) * 1048576)         # largest single file a user may add
MAX_ACCOUNT = int(float(os.getenv("MAX_ACCOUNT_MB", "50")) * 1048576)   # total size of uploaded files per account (the index may use up to 3x this)
mb = lambda b: f"{b / 1048576:.1f} MB"
RURL = os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL")
RTOK = os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN")

SECRET = os.getenv("AUTH_SECRET", "")
UID = contextvars.ContextVar("uid")
k = lambda *p: "u:" + UID.get() + ":" + ":".join(map(str, p))   # every key is scoped to the signed-in user

def sign(uid):
    body = f"{uid}.{int(time.time()) + 7 * 86400}"
    return body + "." + hmac.new(SECRET.encode(), body.encode(), "sha256").hexdigest()

def verify(token):
    try:
        uid, exp, sig = token.split(".")
        good = hmac.compare_digest(sig, hmac.new(SECRET.encode(), f"{uid}.{exp}".encode(), "sha256").hexdigest())
        return uid if good and int(exp) > time.time() else None
    except Exception:
        return None

async def auth(request: Request):
    if not SECRET: raise HTTPException(500, "AUTH_SECRET is not set on the server.")
    uid = verify(request.cookies.get("session", ""))
    if not uid: raise HTTPException(401, "Please sign in.")
    UID.set(uid)
    return uid

app = FastAPI(title="StudyRAG")

@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    import traceback; traceback.print_exc()
    return JSONResponse({"detail": f"Server error: {type(exc).__name__}: {str(exc)[:200]}"}, status_code=500)

@app.get("/api/health")
def health_check():
    """Public setup check: reports which pieces are configured and reachable (no secrets)."""
    out = {"embed_model": EMB, "embed_dim": EMB_DIM or "default", "auth_secret": bool(SECRET), "nvidia_key": bool(os.getenv("NVIDIA_API_KEY")), "redis_configured": bool(RURL and RTOK)}
    try: R(["PING"]); out["redis"] = "ok"
    except HTTPException as e: out["redis"] = str(e.detail)[:120]
    try: embed(["ping"], "query"); out["embeddings"] = "ok"
    except HTTPException as e: out["embeddings"] = str(e.detail)[:200]
    try:
        rerank("ping", [{"text": "alpha"}, {"text": "beta"}], strict=True); out["rerank"] = "ok" if RERANK else "off"
    except Exception as e: out["rerank"] = f"unavailable ({type(e).__name__}); search still works without it"
    return out
api = APIRouter(prefix="/api", dependencies=[Depends(auth)])
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.getenv("NVIDIA_API_KEY", ""), timeout=50)
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
STOP = set("a an the of and or to in on for with is are was were be been being what which who whom how why when where does do did this that these those it its as by at from can into than then there their they you your we our about between me my please could would tell us".split())
tok = lambda t: [w for w in re.findall(r"\w+", t.lower()) if w not in STOP]

# ---------- storage (Upstash Redis over REST) ----------
def R(*cmds):
    if not RURL:
        raise HTTPException(500, "Storage not configured. Set the Redis REST URL and token environment variables.")
    req = urllib.request.Request(RURL.rstrip("/") + "/pipeline", json.dumps([[str(x) for x in c] for c in cmds]).encode(),
                                 {"Authorization": f"Bearer {RTOK}", "Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=20))
    except Exception as e:
        raise HTTPException(502, f"Storage error: {e}")
    for o in out:
        if "error" in o: raise HTTPException(502, f"Storage error: {o['error']}")
    return [o["result"] for o in out]

_cs = {}
def load():
    """Load this user's docs + vectors. Cached per warm instance, refreshed when the user's 'ver' counter changes."""
    c = _cs.setdefault(UID.get(), {"ver": "__none__"})
    ver = R(["GET", k("ver")])[0]
    if c["ver"] == ver: return c
    flat = R(["HGETALL", k("docs")])[0] or []
    docs = {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat), 2)}
    keys = [(d, n) for d, m in docs.items() for n in range(m["parts"])]
    parts = R(*[["GET", k("chunks", d, n)] for d, n in keys]) if keys else []
    chunks, vecs = [], []
    for (d, n), p in zip(keys, parts):
        if not p: continue
        p = json.loads(p)
        if p.get("m") != SIG: continue   # embedded with a different model: skip instead of mixing
        vecs.append(np.frombuffer(base64.b64decode(p["v"]), dtype="float16").reshape(-1, p["d"]).astype("float32"))
        chunks += [{**x, "doc": d} for x in p["c"]]
    imgs = R(*[["GET", k("imgs", d)] for d in docs]) if docs else []
    c.update(vocab={w for x in chunks for w in tok(x["text"])}, ver=ver, docs=docs, imgs={d: json.loads(x) for d, x in zip(docs, imgs) if x}, chunks=chunks, M=np.vstack(vecs) if vecs else None,
             BM=BM25Okapi([tok(x["text"]) for x in chunks]) if chunks else None)
    return c

def bump(): R(["INCR", k("ver")])

# ---------- embeddings & ingestion ----------
def clean(t):
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]", " ", t).encode("utf-8", "ignore").decode("utf-8", "ignore")
    return re.sub(r"[ \t]+", " ", t).strip()[:6000] or "."

def embed(texts, kind):
    out = []
    for i in range(0, len(texts), 16):
        try:
            r = client.embeddings.create(model=EMB, input=[clean(t) for t in texts[i:i + 16]], encoding_format="float",
                                         extra_body={"input_type": kind})
        except Exception as e:
            code = getattr(e, "status_code", None)
            if code in (404, 410):
                raise HTTPException(502, f"The embedding model '{EMB}' is no longer available from NVIDIA. Set the EMBED_MODEL environment variable to a current embedding model.")
            raise HTTPException(502, f"Embedding error ({code or 'network'}): {str(e)[:300]}")
        out += [d.embedding for d in r.data]
    v = np.array(out, dtype="float32")
    if EMB_DIM and v.shape[1] > EMB_DIM: v = v[:, :EMB_DIM]   # the model supports shortening vectors from the end
    return v / np.linalg.norm(v, axis=1, keepdims=True)

HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+\S.{0,80}|(?i:module|unit|chapter|section|part)\s*[-\u2013]?\s*(?:\d+|[IVX]+)\b.{0,80}|[A-Z0-9][A-Z0-9 ,&()/:\u2013\-]{3,70})$")

PARENT = re.compile(r"(?i)^(module|unit|chapter|section|part)\b|^[A-Z0-9][A-Z0-9 ,&()/:\u2013\-]{3,70}$")

def cut(s, size):
    """Split an over-long line at spaces instead of in the middle of a word."""
    out = []
    while len(s) > size:
        i = s.rfind(" ", 0, size)
        i = i if i > size * 0.5 else size
        out.append(s[:i].strip()); s = s[i:].strip()
    return out + [s] if s else out

def chunk(text, size=1000):
    """Structure-aware passages: lines and sentences stay whole, each passage carries its section heading."""
    units, heading, lines, fresh = [], "", [], False
    for line in re.sub(r"[ \t]+", " ", text).split("\n"):
        line = line.strip()
        if not line: continue
        if lines and line[0].islower() and not lines[-1].endswith((".", "!", "?", ":", ";")): lines[-1] += " " + line   # re-join wrapped lines
        else: lines.append(line)
    for line in lines:
        if len(line) <= 90 and not line.endswith((".", ",", ";", ":")) and HEADING.match(line):
            heading = f"{heading} \u203a {line}" if fresh and PARENT.match(heading) else line   # keep "Module 3" when "3.1 ..." follows directly
            fresh = True
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            units += [(piece, heading) for piece in cut(sent, size)]
            fresh = False
    out, cur, h = [], [], ""
    def flush():
        body = "\n".join(cur)
        if len(body) > 25: out.append(f"{h}\n{body}" if h else body)
    for u, uh in units:
        if cur and (uh != h or sum(len(x) + 1 for x in cur) + len(u) > size):   # never mix two sections in one passage
            flush()
            cur = cur[-1:] if len(cur[-1]) <= size * 0.25 and uh == h else []
        if not cur: h = uh
        cur.append(u)
    if cur: flush()
    return out

# ---------- retrieval & LLM ----------
def jaccard(a, b):
    A, B = set(tok(a)), set(tok(b))
    return len(A & B) / max(1, len(A | B))

def rerank(query, items, strict=False):
    """Re-score candidates with the hosted reranker. Any failure keeps the original order."""
    if not RERANK or len(items) < 2: return items
    try:
        req = urllib.request.Request(f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking",
            json.dumps({"model": RERANK_MODEL, "query": {"text": clean(query)[:1000]}, "passages": [{"text": clean(c["text"])} for c in items], "truncate": "END"}).encode(),
            {"Authorization": f"Bearer {os.getenv('NVIDIA_API_KEY', '')}", "Content-Type": "application/json", "Accept": "application/json"})
        rows = sorted(json.load(urllib.request.urlopen(req, timeout=12))["rankings"], key=lambda r: -r["logit"])
        return [{**items[r["index"]], "rr": float(r["logit"])} for r in rows]
    except Exception:
        if strict: raise
        return items

def retrieve(query, k=6, doc_ids=None, use_rerank=True):
    """Hybrid search (meaning + keywords, rank-fused) -> optional rerank -> drop near-duplicates."""
    S = load()
    if S["M"] is None: return [], 0.0
    idx = [i for i, c in enumerate(S["chunks"]) if not doc_ids or c["doc"] in doc_ids]
    if not idx: return [], 0.0
    cos = S["M"][idx] @ embed([query], "query")[0]
    kw = S["BM"].get_scores(tok(query))[idx]
    score = np.zeros(len(idx))
    for w, arr in ((1.0, cos), (0.7, kw)):
        for rank, j in enumerate(np.argsort(-arr)[:40]): score[j] += w / (60 + rank)
    pool = [{**S["chunks"][idx[j]], "cos": float(cos[j])} for j in np.argsort(-score)[:max(k * 3, 18)]]
    if use_rerank: pool = rerank(query, pool)
    out = []
    for c in pool:
        if all(jaccard(c["text"], o["text"]) < 0.8 for o in out): out.append(c)
        if len(out) == k: break
    return out, float(cos.max())

SUMMARY_ASK = re.compile(r"\b(summar\w*|sumar\w*|main (ideas?|points?|topics?)|key (points?|ideas?|takeaways?|concepts?)|overview|outline|recap|tl;?dr|(whole|entire|full) (document|file|unit|module|chapter))\b|about (this|the) (document|file|unit|module|chapter)", re.I)
ROMAN = {"1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi", "7": "vii", "8": "viii", "9": "ix", "10": "x"}
SUM_SYS = ("You write clear study summaries using ONLY the material given. Start with a one-sentence overview. Then cover each major topic under a short bold heading "
           "with 2-5 bullet points (definitions, key terms, numbers, how things relate). End with 'Key takeaways' (3-5 bullets). "
           "Cite page numbers like (p.5) where the material shows them. Never add outside facts. Use Markdown; write formulas in $...$.")
MAP_SYS = "Summarise this part of a document as dense bullet points. Keep definitions, key terms, numbers, lists and the page labels. Use only the text given."

GENERIC = {"unit", "module", "chapter", "section", "part", "document", "documents", "file", "files", "pdf", "whole", "entire", "full", "all", "everything", "study", "material", "notes",
           "main", "idea", "ideas", "point", "points", "key", "takeaway", "takeaways", "concept", "concepts", "overview", "outline", "recap", "tldr", "topic", "topics",
           "give", "write", "make", "brief", "short", "detailed", "quick", "explain", "describe", "list", "i", "need", "want", "like", "pls"}

def whole_document(query):
    """True for 'summarise the unit / the main ideas'. 'Key points of NVMe' is a topic question and is not."""
    if not SUMMARY_ASK.search(query): return False
    names = {w for m in load()["docs"].values() for w in tok(m["name"].rsplit(".", 1)[0])}
    rest = {w for w in tok(query) if not re.match(r"su?mmar|sumar", w) and w not in GENERIC and w not in names and not w.isdigit() and w not in ROMAN.values()}
    return not rest

def summary_scope(query, doc_ids):
    """Chunks to summarise: the named file, else the named unit/module/chapter, else everything selected."""
    S = load()
    squash = lambda t: re.sub(r"[\W_]+", "", t.lower())
    named = [d for d, m in S["docs"].items() if (not doc_ids or d in doc_ids) and len(squash(m["name"].rsplit(".", 1)[0])) >= 3 and squash(m["name"].rsplit(".", 1)[0]) in squash(query)]
    docs = named or [d for d in S["docs"] if not doc_ids or d in doc_ids]
    sel = [c for c in S["chunks"] if c["doc"] in docs]
    m = re.search(r"\b(module|unit|chapter|section|part)\s*[-#:]?\s*(\d+|[ivx]+)\b", query, re.I)
    if m and not named:
        kw, num = m.group(1), m.group(2).lower()
        same = {num, ROMAN.get(num, num)} | {n for n, r in ROMAN.items() if r == num}
        mine = re.compile(rf"(?im)^\s*{kw}\s*[-\u2013#:]?\s*({'|'.join(map(re.escape, same))})\b")
        other = re.compile(rf"(?im)^\s*{kw}\s*[-\u2013#:]?\s*(\d+|[ivx]+)\b")
        spans = []
        for i, c in enumerate(sel):
            if mine.search(c["text"]):
                end = next((j for j in range(i + 1, len(sel)) if other.search(sel[j]["text"]) and not mine.search(sel[j]["text"])), len(sel))
                spans.append((sum(len(x["text"]) for x in sel[i:end]), i, end))
        if spans:   # the longest match is the real chapter, not a line in the contents page
            _, i, end = max(spans)
            sel = sel[i:end]
    return sel

def pick_even(chunks, budget):
    if sum(len(c["text"]) for c in chunks) <= budget: return chunks
    f, acc, out = budget / sum(len(c["text"]) for c in chunks), 1.0, []
    for c in chunks:
        acc += f
        if acc >= 1: out.append(c); acc -= 1
    return out

def summarize(question, chunks):
    docs = load()["docs"]
    chunks = pick_even(chunks, SUMMARY_CHARS * 6)
    groups, cur, n = [], [], 0
    for c in chunks:
        if cur and n + len(c["text"]) > SUMMARY_CHARS: groups.append(cur); cur, n = [], 0
        cur.append(c); n += len(c["text"])
    if cur: groups.append(cur)
    body = lambda g: "\n\n".join(f'[{docs[c["doc"]]["name"]} p.{c["page"]}]\n{c["text"]}' for c in g)
    if len(groups) == 1:
        return ask(SUM_SYS, f"Request: {question}\n\nMaterial:\n{body(groups[0])}", 2200), chunks
    with ThreadPoolExecutor(max_workers=len(groups)) as ex:
        parts = list(ex.map(lambda g: ask(MAP_SYS, body(g), 900, FAST), groups))
    merged = "\n\n".join(f"Part {i + 1}:\n{t}" for i, t in enumerate(parts))
    return ask(SUM_SYS, f"Request: {question}\n\nSummaries of each part, in document order:\n{merged}", 2200), chunks

def summary_sources(chunks, k=8):
    docs = load()["docs"]
    step = max(1, len(chunks) // k)
    return [{"n": i + 1, "doc": docs[c["doc"]]["name"], "page": c["page"], "text": c["text"][:350], "score": 1.0} for i, c in enumerate(chunks[::step][:k])]

def ctx_block(hits):
    d = load()["docs"]
    return "\n\n".join(f'[{i+1}] ({d[c["doc"]]["name"]}, p.{c["page"]})\n{c["text"]}' for i, c in enumerate(hits))

def ask(system, user, max_tokens=1800, model=None, timeout=None, note_cut=False):
    try:
        c = client.with_options(timeout=timeout) if timeout else client
        r = c.chat.completions.create(model=model or MODEL, max_tokens=max_tokens, temperature=0.3, top_p=0.95,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            extra_body={"chat_template_kwargs": {"enable_thinking": THINK}})
        text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
        if note_cut and r.choices[0].finish_reason == "length": text += "\n\n_(The answer reached its length limit. Ask me to continue.)_"
        return text
    except Exception as e:
        if "timed out" in str(e).lower(): raise HTTPException(504, "The model took too long to write that answer. Ask for a shorter version or for one part at a time.")
        raise HTTPException(502, f"AI service error: {e}")

# How long should the answer be? Follows the wording of the question.
LONG_ASK = re.compile(r"\b(long|detailed|in[- ]depth|comprehensive|elaborate|thorough|extensive|lengthy|big|full)\b[^.?!]{0,25}\b(answers?|explanations?|responses?|essay|write[- ]?up|report|notes?)\b|\bin (full )?detail\b|\bexplain (it )?(fully|thoroughly|in depth)\b|\bessay\b|\bstep[- ]by[- ]step\b", re.I)
SHORT_ASK = re.compile(r"\b(briefly|short answer|in short|one line|one sentence|in a sentence|tl;?dr|quick answer|concise|in brief|2-?3 sentences)\b", re.I)
WORDS = re.compile(r"\b(\d{2,4})\s*(?:-|to)?\s*(?:\d{2,4}\s*)?words?\b", re.I)

def answer_style(q):
    """(instruction for the model, max tokens, passages to retrieve)"""
    m = WORDS.search(q)
    if m:
        n = int(m.group(1))
        return f"Write about {n} words, well organised.", min(4000, int(n * 1.7) + 150), 10 if n >= 400 else 6
    if LONG_ASK.search(q):
        return ("Write a thorough, well-organised answer of roughly 900-1300 words. Use headings, cover every relevant point in the passages "
                "(definitions, how it works, examples, formulas, comparisons) and finish with a short summary."), 3000, 10
    if SHORT_ASK.search(q): return "Answer in 2-4 sentences.", 400, 4
    return "Give a complete, clear answer; go into more depth when the question needs it.", 1800, 6

def needs_rewrite(question, history):
    unknown = set(tok(question)) - load()["vocab"] - IMG_WORDS
    return bool(history) or bool(LONG_ASK.search(question) or SHORT_ASK.search(question) or WORDS.search(question)) or any(len(w) > 1 and not w.isdigit() for w in unknown)

def rewrite(question, history):
    """Turn the request into a clean search query: resolve follow-ups, expand abbreviations, drop 'long answer' style words."""
    if not needs_rewrite(question, history): return question
    docs = ", ".join(m["name"] for m in load()["docs"].values())[:300]
    convo = "\n".join(f'{m["role"]}: {m["content"][:400]}' for m in history[-6:])
    try:
        out = ask("Rewrite the user's request as one standalone search query for a document search. Resolve pronouns using the conversation, expand abbreviations using the "
                  "document names, and remove any instructions about answer length or format (such as 'long answer' or 'in a table'). Output only the query.",
                  f"Documents: {docs}\n{('Conversation:' + chr(10) + convo + chr(10)) if convo else ''}Request: {question}", 80, FAST)
        return out.strip().strip('"') or question
    except HTTPException:
        return question

# ---------- monitoring ----------
def log(rec): R(["LPUSH", k("log"), json.dumps(rec)], ["LTRIM", k("log"), 0, 79])
def read_log(n=80): return [json.loads(x) for x in R(["LRANGE", k("log"), 0, n - 1])[0]]   # newest first
def save_log(L): R(["DEL", k("log")], ["RPUSH", k("log"), *[json.dumps(r) for r in L]]) if L else None
def state():
    s = R(["GET", k("agent")])[0]
    return json.loads(s) if s else {"alerts": [], "canary": None, "last_run": None, "report": ""}

def parse_json(t):
    m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}

def judge(rec):
    try:
        j = parse_json(ask("You audit a RAG system. Reply with JSON only: "
                           '{"faithfulness":0-1,"relevance":0-1,"issue":"one short sentence or empty"}. '
                           "faithfulness = every claim is supported by the context. relevance = the answer addresses the question.",
                           f"Question: {rec['q']}\n\nContext:\n{rec['ctx']}\n\nAnswer:\n{rec['answer']}", 200, FAST))
        rec.update(faithfulness=j.get("faithfulness"), relevance=j.get("relevance"), issue=j.get("issue", ""))
    except HTTPException as e:
        rec["issue"] = f"judge failed: {e.detail}"
    rec.pop("ctx", None)

def canary(n=3):
    ch = load()["chunks"]
    if not ch: return None
    hits, rows = 0, []
    for c in random.sample(ch, min(n, len(ch))):
        q = ask("Write one specific question that is answered by the passage. Output only the question.", c["text"], 80, FAST).strip()
        found = c["id"] in [h["id"] for h in retrieve(q, 6)[0]]
        hits += found; rows.append({"q": q, "found": found})
    return {"recall": hits / len(rows), "n": len(rows), "rows": rows, "ts": now()}

def health():
    L = read_log(); ev = [r for r in L if r.get("faithfulness") is not None]
    avg = lambda k: round(sum(float(r[k]) for r in ev) / len(ev), 2) if ev else None
    lat = sorted(r["latency_ms"] for r in L if r.get("latency_ms"))
    S = load()
    return {"queries": len(L), "faithfulness": avg("faithfulness"), "relevance": avg("relevance"),
            "p95_ms": lat[max(int(len(lat) * .95) - 1, 0)] if lat else None,
            "no_answer_rate": round(sum(r.get("no_match", False) for r in L) / len(L), 2) if L else None,
            "errors": sum(1 for r in L if r.get("error")), "docs": len(S["docs"]), "chunks": len(S["chunks"])}

def agent_cycle(diagnose=False):
    alerts, st = [], state()
    add = lambda sev, msg, fix: alerts.append({"severity": sev, "message": msg, "fix": fix, "ts": now()})
    S = load()
    empty = [d["name"] for k, d in S["docs"].items() if not any(c["doc"] == k for c in S["chunks"])]
    if empty: add("warning", f"Documents with no searchable text: {', '.join(empty)}", "Likely scanned images. Run OCR and re-upload.")
    L = read_log(); pend = [r for r in L if r.get("ctx") and r.get("faithfulness") is None][:2]
    for r in pend: judge(r)
    if pend: save_log(L)
    h = health()
    try: st["canary"] = canary()
    except HTTPException as e: add("critical", f"Canary test could not run: {e.detail}", "Check NVIDIA_API_KEY and network access.")
    c = st["canary"]
    if c and c["recall"] < 0.6: add("critical", f"Retrieval recall is {c['recall']:.0%} on self-tests.", "Check for noisy documents or tune MIN_COSINE.")
    elif c and c["recall"] < 0.8: add("warning", f"Retrieval recall is {c['recall']:.0%} on self-tests.", "Review recent failed questions.")
    if h["faithfulness"] is not None and h["faithfulness"] < 0.75: add("critical", f"Answer faithfulness is {h['faithfulness']}: answers may contain unsupported claims.", "Check retrieved passages for flagged questions.")
    if h["no_answer_rate"] and h["no_answer_rate"] > 0.4: add("warning", f"{h['no_answer_rate']:.0%} of questions found nothing relevant.", "Users may be asking about topics that are not uploaded.")
    if h["p95_ms"] and h["p95_ms"] > 15000: add("warning", f"Slow responses (p95 {h['p95_ms']/1000:.1f}s).", "Use a faster LLM_MODEL.")
    if h["errors"]: add("warning", f"{h['errors']} recent requests failed.", "See the interaction log.")
    st.update(alerts=alerts, last_run=now())
    if diagnose:
        worst = sorted([r for r in read_log() if r.get("faithfulness") is not None], key=lambda r: float(r["faithfulness"]) + float(r["relevance"] or 0))[:5]
        st["report"] = ask("You are an SRE for a RAG study app. Write a short diagnosis: what is healthy, what is failing, the likely root cause, and 3 concrete fixes. Plain text, no markdown headers.",
                           json.dumps({"health": h, "canary": c, "alerts": alerts, "worst": [{k: r.get(k) for k in ("q", "standalone", "top_cos", "faithfulness", "relevance", "issue")} for r in worst]}), 700)
    R(["SET", k("agent"), json.dumps(st)]); return st

# ---------- API ----------
def docs_now():
    flat = R(["HGETALL", k("docs")])[0] or []
    return {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat), 2)}

def used_files(): return sum(d.get("size", 0) for d in docs_now().values())
def stored_bytes(): return sum(d.get("bytes", 0) for d in docs_now().values())

class Start(BaseModel):
    name: str
    size: int = 0

class Part(BaseModel):
    id: str
    n: int
    pages: list[dict]

@api.post("/ingest/start")
def ingest_start(b: Start):
    name = b.name.strip()[:200]
    if not re.search(r"\.(pdf|docx|txt|md)$", name, re.I): raise HTTPException(400, "Supported files: PDF, DOCX, TXT, MD")
    if b.size > MAX_FILE: raise HTTPException(413, f"{name} is {mb(b.size)}. The limit is {mb(MAX_FILE)} per file.")
    used = used_files()
    if used + b.size > MAX_ACCOUNT:
        raise HTTPException(413, f"Not enough space: {name} is {mb(b.size)} and you have {mb(max(0, MAX_ACCOUNT - used))} left of {mb(MAX_ACCOUNT)}. Delete some files first.")
    did = uuid.uuid4().hex[:8]
    R(["HSET", k("docs"), did, json.dumps({"name": name, "chunks": 0, "parts": 0, "bytes": 0, "size": b.size, "added": now()})])
    return {"id": did}

@api.post("/ingest/part")
def ingest_part(b: Part):
    m = R(["HGET", k("docs"), b.id])[0]
    if not m: raise HTTPException(404, "Upload session not found. Please upload again.")
    m = json.loads(m)
    if b.n != m["parts"]: raise HTTPException(409, "Upload parts arrived out of order. Please upload again.")
    items, total = [], 0
    for pg in b.pages:
        t = str(pg.get("t", "")); total += len(t)
        if total > 150000: raise HTTPException(413, "Upload part too large.")
        items += [(int(pg.get("p", 1)), c) for c in chunk(t)]
    if items:
        vecs = embed([c for _, c in items], "passage")
        cs = [{"id": uuid.uuid4().hex[:8], "page": p, "text": c} for p, c in items]
        payload = json.dumps({"c": cs, "d": int(vecs.shape[1]), "m": SIG, "v": base64.b64encode(vecs.astype("float16").tobytes()).decode()})
        if stored_bytes() + len(payload) > MAX_ACCOUNT * 3: raise HTTPException(413, "Index storage limit reached. Delete some files first.")
        R(["SET", k("chunks", b.id, m["parts"]), payload])
        m.update(parts=m["parts"] + 1, chunks=m["chunks"] + len(items), bytes=m["bytes"] + len(payload))
        R(["HSET", k("docs"), b.id, json.dumps(m)])
    return {"parts": m["parts"], "chunks": m["chunks"]}

@api.post("/ingest/finish/{did}")
def ingest_finish(did: str):
    m = R(["HGET", k("docs"), did])[0]
    if not m: raise HTTPException(404, "Upload session not found.")
    if json.loads(m)["chunks"] == 0:
        drop_doc(did)
        raise HTTPException(400, "No readable text found. Scanned PDFs need OCR first.")
    bump()
    return {"ok": True}

def drop_doc(did):
    m = R(["HGET", k("docs"), did])[0]
    if not m: return
    figs = json.loads(R(["GET", k("imgs", did)])[0] or "[]")
    R(*[["DEL", k("chunks", did, n)] for n in range(json.loads(m)["parts"])], *[["DEL", k("img", did, f["id"])] for f in figs],
      ["DEL", k("imgs", did)], ["HDEL", k("docs"), did], ["INCR", k("ver")])

class Img(BaseModel):
    id: str
    page: int
    caption: str = ""
    w: int = 0
    h: int = 0
    data: str

@api.post("/ingest/image")
def ingest_image(b: Img):
    m = R(["HGET", k("docs"), b.id])[0]
    if not m: raise HTTPException(404, "Upload session not found.")
    m = json.loads(m)
    if len(b.data) > 600000: raise HTTPException(413, "Figure too large.")
    try: raw = base64.b64decode(b.data, validate=True)
    except Exception: raise HTTPException(400, "Bad figure data.")
    if raw[:3] != b"\xff\xd8\xff": raise HTTPException(400, "Only JPEG figures are accepted.")
    figs = json.loads(R(["GET", k("imgs", b.id)])[0] or "[]")
    if len(figs) >= 80: raise HTTPException(413, "Too many figures in one file.")
    if stored_bytes() + len(b.data) > MAX_ACCOUNT * 3: raise HTTPException(413, "Index storage limit reached. Delete some files first.")
    fid = uuid.uuid4().hex[:8]
    figs.append({"id": fid, "page": b.page, "cap": clean(b.caption)[:300], "w": b.w, "h": b.h})
    m.update(bytes=m["bytes"] + len(b.data), images=len(figs))
    R(["SET", k("img", b.id, fid), b.data], ["SET", k("imgs", b.id), json.dumps(figs)], ["HSET", k("docs"), b.id, json.dumps(m)])
    return {"images": len(figs)}

@api.get("/img/{did}/{fid}")
def get_img(did: str, fid: str):
    if not (re.fullmatch(r"[0-9a-f]{8}", did) and re.fullmatch(r"[0-9a-f]{8}", fid)): raise HTTPException(404, "Figure not found.")
    d = R(["GET", k("img", did, fid)])[0]
    if not d: raise HTTPException(404, "Figure not found.")
    return Response(content=base64.b64decode(d), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

IMG_ASK = re.compile(r"\b(images?|pictures?|pics?|diagrams?|figures?|illustrations?|charts?|photos?|screenshots?|schematics?)\b", re.I)
IMG_WORDS = {"image", "images", "picture", "pictures", "pic", "pics", "diagram", "diagrams", "figure", "figures", "illustration", "illustrations",
             "chart", "charts", "photo", "photos", "screenshot", "screenshots", "schematic", "schematics", "show", "give", "display"}

def pick_figures(query, hits, limit=3):
    """Figures on the same page as a top passage, plus figures whose nearby text matches the question."""
    S, qt, found = load(), set(tok(query)) - IMG_WORDS, []
    pages = {}
    for rank, h in enumerate(hits[:6]):
        pages.setdefault((h["doc"], h["page"]), 3.0 / (1 + rank))
    for d, figs in S["imgs"].items():
        for f in figs:
            overlap = len(qt & set(tok(f.get("cap", ""))))
            page_score = pages.get((d, f["page"]), 0)
            if (page_score and (not qt or overlap or not f.get("cap"))) or (overlap and overlap >= min(2, len(qt))):   # a figure on the right page must also match the question's words
                found.append((page_score + overlap, d, f))
    return [{"url": f"/api/img/{d}/{f['id']}", "doc": S["docs"][d]["name"], "page": f["page"], "caption": f.get("cap", "")}
            for _, d, f in sorted(found, key=lambda x: -x[0])[:limit]]

@api.get("/usage")
def usage():
    used = used_files()
    return {"used": used, "limit": MAX_ACCOUNT, "max_file": MAX_FILE, "label": f"{mb(used)} of {mb(MAX_ACCOUNT)} used"}

@api.get("/docs")
def docs(): return [{"id": did, **m} for did, m in docs_now().items()]

@api.delete("/docs/{did}")
def delete(did: str):
    drop_doc(did)
    return {"ok": True}

class Chat(BaseModel):
    question: str
    history: list[dict] = []
    doc_ids: list[str] = []

@api.post("/chat")
def chat(req: Chat):
    t0 = time.time()
    if not load()["chunks"]: raise HTTPException(400, "Upload a document first.")
    wide = bool(SUMMARY_ASK.search(req.question))
    if whole_document(req.question):
        sel = summary_scope(req.question, req.doc_ids)
        if sel:
            answer, used = summarize(req.question, sel)
            log({"id": uuid.uuid4().hex[:8], "ts": now(), "q": req.question, "standalone": req.question, "top_cos": 1.0, "n_hits": len(used), "answer": answer, "latency_ms": int((time.time() - t0) * 1000)})
            return {"images": [], "answer": answer, "sources": summary_sources(used)}
    style, max_tok, k = answer_style(req.question)
    sq = rewrite(req.question, req.history)
    hits, top = retrieve(sq, max(k, 12 if wide else 0), req.doc_ids)
    relevant = top >= MIN_COSINE or bool(hits and hits[0].get("rr", -99) > 0)
    rec = {"id": uuid.uuid4().hex[:8], "ts": now(), "q": req.question, "standalone": sq, "top_cos": round(top, 3), "n_hits": len(hits)}
    if not relevant:
        wants, figs = False, []
        answer, rec["no_match"], hits = "I couldn't find anything about that in your documents. Try rephrasing, or upload material that covers it.", True, []
    else:
        ctx = ctx_block(hits)
        wants = bool(IMG_ASK.search(req.question))
        figs = pick_figures(sq, hits) if wants else []
        note = "\n\nThe app will show figure(s) from the same page(s) below your answer. You may refer to 'the figure shown below', but do not describe what a figure looks like." if figs else ""
        answer = ask("You are a precise study tutor. Answer ONLY using the numbered context passages. Cite every claim with the passage number in square brackets, like [1] or [2] (never a bare number). "
                     "Write formulas in LaTeX between $ ... $ (inline) or $$ ... $$ (display). Use Markdown tables with | separators when comparing items. "
                     "Prefer the most specific passage; if passages disagree, say so. If the context only partly answers, say what is missing. Never use outside knowledge. Answer in the language of the question. " + style,
                     f"Context:\n{ctx}\n\nQuestion: {req.question}{note}", max_tok, timeout=56 if max_tok > 2000 else None, note_cut=True)
        rec["ctx"] = ctx[:1200]   # kept so the monitor can judge this answer on its next run
    if wants and not figs and hits: answer += "\n\n_No figures were found next to the matching passages in your documents._"
    rec.update(answer=answer, latency_ms=int((time.time() - t0) * 1000))
    log(rec)
    d = load()["docs"]
    return {"images": figs, "answer": answer, "sources": [{"n": i + 1, "doc": d[c["doc"]]["name"], "page": c["page"], "text": c["text"][:350], "score": round(c["cos"], 2)} for i, c in enumerate(hits)]}

class Study(BaseModel):
    mode: str
    topic: str = ""
    doc_ids: list[str] = []

PROMPTS = {"summary": "Write a structured study summary with short headings and bullet points of the key ideas.",
           "quiz": "Write 6 multiple-choice questions (A-D) that test understanding, then an answer key with one-line explanations.",
           "flashcards": "Create 10 flashcards. Format each as 'Q: ...' then 'A: ...' on the next line."}

@api.post("/study")
def study(req: Study):
    if req.mode not in PROMPTS: raise HTTPException(400, "Unknown mode")
    if req.mode == "summary" and not req.topic:
        sel = summary_scope("", req.doc_ids)
        if sel: return {"result": summarize("Summarise the main ideas of the material.", sel)[0]}
    hits, _ = retrieve(req.topic or "main concepts, definitions and key facts", 14, req.doc_ids, use_rerank=bool(req.topic))
    if not hits: raise HTTPException(400, "Upload a document first.")
    return {"result": ask("You are a study assistant. Use ONLY the provided material.",
                          f"Material:\n{ctx_block(hits)}\n\nTask: {PROMPTS[req.mode]}" + (f" Focus on: {req.topic}" if req.topic else ""), 2500)}

@api.get("/monitor")
def monitor():
    return {"health": health(), "agent": state(), "recent": [{k: v for k, v in r.items() if k != "ctx"} for r in read_log(25)], "interval": 86400}

@api.post("/monitor/run")
def monitor_run():
    try: agent_cycle(diagnose=True)
    except HTTPException as e: return {"running": False, "pct": 100, "step": "Failed", "error": e.detail}
    return {"running": False, "pct": 100, "step": "Complete", "error": None}

@api.get("/monitor/progress")
def monitor_progress(): return {"running": False, "pct": 100, "step": "Complete", "error": None}

@api.post("/monitor/reindex")
def monitor_reindex(): bump(); return {"ok": True}

# ---------- app page (served only to signed-in users) ----------
PAGES = Path(__file__).resolve().parent / "pages"
NOSTORE = {"Cache-Control": "no-store"}

@app.get("/")
@app.get("/index.html")
def home(request: Request):
    if not SECRET or not verify(request.cookies.get("session", "")):
        return RedirectResponse("/login.html", status_code=302, headers=NOSTORE)
    return HTMLResponse((PAGES / "index.html").read_text(encoding="utf-8"), headers=NOSTORE)

@app.get("/login")
@app.get("/login.html")
def login_page(request: Request):
    if SECRET and verify(request.cookies.get("session", "")):
        return RedirectResponse("/", status_code=302, headers=NOSTORE)
    return HTMLResponse((PAGES / "login.html").read_text(encoding="utf-8"), headers=NOSTORE)

# ---------- accounts & sessions ----------
def pw_hash(pw, salt): return hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()

class Cred(BaseModel):
    email: str
    password: str

def start_session(resp: Response, uid):
    resp.set_cookie("session", sign(uid), httponly=True, secure=True, samesite="lax", max_age=7 * 86400, path="/")

@app.post("/api/auth/signup")
def signup(c: Cred, resp: Response):
    if not SECRET: raise HTTPException(500, "AUTH_SECRET is not set on the server.")
    email = c.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email): raise HTTPException(400, "Enter a valid email address.")
    if len(c.password) < 8: raise HTTPException(400, "Password must be at least 8 characters.")
    uid, salt = uuid.uuid4().hex, secrets.token_bytes(16)
    rec = {"id": uid, "salt": salt.hex(), "hash": pw_hash(c.password, salt), "created": now()}
    if not R(["HSETNX", "users", email, json.dumps(rec)])[0]: raise HTTPException(409, "An account with this email already exists.")
    R(["SET", f"email:{uid}", email])
    start_session(resp, uid)
    return {"email": email}

@app.post("/api/auth/login")
def login(c: Cred, resp: Response):
    if not SECRET: raise HTTPException(500, "AUTH_SECRET is not set on the server.")
    email = c.email.strip().lower()
    raw = R(["HGET", "users", email])[0]
    rec = json.loads(raw) if raw else None
    if not rec or not hmac.compare_digest(rec["hash"], pw_hash(c.password, bytes.fromhex(rec["salt"]))):
        raise HTTPException(401, "Invalid email or password.")
    start_session(resp, rec["id"])
    return {"email": email}

@app.post("/api/auth/logout")
def logout(resp: Response):
    resp.delete_cookie("session", path="/")
    return {"ok": True}

@api.get("/auth/me")
def me(): return {"email": R(["GET", f"email:{UID.get()}"])[0]}

@api.delete("/auth/account")
def delete_account(resp: Response):
    """Permanently remove this user's account, documents, vectors and logs."""
    uid = UID.get()
    for d in list(docs_now()): drop_doc(d)
    email = R(["GET", f"email:{uid}"])[0]
    R(["DEL", k("docs"), k("ver"), k("log"), k("agent"), f"email:{uid}"], ["HDEL", "users", email or ""])
    resp.delete_cookie("session", path="/")
    return {"ok": True}

app.include_router(api)
