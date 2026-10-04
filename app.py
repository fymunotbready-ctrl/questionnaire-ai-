"""Security Questionnaire Autopilot. Run: python -m uvicorn app:app --port 8000
Set your key: export APP_KEY=your-long-secret   (default: change-me)"""
import os, csv, io, re, uuid, threading, hmac
from pathlib import Path
import requests, openpyxl
from openpyxl.styles import PatternFill, Font, Alignment
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import FileResponse
import rag

app = FastAPI()
KEY = os.environ.get("APP_KEY", "change-me")
POL = Path("data/policies"); POL.mkdir(parents=True, exist_ok=True)
OUT = Path("data/out"); OUT.mkdir(parents=True, exist_ok=True)
INDEX = Path("data/index.pkl")
JOBS = {}

VERDICT = """Policy evidence:
{ev}

Question: {q}

Based ONLY on the evidence, answer with exactly one word: Yes, No, Partial, or Unknown.
Use Unknown if the evidence does not directly answer the question.
Answer:"""

SENT_MIN = float(os.environ.get("SENT_MIN", "0.5"))

def auth(k):
    if not k or not hmac.compare_digest(k, KEY):
        raise HTTPException(401, "Invalid access key")

def llm(prompt):
    """Local only: all inference runs on this machine via Ollama. No outside API."""
    r = requests.post(rag.OLLAMA_URL, json={"model": rag.LLM_MODEL, "stream": False,
                      "options": {"temperature": 0, "num_predict": 6}, "prompt": prompt}, timeout=300)
    return r.json()["response"].strip()

def answer(q):
    if not INDEX.exists():
        return "", "Needs human", 0.0, ""
    hits = rag.search(q, k=4, index=INDEX)
    if not hits or max(s for _, s in hits) < rag.MIN_SCORE:
        return "", "Needs human", 0.0, ""
    # sentence-level evidence: the answer text is quoted verbatim from the policy
    sents = []
    for c, _ in hits:
        for t in re.split(r"(?<=[.!?])\s+|\n+", c["text"]):
            if len(t.split()) >= 5:
                sents.append((t.strip(), f"{c['source']} {c['loc']}"))
    if not sents:
        return "", "Needs human", 0.0, ""
    emb = rag.embedder()
    qv = emb.encode([q], normalize_embeddings=True)[0]
    sv = emb.encode([t for t, _ in sents], normalize_embeddings=True)
    sims = sv @ qv
    order = sims.argsort()[::-1][:2]
    top = float(sims[order[0]])
    if top < SENT_MIN:
        return "", "Needs human", top, ""
    ev = [sents[i] for i in order if sims[i] >= SENT_MIN]
    verdict = llm(VERDICT.format(ev="\n".join(f"- {t}" for t, _ in ev), q=q)).split()
    word = re.sub(r"[^A-Za-z]", "", verdict[0]).capitalize() if verdict else "Unknown"
    if word not in {"Yes", "No", "Partial"}:
        return "", "Needs human", top, ""
    text = f"{word}. " + " ".join(t for t, _ in ev)
    refs = "; ".join(dict.fromkeys(r for _, r in ev))
    return text, "Drafted", top, refs

def parse(name, data):
    if name.lower().endswith(".csv"):
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig", "ignore"))))
    else:
        ws = openpyxl.load_workbook(io.BytesIO(data), read_only=True).active
        rows = [[("" if c is None else str(c)) for c in r] for r in ws.iter_rows(values_only=True)]
    if not rows: return []
    head = [h.lower() for h in rows[0]]
    col = next((i for i, h in enumerate(head) if "question" in h or "control" in h or "requirement" in h), 0)
    return [r[col].strip() for r in rows[1:] if len(r) > col and len(r[col].strip()) > 5]

def run(job, questions):
    res = []
    for q in questions:
        try: a, st, conf, refs = answer(q)
        except Exception as e: a, st, conf, refs = f"Error: {e}", "Needs human", 0.0, ""
        res.append((q, a, st, round(conf, 2), refs)); job["done"] += 1
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Answers"
    ws.append(["Question", "Answer", "Status", "Confidence", "Sources"])
    for c in ws[1]: c.font = Font(bold=True)
    for r in res:
        ws.append(list(r))
        ws.cell(ws.max_row, 3).fill = PatternFill("solid", fgColor={"Drafted": "C6EFCE", "Review": "FFEB9C"}.get(r[2], "FFC7CE"))
    for col, w in zip("ABCDE", (50, 60, 14, 12, 40)): ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    f = OUT / f"{job['id']}.xlsx"; wb.save(f)
    job.update(rows=[dict(q=r[0], a=r[1], status=r[2], conf=r[3], src=r[4]) for r in res], finished=True)

@app.get("/")
def home(): return FileResponse("index.html")

@app.get("/api/policies")
def policies(x_key: str = Header(None)):
    auth(x_key); return sorted(p.name for p in POL.iterdir())

@app.post("/api/policies")
async def add_policies(files: list[UploadFile] = File(...), x_key: str = Header(None)):
    auth(x_key)
    for f in files:
        n = re.sub(r"[^\w.\- ]", "_", Path(f.filename).name)
        if Path(n).suffix.lower() not in {".pdf", ".txt", ".md"}: raise HTTPException(400, f"Unsupported: {n}")
        (POL / n).write_bytes(await f.read())
    return {"chunks": rag.ingest(POL, INDEX)}

@app.delete("/api/policies/{name}")
def del_policy(name: str, x_key: str = Header(None)):
    auth(x_key); (POL / Path(name).name).unlink(missing_ok=True); rag.ingest(POL, INDEX); return {"ok": True}

@app.post("/api/questionnaire")
async def questionnaire(file: UploadFile = File(...), x_key: str = Header(None)):
    auth(x_key)
    qs = parse(file.filename, await file.read())
    if not qs: raise HTTPException(400, "No questions found. Use a column named 'Question'.")
    job = {"id": uuid.uuid4().hex[:10], "total": len(qs), "done": 0, "finished": False, "rows": []}
    JOBS[job["id"]] = job
    threading.Thread(target=run, args=(job, qs), daemon=True).start()
    return {"id": job["id"], "total": len(qs)}

@app.get("/api/job/{jid}")
def job(jid: str, x_key: str = Header(None)):
    auth(x_key)
    j = JOBS.get(jid)
    if not j: raise HTTPException(404)
    return j

@app.get("/api/download/{jid}")
def download(jid: str, key: str = ""):
    auth(key)
    f = OUT / f"{re.sub(r'[^a-f0-9]', '', jid)}.xlsx"
    if not f.exists(): raise HTTPException(404)
    return FileResponse(f, filename="questionnaire_answers.xlsx")
