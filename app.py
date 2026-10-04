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

PROMPT = """You are completing a customer security questionnaire for a company.
Answer ONLY using the numbered policy excerpts below. Start with Yes, No, or Partial, then one or two short sentences. Cite excerpts like [1].
If the excerpts do not clearly answer the question, reply exactly: NOT_FOUND

Excerpts:
{src}

Question: {q}
Answer:"""

def auth(k):
    if not k or not hmac.compare_digest(k, KEY):
        raise HTTPException(401, "Invalid access key")

def answer(q):
    if not INDEX.exists():
        return "", "Needs human", 0.0, ""
    hits = rag.search(q, k=4, index=INDEX)
    top = max((s for _, s in hits), default=0)
    if top < rag.MIN_SCORE:
        return "", "Needs human", top, ""
    src = "\n\n".join(f"[{i}] ({c['source']}, {c['loc']})\n{c['text']}" for i, (c, _) in enumerate(hits, 1))
    r = requests.post(rag.OLLAMA_URL, json={"model": rag.LLM_MODEL, "stream": False, "options": {"temperature": 0},
                      "prompt": PROMPT.format(src=src, q=q)}, timeout=300)
    text = r.json()["response"].strip()
    if "NOT_FOUND" in text:
        return "", "Needs human", top, ""
    refs = "; ".join(f"[{i}] {c['source']} {c['loc']}" for i, (c, _) in enumerate(hits, 1))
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
        ws.cell(ws.max_row, 3).fill = PatternFill("solid", fgColor="C6EFCE" if r[2] == "Drafted" else "FFC7CE")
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
