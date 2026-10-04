"""Strict evidence picking: a sentence only counts if it contains the question's key terms.
Extra sentences are added only from the same policy section as the best match."""
import re

STOP = set("""the and for are you your our any does did have has had with that this there their they them what when
which where who whom how why can could should would will shall may might must not but also than then into onto over
under from about each every all some such been being was were its out per via off often timeframe within other
""".split())

def stem(w):
    for suf in ("ing", "ed", "ly", "ion"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    else:
        if w.endswith("s") and not w.endswith("ss") and len(w) > 4:
            w = w[:-1]
    return w[:-1] + "i" if w.endswith("y") else w

def stems(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in STOP}

def parse(text):
    """Yield (sentence, heading) in document order; headings look like 'Access control:'."""
    heading, out = "", []
    for t in re.split(r"(?<=[.!?])\s+|\n+", text):
        t = t.strip()
        if ":" in t[:70]:
            heading, t = (x.strip() for x in t.split(":", 1))
        if len(t.split()) >= 5:
            out.append((t, heading))
    return out

def pick(question, items, cov_min=0.3, max_sentences=2):
    """items: [(chunk_text, source_label)] -> (evidence [(sentence, label)], top_coverage)."""
    q = stems(question)
    if not q:
        return [], 0.0
    rows = []
    for text, label in items:
        for s, h in parse(text):
            own = len(q & stems(s)) / len(q)
            with_h = len(q & (stems(s) | stems(h))) / len(q)
            rows.append(dict(s=s, h=h, label=label, own=own, wh=with_h))
    if not rows:
        return [], 0.0
    best = max(rows, key=lambda r: r["own"])
    if best["own"] < cov_min:
        return [], best["own"]
    near = [r for r in rows if r is not best and r["label"] == best["label"] and r["h"] == best["h"]
            and r["wh"] >= cov_min and r["wh"] >= 0.45 * best["own"]]
    near.sort(key=lambda r: -r["wh"])
    ev = [best] + near[:max_sentences - 1]
    ev.sort(key=lambda r: rows.index(r))
    return [(r["s"], r["label"]) for r in ev], best["own"]
