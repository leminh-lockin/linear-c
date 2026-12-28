"""English passages from arXiv abstracts (metadata is CC0). python -m lc.arxiv   -> data/arxiv_{train,val,test}.jsonl

Split by first submission date in 2026: train January to October, val November, test December. One request at a time, 3.5 s apart.
"""
import hashlib, json, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from .runs import ROOT

A = "{http://www.w3.org/2005/Atom}"
SLICES = {"train": [f"2026{m:02d}{d}" for m in range(1, 11) for d in ("03", "17")], "val": ["20261103", "20261117"], "test": ["20261201", "20261212"]}


def clean(s):
    """Printable ASCII with single spaces, or None when more than 1% of the characters had to go."""
    s = re.sub(r"\s+", " ", s).strip(); t = s.translate({0x2019: "'", 0x2018: "'", 0x201c: '"', 0x201d: '"', 0x2013: "-", 0x2014: "-"})
    u = re.sub(r" +", " ", re.sub(r"[^\x20-\x7e]", "", t)).strip()
    return u if len(u) >= 700 and len(t) - len(u) <= 0.01 * len(t) else None


def fetch(day):
    """One slice, kept on disk so that a failure never means asking arXiv twice for the same thing."""
    f = ROOT / f"data/raw_{day}.json"
    if not f.exists(): f.write_text(json.dumps(download(day))); time.sleep(3.5)
    return json.loads(f.read_text())


def download(day, n=1000):
    q = urllib.parse.urlencode(dict(search_query=f"submittedDate:[{day}0000 TO {day[:6]}282359]", start=0, max_results=n, sortBy="submittedDate", sortOrder="ascending"))
    for wait in (0, 20, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request("https://export.arxiv.org/api/query?" + q, headers={"User-Agent": "python-research-script"}), timeout=120) as r: root = ET.fromstring(r.read())
            e = root.findall(A + "entry")
            if e: return [(x.find(A + "id").text.rsplit("/", 1)[1], x.find(A + "published").text[:10], x.find(A + "summary").text) for x in e]
        except Exception as err: print(day, "retry:", type(err).__name__, err, flush=True)
    raise SystemExit(f"arXiv gave nothing for {day}")


def main():
    seen = set()
    (ROOT / "data").mkdir(exist_ok=True)
    for split in ("test", "val", "train"):  # a duplicate stays in the later split, so train never holds a test text
        rows = []
        for day in SLICES[split]:
            for i, date, s in fetch(day):
                t = clean(s); lo, hi = {"train": ("2026-01", "2026-10"), "val": ("2026-11",) * 2, "test": ("2026-12",) * 2}[split]
                if t is None or not lo <= date[:7] <= hi: continue
                keys = {i.split("v")[0], hashlib.sha256(re.sub(r"\W", "", t.lower())[:200].encode()).hexdigest()}
                if keys & seen: continue
                seen |= keys; rows.append(dict(id=i, date=date, text=t))
            print(split, day, len(rows), flush=True)
        (ROOT / f"data/arxiv_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__": main()
