# evaluation.py
import re
import time
import pandas as pd
from vector_store import load_index, build_bm25
from rag_pipeline import answer_question, NOT_FOUND

COLS = ["heldout", "category", "question", "expected", "failed", "seconds", "query_used", "bot_answer",
        "sources", "top_score", "refused", "correct", "hit_all", "citation_ok", "review"]
PAUSE = 10        # seconds between questions (rate limits)
RETRIES = 1       # extra attempts before a question is marked failed
RETRY_WAIT = 20   # seconds to wait before a retry

# Loose matching: ignore $ and thousands commas, whitespace and case.
# "$72,361 million" matches "72,361"; "$168.9 billion" matches "168.9".
norm = lambda t: re.sub(r"[$,]", "", " ".join(str(t).split())).lower()

index, chunks = load_index()
bm25 = build_bm25(chunks)

df = pd.read_csv("ground_truth.csv", encoding="utf-8-sig")
missing = {"question", "answer", "category", "source_report"} - set(df.columns)
assert not missing, f"ground_truth.csv is missing columns: {missing}"
df["category"] = df["category"].astype(str).str.strip().str.lower()
df["group"] = df["category"].str.replace(r"\s*\(.*\)", "", regex=True).str.strip()
if "heldout" not in df:
    df["heldout"] = ""
df["heldout"] = df["heldout"].astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])
if "review" not in df:
    df["review"] = ""
df["review"] = df["review"].astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])


def ask(question, history):
    """Call the pipeline, retrying once on failure."""
    for attempt in range(RETRIES + 1):
        try:
            return answer_question(question, history, index, chunks, bm25)
        except Exception as e:
            print(f"  request error ({type(e).__name__}): {str(e)[:120]}")
            if attempt < RETRIES:
                time.sleep(RETRY_WAIT)
    return None


rows, history = [], []
for _, r in df.iterrows():
    if "turn 2" not in r["category"]:
        history = []

    # Grading key: use the CSV keyword; fall back to the first figure in the answer.
    # Rows flagged review=True, and document-id rows, are never auto-graded.
    manual = bool(r["review"]) or r["group"] == "document-id"
    key = r.get("keyword")
    if not isinstance(key, str) or not key.strip():
        found = re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+\s+billion", str(r["answer"]), flags=re.I)
        key = found[0] if found else None
    if manual:
        key = None

    m = re.fullmatch(r"FY(\d{4})", str(r["source_report"]).strip())
    src = f"msft_fy{m[1]}.pdf" if m else None

    row = {"heldout": r["heldout"], "category": r["group"], "question": r["question"],
           "expected": r["answer"], "failed": False}
    start = time.perf_counter()
    out = ask(r["question"], history)
    if out is None:
        row["failed"] = True
        rows.append(row)
        print("FAILED |", r["group"], "|", r["question"][:60])
        pd.DataFrame(rows, columns=COLS).to_csv("results.csv", index=False, encoding="utf-8-sig")
        time.sleep(PAUSE)
        continue

    refused = out["answer"] == NOT_FOUND
    row.update(seconds=round(time.perf_counter() - start, 1), query_used=out["query"],
               bot_answer=out["answer"], sources=out["sources"], refused=refused,
               top_score=max((x["score"] for x in out["results"]), default=None))
    history += [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": out["answer"]}]

    if r["group"] == "unanswerable":
        row["correct"] = refused
    elif key:
        hit = any(norm(key) in norm(x["text"]) and (src is None or x["source"] == src) for x in out["results"])
        cited = [x for x in out["results"] if (x["source"], x["page"]) in out["sources"]]
        row["hit_all"] = hit
        row["correct"] = (not refused) and norm(key) in norm(out["answer"])
        row["citation_ok"] = (not refused) and any(norm(key) in norm(x["text"]) for x in cited)
    else:
        row["review"] = True

    rows.append(row)
    print(row.get("correct"), "|", r["group"], "|", r["question"][:60])
    pd.DataFrame(rows, columns=COLS).to_csv("results.csv", index=False, encoding="utf-8-sig")
    time.sleep(PAUSE)

res = pd.DataFrame(rows, columns=COLS)
print("\nTotal questions:", len(res), "| failed requests:", int(res["failed"].sum()))
ok = res[~res["failed"].astype(bool)]


def summary(name, d):
    if d.empty:
        return
    ans = d[d["category"] != "unanswerable"]
    unans = d[d["category"] == "unanswerable"]
    graded = ans[ans["correct"].notna()]
    print(f"\n=== {name}: {len(d)} questions ===")
    print(f"Answerable correct:         {int(graded['correct'].astype(bool).sum())}/{len(graded)}")
    print(f"False refusals:             {int(ans['refused'].astype(bool).sum())}/{len(ans)}")
    print(f"Unanswerable refused:       {int(unans['correct'].astype(bool).sum())}/{len(unans)}")
    print(f"Retrieval hit (all chunks): {graded['hit_all'].astype(float).mean():.2f}")
    print(f"Citation correct:           {graded['citation_ok'].astype(float).mean():.2f}")
    print(f"Needs manual review:        {int(d['review'].notna().sum())}")
    print(f"Average latency (s):        {d['seconds'].mean():.1f}")


summary("All", ok)
summary("Tuned questions", ok[~ok["heldout"].astype(bool)])
summary("Held-out questions", ok[ok["heldout"].astype(bool)])
print("\nBy category (correct / total):")
print(ok[ok["correct"].notna()].groupby("category")["correct"].agg(lambda s: f"{int(s.astype(bool).sum())}/{len(s)}"))