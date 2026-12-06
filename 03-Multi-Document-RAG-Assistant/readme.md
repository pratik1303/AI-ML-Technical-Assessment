# Multi-Document RAG Assistant

Upload multiple PDF reports and ask questions in natural language. Answers are grounded in the documents, cite file and page, refuse when the information is missing, and support follow-up questions.

Sample data: five Microsoft annual reports (FY2021-FY2025), from <https://www.microsoft.com/en-us/investor/annual-reports>.


## Demo

### 1. Cited answer with source references

![Cited answer](screenshots/cited_answer.png)

### 2. Follow-up question and comparison

![Follow-up comparison](screenshots/followup_comparison.png)

### 3. Unanswerable question and refusal

![Unanswerable question](screenshots/unanswerable_refusal.png)

## Features
- Multi-PDF upload with page-level metadata
- Hybrid retrieval (embeddings + BM25) with fiscal-year-aware filtering
- Follow-up questions resolved into standalone search queries
- Citations built from retrieved chunk metadata (file and PDF page number)
- Refusal when the documents don't contain the answer
- Streamlit UI showing the retrieved passages and the rewritten query

## Architecture
```
PDFs -> PyMuPDF (per page) -> chunks (1000 chars, 200 overlap, with source/year/page)
     -> MiniLM embeddings -> FAISS index  (+ BM25 index)

Question -> Gemini rewrites to standalone query (uses chat history)
         -> year detection -> hybrid search (dense + BM25, fused with RRF)
         -> similarity threshold check
         -> Gemini answers from context only, citing [S#] IDs
         -> IDs mapped back to file + page in code
```

## Tech stack
Python, Streamlit, PyMuPDF, LangChain text splitter (splitter only), sentence-transformers `all-MiniLM-L6-v2`, FAISS, rank_bm25, Gemini API (google-genai).

## Setup
```
pip install -r requirements.txt
cp .env.example .env     # add GEMINI_API_KEY, GEMINI_MODEL, GEMINI_FALLBACK_MODEL
# download the reports (link above) into data/, named like msft_fy2024.pdf
python ingest.py         # builds index.faiss and index.json
streamlit run app.py
```
Uploaded files must include `fyYYYY` in the filename (used for year-aware retrieval).

## Design decisions
- **Plain Python, not a LangChain chain:** each stage (extract, chunk, embed, retrieve, rewrite, generate) is separate and easy to debug.
- **Local embeddings:** Gemini is only called for query rewriting and answering, which keeps within free-tier rate limits.
- **Page-level chunking:** a chunk never crosses a page, so every citation is exact. Page numbers are PDF page indices, not printed page numbers.
- **Year-aware retrieval:** the reports repeat much of their text across years, so plain top-k mixed years. Detecting the year and retrieving per year fixed this.
- **Hybrid search:** dense retrieval alone ranked some answers at 30-90. Adding BM25 improved exact-term matching. k was raised to 16 because answers sat at ranks ~10-16 where the question wording differed from the report's.
- **Query rewriting:** resolves follow-ups and converts wording into report terminology. It runs on every question. The original question is also searched, and results are merged.
- **Citations from code:** the model cites `[S#]` IDs, and the app maps them to file and page, so it can't invent sources.
- **Refusal:** a prompt rule (`NOT_FOUND`) plus a weak similarity threshold (0.35). Scores overlapped between answerable and unanswerable questions, so the threshold only filters clearly off-topic queries and the prompt does most of the work.
- **Reliability:** 30 s timeout, fallback model, retries, and a friendly error message in the UI.

## Evaluation
38 questions in `ground_truth.csv`: 17 basic, 5 cross-year, 8 follow-up turns (4 pairs), 4 document-identification, 4 unanswerable. The expected answers were drafted from the reports with LLM assistance and have not all been independently verified against the PDFs. Run with `python evaluation.py`; per-question details are in `results.csv`. The numbers below come from a single run (0 failed requests).

**How the metrics are computed**
- *Correct:* the answer contains the expected figure or phrase (ignoring `$`, commas and case). Unanswerable questions count as correct when the bot refuses.
- *Retrieval hit:* the expected figure appears in at least one retrieved chunk from the expected report.
- *Citation correct:* the expected figure appears in a chunk the answer actually cites.
- Page numbers are not part of the ground truth, so neither check compares pages.

| Metric | All | Tuned (33) | Held-out (5) |
|---|---|---|---|
| Answerable correct | 27/30 | 22/25 | 5/5 |
| Unanswerable refused | 4/4 | 4/4 | n/a |
| Retrieval hit | 0.83 (25/30) | 0.80 (20/25) | 1.00 |
| Citation correct | 0.90 (27/30) | 0.88 (22/25) | 1.00 |
| Avg latency (s) | 3.4 | 3.4 | 3.3 |

The 30 graded answerable questions exclude the 4 document-identification questions, which are read by hand. Latency covers two Gemini calls (rewrite + answer) and may include retries.

| Category | Correct |
|---|---|
| Basic | 16/17 |
| Cross-year | 4/5 |
| Follow-up | 7/8 |
| Unanswerable | 4/4 |
| Document-id (manual review) | 2/4 |

**Reading the results**
- None of the three incorrect answers contained a wrong figure: one was a refusal and two gave a growth statement without the requested number. They are not formatting mismatches.
- Retrieval hit is understated. In 3 of the 5 misses ("And the year before?" follow-ups for net income, operating income and revenue), the ground-truth row lists the first turn's report as the expected source, while the correct figure lives in the previous year's report. The bot retrieved and cited the right report, and the answers were graded correct. I left the file as run, so the reported 0.83 stands; correcting those labels would give 28/30 (0.93). The 2 genuine retrieval misses are the FY2024 Gaming rows below.
- The tuning choices (k, threshold, prompts) were made while looking at the 33 tuned questions, so those scores are optimistic. The 5 held-out questions are all single-figure lookups, the easiest type, so 5/5 says little about harder questions.
- With 38 questions, one question moves a score by about 3 points. Results are from one run, and one failed question (cloud growth) passed on every later manual re-run, so outputs are not fully deterministic. The tables report the first full run only. I did not measure repeat rates.

### Failure analysis
| Question | What happened | Likely cause (not verified in the index) | Next step |
|---|---|---|---|
| Gaming revenue FY2024 | Answered "increased $6.0 billion or 39%" from the MD&A (p.33); the $21,503M figure was never retrieved | The figure sits in a segment table; the MD&A text ranks higher | Table-aware chunking or a reranker |
| Gaming revenue FY2024 (follow-up "And in FY2024?") | Same answer and same page; the rewritten query matched the basic question | Same as above | Same |
| Microsoft Cloud revenue growth FY2023 to FY2025 | Refused, although the FY2025 figure ($168.9B) was in the retrieved chunks (top score 0.77) | Generation-stage refusal, probably because the FY2023 side was missing from the context; intermittent | Search each year separately; prompt to give a partial answer |
| "Which report first uses 'generative'?" and "...first mentions 'Copilot'?" | Both refused (top scores 0.44 and 0.36) | Semantic search can't answer "first appearance across reports"; the rewrite added noise words | Exact-term search over each report in year order |

The other two document-identification questions were answered correctly (Activision Blizzard: FY2022; Azure AI Foundry: FY2025), though the Foundry answer was only a filename with citations.

## Limitations
- Scanned PDFs are not supported (no OCR).
- Financial tables are extracted as plain text, so figures can separate from their labels. This is the likely cause of the FY2024 Gaming misses.
- "First report that mentions X" questions need cross-document comparison and are unreliable (2/4 correct).
- Years in questions are read as fiscal years ("in 2024" means FY2024).
- Filenames must contain `fyYYYY`.
- Multi-year questions send many chunks to the LLM, which raises latency and token use.
- The threshold is a weak safeguard, as scores overlap across question types.
- The evaluation set is small, mostly written by one person and run once. It checks that the expected figure or phrase appears; it does not grade answer quality or completeness.
- Some answers repeat the same citation (for example `p.49, p.49`).

## Future work
Cross-encoder reranking, table-aware chunking, an exact-term route for "first mention" questions, OCR for scanned files, incremental indexing for new uploads, repeated-run evaluation, and a larger, independently written test set.
