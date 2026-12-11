# Version-Aware Upgrade Assistant

Ask what changed in scikit-learn between releases and get an answer that cites the exact changelog entries, with PR links. Covers versions 1.3 to 1.5.

The point of the project is not the chat box. It is retrieval that respects **versions** (an old entry is not a current one), answers that are **checkable** (every claim cites a record), and **measurement**: the design choices below were tested against a hand-labeled question set.

## How it works

```
changelog .rst files -> split into releases -> split into entries -> validated records
                                                                          |
question -> hybrid retrieval (dense + keyword, version filter) -> top records -> LLM -> cited answer or refusal
```

1. **Ingestion.** Three changelog files from a pinned scikit-learn tag are cut into 9 releases and 396 entries. Each entry becomes a validated record: version, kind (fix, API, feature, ...), code names it mentions, PR numbers and link, section heading. Two exact repeats collapse into one record, leaving **394 records**.
2. **Stable IDs.** An entry's ID is a hash of its version and raw text, not its position, so improving the parser never silently re-points the golden questions.
3. **Retrieval.** Dense embeddings (`BAAI/bge-small-en-v1.5`) and BM25 keyword search, merged with reciprocal rank fusion. The version filter runs **before** ranking, so ineligible records never take a slot.
4. **Answering.** The top records go to a Gemini model, which must reply with JSON: whether it can answer, the answer, and the IDs it cites. Citations that were not actually retrieved are dropped, and an answer with no valid citation becomes a refusal.
5. **API.** FastAPI with `GET /health` and `POST /ask`. A failed model call returns 502 and is never reported as "not found".

## Results

Evaluated on a golden set of 8 questions (name, version-range, vague, breakage, out-of-scope, and list questions), labeled from the changelog before any search existed.

**Records found in the top 5, summed over the six scored questions (maximum 22):**

| Method | No headings | Heading on every record | Heading on unlabeled records only |
|---|---|---|---|
| Dense only | 16 | 15 | 16 |
| Keyword (BM25) only | 13 | 13 | 13 |
| **Hybrid** | **20** | 19 | 19 |

- **Hybrid beat dense-only by 3 to 4 records.** The two methods find different records: on a terse query (`GraphicalLassoCV changes`), dense found 1 of 3, BM25 found 3 of 3, and hybrid found 3 of 3.
- **Section headings matter for one kind of entry.** 38 list items (for example `- :class:cluster.KMeans in :pr:27179`) have no meaning without the heading above them ("Support for SciPy sparse arrays"). On the question that depends on them, dense retrieval found **1 of 30** without headings and **30 of 30** with them. On ordinary questions, headings changed results by at most one record, which is within noise at this sample size. The shipped rule attaches the heading only to unlabeled records.
- **The version filter helps.** On the range question, dense retrieval went from 3/4 unfiltered to 4/4 filtered (one data point).


## Design decisions

- **No vector database.** The whole index is a 394 x 384 NumPy array saved as `vectors.npy`, with the record IDs and the model name in `meta.json`. On my machine one run showed embedding a question and searching it took about 0.02 s, against about 3.5 s for the model call, so a faster index would save nothing noticeable. Exact search also avoids the small accuracy loss of approximate indexes. I would move to a vector database when brute-force scoring gets slow, or when I need incremental updates or several users. I have not benchmarked where that point is.
- **Rules over an LLM for parsing.** The changelog format is rigid, so regex parsing is cheaper, deterministic, and testable. Every parsing claim is checked against a count found a second way (for example 356 tagged bullets).


## Layout

```
src/upgrade_assistant/
  schemas/      record model, kind menu, ID and version validation
  ingestion/    changelog splitting, field extraction, record building
  storage/      embedding index
  retrieval/    dense search, BM25, hybrid fusion, version filter
  generation/   prompt, citation checks, refusal logic, Gemini client
  evaluation/   scoring
  api/          FastAPI app
data/golden/    hand-labeled questions (the most valuable file here)
scripts/        fetch, index, evaluate, ask
tests/unit/
