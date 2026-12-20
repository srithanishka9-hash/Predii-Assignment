# Vehicle Specification Extraction (RAG over a service manual)

Extracts structured specifications (torque values, fluid capacities, part numbers) from an
automotive service manual PDF (2014 F-150 Workshop Manual, 852 pages) using retrieval + an LLM.
Text only; images and diagrams are ignored.

Query in, validated JSON/CSV out:

```json
{"component": "Brake caliper guide pin bolts", "spec_type": "Torque", "value": "37",
 "unit": "Nm", "alt_value": "27", "alt_unit": "lb-ft", "condition": "",
 "section": "SECTION 206-03: Front Disc Brake", "pages": [636]}
```

## Pipeline

| Stage | What it does | Tools |
|---|---|---|
| 1. Extract | Per page: detect tables first, then take body text only from outside table boxes. Each table keeps the nearest heading above it. Result: 852 pages, 306 tables. | PyMuPDF (`find_tables`, text blocks) |
| 2. Clean | Remove running headers/footers, dates, file paths, loose chart numbers; fix the `z ` bullet glyph; drop empty table rows/columns; classify each table as `torque`, `spec`, `part_number`, `diagnostic`, `numeric_chart`, `spec_like` or `other`. | regex |
| 3. Chunk | Text is split on numbered steps (max ~1000 chars). Every chunk starts with a context line `SECTION > content type > heading`. Tables give one chunk per row (`Description: ... \| Nm: 37 \| lb-ft: 27`), plus whole-table or row-group chunks. 3,205 chunks in total. | regex |
| 4. Index | Dense embeddings in FAISS plus BM25 keyword index, merged by reciprocal rank fusion. Chunks that contain specs get a small boost when the query looks like a spec question. | `BAAI/bge-small-en-v1.5`, FAISS, `rank-bm25` |
| 5. Rerank | Exact-match lookup for codes such as `W506545`, whole-table chunks dropped when their rows are candidates, then a cross-encoder rerank of the pool. | `BAAI/bge-reranker-base` |
| 6. Extract | Chunks scoring below 0.3 are discarded. If none remain, the LLM is not called and the answer is "no relevant text found". Otherwise the LLM returns a JSON array, which is validated and merged. | any OpenAI-compatible LLM (run used `openai/gpt-oss-120b` on Groq); adapters for OpenAI and local HF models included |

### Design choices worth knowing

- **Tables are parsed as tables.** Torque and capacity tables are where most specs live, and flattened table text loses which value belongs to which column. Row-level chunks keep each value next to its component name and units.
- **Every chunk carries its section.** The same part appears in several sections (for example RWD vs 4WD front suspension, 8.8-inch vs 9.75-inch rear axle). The context line lets the LLM and the output tell them apart.
- **Hybrid retrieval plus reranking.** Embeddings handle paraphrase; BM25 and exact-code matching handle part numbers and units that embeddings blur; the reranker orders the final candidates.
- **Relevance gate.** A reranker score threshold stops the system answering questions the manual does not cover.
- **Grounded output.** The prompt forbids outside knowledge. In code, each extracted item must cite an excerpt, and its value and unit must literally appear in that excerpt, or it is rejected (and listed under `rejected`). An unverifiable alternate unit is dropped rather than kept. Output follows a pydantic `Spec` schema.
- **Variants are kept, not collapsed.** The `condition` field holds qualifiers such as "ELD only" or "Traction-Lok equipped", and identical values found in several places are merged with a page list.

## Running it

The notebook runs top to bottom in Google Colab (CPU is enough; GPU is faster for embeddings).

1. Upload the service manual PDF and run Stages 1-3 to produce `pages.json`, `pages_clean.json`, `chunks.json`.
2. Stages 4-5 build the retrievers. The reranker download is about 1 GB.
3. Stage 6: choose a provider (`openai`, `compatible` for Groq/Together/Ollama with a base URL, or `local` for Mistral/Llama-3), then run the queries. `save(all_answers)` writes `results.json` and `results.csv`.

There is also a condensed "full pipeline" section that needs only `chunks.json`.

## Evaluation

A set of 52 hand-verified questions (`GOLD`) covers torque tables (13), fluid capacity (8), other specs (7), part numbers (7), torque stated in text (5), code lookups (3), paraphrases (3) and out-of-scope questions that should return nothing (6).

- **Retrieval only (no LLM): 51 of 52 correct.** The expected value was in the retrieved, above-threshold chunks for 51 questions. The miss was #18, "Front axle differential housing cover bolts torque".
- **Full pipeline with the LLM:** the evaluation harness is in the notebook (recall, forbidden-value check, extra-result count, exact condition matching). In the saved copy of the notebook this part did not complete (the cells hit a `NameError` because an earlier cell had not been run in that session), so there is no end-to-end accuracy figure here. Re-run the Stage 6 cells and then the Part 2 cell, and add the number to this README.
- Spot checks of the example queries in the notebook match the manual: "Torque for brake caliper bolts" returns 250 Nm (anchor plate bolts), 35 Nm (flow bolt) and 37 Nm (guide pin bolts) from Section 206-03; "Lower ball joint nut torque" returns 175 Nm for both the RWD and 4WD sections; "part number for shock absorber upper bolt" returns W506545.

## Limitations

- **The gold set was built from this same manual and used while tuning.** The retrieval score is therefore optimistic. A held-out set from a different manual would be a fairer test.
- **Table extraction is heuristic.** Tables that span pages can lose their header (handled by treating a header-less first row as data), and wrapped cells in diagnostic charts produce sentence fragments, which are skipped from the index.
- **Top-5 limit.** A question that matches many rows across sections (every torque in a big table) can lose some of them.
- **Scanned pages are not handled.** The PDF has a text layer, so OCR was not needed.
- **The validator checks that a value appears in the cited excerpt, not that it is the right value for the component.** A wrong-row pick that shares a number would pass.

## Ideas for improvement

1. OCR (Tesseract or PaddleOCR) for scanned pages and specs inside images.
2. Detect the variant in the query (RWD/4WD, axle type) and filter by section.
3. For group queries, retrieve the whole matching table so no rows are lost to the top-5 limit.
4. A small Streamlit/Gradio UI showing each answer next to its source page.
