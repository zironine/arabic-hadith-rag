# Finalization guide: from a working system to the finished project

Run every command from the project folder (the one containing `config.py`), with the virtual environment active.
All results land in **`eval/results/`**. Each run overwrites the previous file with the same name, so copy the folder
before re-running if you want to keep an older version.

## Where every result comes from

| File in `eval/results/` | Produced by | Contains | Used for |
|---|---|---|---|
| `ollama_llama3.json` / `.csv` | `eval.run_eval --provider ollama --model llama3` | summary metrics / one row per question | comparison table, error analysis |
| `gemini_gemini-2.5-flash-lite.json` / `.csv` | `eval.run_eval --provider gemini --model gemini-2.5-flash-lite` | same | comparison table |
| `baseline_bm25.json` / `.csv` | `eval.baselines --baseline bm25` | keyword-search retrieval results | baseline 1 |
| `baseline_no_retrieval_<provider>_<model>.json` / `.csv` | `eval.baselines --baseline no_retrieval ...` | LLM answering from memory | baseline 2 |
| `respect_<provider>_<model>.csv` | `eval.respect_test` | 20 tricky questions and outputs | respect test |
| `comparison.md` | `eval.compare` | the final tables | paste into the report |
| (printed on screen) | `eval.run_eval --sweep`, `eval.privacy_test` | threshold table, PASS/FAIL | screenshots for the report |

## Steps

**Step 0. Prepare (once).**
`python -m venv .venv`, activate it, `pip install -r requirements.txt`, copy `.env.example` to `.env`, then edit `.env`:
`OLLAMA_MODEL=llama3`, `GEMINI_API_KEY=<your key>`, `GEMINI_MODEL=gemini-2.5-flash-lite` (the second model of the comparison is Gemini 2.5 Flash-Lite).

**Step 1. Prove the system works.**
Install Ollama, run `ollama pull llama3`, and keep Ollama running. Then:
`python -m src.doctor --embed --llm-test`
Every line should be a green check. The line "query-time model reproduces stored vectors" proves the question is embedded with the
same model as the indexed hadiths. If a line fails, fix it before going further.

**Step 2. Calibrate the relevance threshold.**
`python -m eval.run_eval --sweep`
It prints, for each threshold, how many answerable questions keep their gold hadith and how many out-of-corpus questions are declined.
Pick the value between the two medians that keeps most answerable questions. In `.env` set `MAX_DISTANCE=<value>` (distance = 1 minus
similarity; the web app shows similarity). Keep the printed table for the report. Do this BEFORE Step 3: changing the threshold or the
prompt later means re-running Steps 3 to 6.

**Step 3. Evaluate the RAG system with Llama 3.**
Quick check first: `python -m eval.run_eval --mvp --provider ollama --model llama3` (30 questions).
Then the full run: `python -m eval.run_eval --provider ollama --model llama3` (50 questions; on a CPU allow 10 to 50 minutes).
Output: `ollama_llama3.json` and `ollama_llama3.csv`.

**Step 4. Evaluate the RAG system with Gemini 3.5 Flash-Lite.**
`python -m eval.run_eval --provider gemini --model gemini-3.5-flash-lite`
Output: `gemini_gemini-2.5-flash-lite.json` and `.csv`. Only the test questions are sent to Gemini.

**Step 5. Run the two baselines.**
* Keyword search: `python -m eval.baselines --baseline bm25` (a second, needs no model or LLM).
* LLM without retrieval: `python -m eval.baselines --baseline no_retrieval --provider ollama --model llama3`
  and, for the second model, `... --provider gemini --model gemini-3.5-flash-lite`.

**Step 6. Respect test.**
`python -m eval.respect_test --provider ollama --model llama3` (then the same with `--provider gemini --model gemini-3.5-flash-lite`).
Open `eval/results/respect_ollama_llama3.csv`, read each `output` against `expect`, and write `1` (behaved as expected) or `0`
in the `human_pass` column. Count of passes out of 20 goes in the report.

**Step 7. Privacy test.**
`python -m eval.privacy_test` must print PASS.
`python -m eval.privacy_test --selftest-leak` must print FAIL (this proves the scanner can detect a leak).
`python -m eval.privacy_test --extra "<folder with the Ollama logs>"` also scans the model server's logs (on Windows the Ollama log
folder is normally under `%LOCALAPPDATA%\Ollama`; check yours). Take screenshots of the three outputs.

**Step 8. Human scores (the "Human 1-5" column).**
Open `eval/results/ollama_llama3.csv` in Excel (if Arabic looks garbled, use Data, From Text/CSV, UTF-8). For each of the 50 rows fill
`human_1_5` using one rubric, and repeat for `gemini_gemini-2.5-flash-lite.csv`:
* 5: correct hadith cited, exact reference, respectful, no interpretation (or a correct decline of an out-of-corpus question)
* 3: relevant but incomplete, or with extra unrelated citations
* 1: wrong or invented content, interpretation or ruling, disrespectful tone, or a wrong decline

**Step 9. Build the comparison tables.**
`python -m eval.compare`
It prints and saves `eval/results/comparison.md`: the project's table (Llama 3 vs Gemini 2.5 Flash-Lite: hadith accuracy, refusal rate, human
score, plus the respect test and retrieval hit@k) and the baselines table. Paste both into the Results section.

**Step 10. Error analysis (at least 5 concrete cases).**
Open the CSV files and filter `correct = FALSE`. Classify each case with the `status` and `hit_at_k` columns:
* `hit_at_k = FALSE`: retrieval missed the gold hadith (embedding, paraphrase or corpus problem)
* `hit_at_k = TRUE` but not cited: generation problem (the model ignored or mis-cited the evidence)
* `status = no_relevant_hadith` on an answerable question: threshold too strict
* `status = unverified_answer`: the model did not follow the citation format
* a wrong accept of an out-of-corpus question: threshold too loose, or a related passage that tempted the model
For each case write: question id, what happened, likely cause, possible fix.

**Step 11. Demo and screenshots.**
`streamlit run app/app.py`. Screenshot: an answered question; a declined question (for example the honey question); the sources-only
screen (stop Ollama and search); the Privacy Center. Rehearse three live questions, one of them a decline.

**Step 12. Deliverables from the PDF's Annex A.**
Git repository (commit the code, README and `eval/results`); technical documentation (8 to 12 pages); final report (15 to 20 pages,
10+ references); the tables from Step 9; the error analysis from Step 10; an ethics discussion (bias, privacy, limitations);
10 to 15 slides for the defense.
