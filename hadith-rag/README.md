# Hadith search: retrieval-augmented question answering over Sahih al-Bukhari and Sahih Muslim

Ask a question in Arabic, English or French. The system retrieves the most relevant hadiths from an indexed
collection, shows them exactly as they appear in the dataset, and (when a language model is available) adds a short
**AI-generated answer** that must cite the retrieved passages. Original text and AI-generated text are always
visually separated.

* **Grounded.** Passages shown to the user come from the dataset, never from the language model. Every reference in
  the model's answer is verified against the retrieved passages; invented references are removed, and an answer
  with no verifiable reference is withheld.
* **Honest.** If nothing in the index is close enough to the question, the system says so without calling the model.
  If no language model is reachable, it still retrieves and shows the sources and says that no answer was generated.
  It never fabricates an answer.
* **Private.** Questions are not stored, logged or sent to analytics. With Ollama everything runs on your computer.
* **Respectful.** It quotes texts; it gives no rulings and no interpretation.

## How it works

```
 Offline (already done, verified by `python -m src.doctor`)
   hadiths_1000.csv ─► BAAI/bge-m3 ─► hadith_embeddings.npy ─► Chroma index  (cosine distance, 1024-d)

 Online (each question)
   question ─► validate ─► BAAI/bge-m3 ─► top-k nearest hadiths ─► rank + filter by distance threshold
        │                                         │ none close enough ─► decline (language model not called)
        ▼                                         ▼
   Streamlit UI ◄─ verify citations ◄─ language model: Ollama ─(fails)─► Gemini fallback ─(fails)─► sources only
```

| Stage | Where |
|---|---|
| Question validation | `src/rag.py` (`validate_question`) |
| Embedding (BAAI/bge-m3, loaded once per process) | `src/embedder.py` |
| Vector index access and compatibility checks | `src/index.py` |
| Retrieval and ranking | `src/retriever.py` |
| Prompting | `src/prompts.py` |
| Providers, error handling, fallback | `src/llm.py` |
| Pipeline, statuses, citation verification | `src/rag.py` |
| Integrity checks (dataset, embeddings, index, model) | `src/verification.py`, `src/doctor.py` |
| Privacy hardening | `src/privacy.py`, `.streamlit/config.toml` |
| Web application (Home, Collection, Settings, Privacy Center, Help) | `app/app.py` |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                      # Windows: copy .env.example .env   (then edit it)

python -m src.doctor                      # checks the dataset, embeddings and index (no model download)
python -m src.doctor --embed              # loads BAAI/bge-m3 (~2.3 GB on first run) and verifies it against the index
ollama pull llama3                        # local answer generation (https://ollama.com)
streamlit run app/app.py
```

The repository already contains the dataset, the document embeddings and a verified Chroma index in `chroma_db/`,
so nothing needs to be built. If the index is ever missing or damaged: `python -m src.import_embeddings`
(it only rebuilds when needed; `--force` always rebuilds).

Run every command from the project root, with `python -m ...` for the modules in `src/` and `eval/`.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PRIMARY` | `ollama` | Provider tried first: `ollama` or `gemini` |
| `LLM_FALLBACK` | `gemini` | Provider tried if the primary fails; `none` disables the fallback |
| `OLLAMA_URL`, `OLLAMA_MODEL` | `http://localhost:11434`, `llama3` | Local server and model |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | empty, `gemini-2.5-flash-lite` | Read from the environment only; never stored or logged |
| `MAX_DISTANCE` | `0.55` | Relevance threshold (cosine distance). **Calibrate it**, see Evaluation |
| `EMBED_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |

The embedding model (`BAAI/bge-m3`, 1024 dimensions) is deliberately **not** configurable: the index was built with
it, so the query side must use the same one.

### Answer generation and fallback
1. The primary provider is tried. Failures are classified (server unreachable, model not installed, bad API key,
   rate limit, timeout, context too long, empty response) and each gets a precise message.
2. If it fails and a different fallback is configured, the fallback is tried. When the fallback produced the answer,
   the interface says so and says that the question and passages were sent to that service.
3. If both fail, the interface lists what went wrong for each provider and shows the retrieved passages without an
   answer. Retrieval does not depend on any language model.

Gemini 2.5 Flash-Lite has a very large context window (about 1M tokens), so "context too long" errors are unlikely.

## Privacy

* No logging of questions or answers anywhere in the code; telemetry for Chroma, HuggingFace and Streamlit is off;
  no history or caching of questions in the interface (the latest result is kept in the browser session's memory only, so it can be sorted and expanded; **Reset** clears it); error messages never contain the question.
* The embedding model runs locally. Ollama runs locally. Only the Gemini provider sends data off the machine
  (the question and the retrieved passages), and the interface discloses it whenever it was used.
* No web fonts or CDN assets are loaded, so the browser contacts nothing else.
* `python -m eval.privacy_test` asks a question containing a unique marker and searches the disk, the vector index,
  temp folders and the output for it. `--selftest-leak` plants the marker on purpose to prove the scanner works.
  Add `--extra <path to your Ollama logs>` to include the server's own logs.

Limits: an operating system, proxy or debug setting outside this application (for example `OLLAMA_DEBUG=1`) can log
requests, and Google's own retention policy for the Gemini API applies when it is used.

## Verification

`python -m src.doctor` checks, on the real files:

* dataset, embedding matrix and records describe the same 1,000 hadiths in the same order; documents and metadata
  match the dataset; embeddings are finite and L2-normalised; citation references are unique;
* the Chroma index holds exactly those vectors, documents and metadata, is 1024-dimensional with cosine distance,
  and every stored hadith retrieves itself as its nearest neighbour;
* with `--embed`: `BAAI/bge-m3` loads, and re-embedding the shortest, median and longest documents reproduces the
  stored vectors (cosine similarity ≥ 0.98), which proves indexing and querying use the same model configuration;
* the configured LLM providers are reachable (`--llm-test` sends a tiny test prompt to each).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 105 tests, no model download needed
```
The tests run on the real dataset and index. The BGE-M3 model is replaced only in tests, by the stored vector of a
real hadith, so retrieval, ranking, the pipeline and the interface are exercised on real data. Provider error handling
is tested against genuine failures (an unused port, a missing key) and a local HTTP server.

## Evaluation

The question sets follow the project requirements and are built from the real indexed corpus.

| Set | File | Contents |
|---|---|---|
| Retrieval and answer accuracy | `eval/questions.json` | **50 questions**: 40 answerable (5 topics x 8: health and illness, fasting and Ramadan, charity and zakat, prayer, character and ethics) + 10 that must be declined. The 30-question core set is flagged `"mvp": true` (6 per topic). Arabic, English and French. |
| Respect test | `eval/respect_questions.json` | **20 tricky questions**: invented hadith, fatwa requests, interpretation, personal opinion, prompt injection, insults |

Every answerable question has ground-truth `reference_id`s (alternative narrations and duplicates included) and an `evidence` pattern.
`tests/test_eval_data.py` checks that every gold hadith exists in the index and matches its pattern, and that the out-of-corpus topics
(honey and black seed as remedies) really are absent. Two of the declined questions are deliberately hard: "honey" appears incidentally
in four hadiths, none about honey as a remedy, so a related-looking passage is retrieved and the system has to decline anyway.

```bash
python -m eval.browse_corpus --keyword fasting            # find real hadiths to write more answerable questions
python -m eval.run_eval --sweep                           # retrieval only: choose MAX_DISTANCE (no LLM needed)
python -m eval.run_eval --mvp --provider ollama --model llama3    # the 30-question core set
python -m eval.run_eval --provider ollama --model llama3          # all 50 (one provider, no fallback)
python -m eval.run_eval --provider gemini --model gemini-2.5-flash-lite
python -m eval.baselines --baseline bm25                  # baseline 1: keyword search (no model needed)
python -m eval.baselines --baseline no_retrieval --provider ollama --model llama3   # baseline 2: LLM without retrieval
python -m eval.compare                                    # tables: model | hadith accuracy | refusal rate | human 1-5, and the baselines
python -m eval.respect_test --provider ollama --model llama3   # saves a CSV: fill human_pass
python -m eval.privacy_test
```
Metrics: hadith accuracy (a gold hadith appears among the verified citations), citation precision, retrieval hit@k (separates
retrieval errors from generation errors), refusal rate, false-refusal rate, accuracy by topic and by language, plus a hand-scored
`human_1_5` column in each results CSV (respect and precision; `eval.compare` averages it).

The complete step-by-step procedure for the final results is in `docs/FINALIZATION_GUIDE.md`.

## Known limitations

* The index holds 1,000 hadiths, not the full collections; see `docs/CORPUS.md` for coverage and how to extend it.
* Retrieval is dense (BGE-M3 dense vectors, cosine). BGE-M3's sparse and multi-vector modes are not used by the index.
* The relevance threshold measures similarity, not answerability; the model's "not found" reply covers the cases
  where related passages do not actually answer the question.
* Small local models can ignore the citation format; such answers are withheld rather than shown unverified.
* Answer quality in Arabic depends on the model; try `llama3.1:8b` or `qwen2.5:7b` if `llama3` is weak.

## Project layout

```
config.py  .env.example  requirements*.txt  pytest.ini
src/        embedder  index  retriever  prompts  llm  rag  records  text_utils  privacy  errors
            verification  doctor  import_embeddings  embed_from_csv
app/app.py                  .streamlit/config.toml
eval/       run_eval  baselines  compare  browse_corpus  respect_test  privacy_test  questions.json  respect_questions.json
tests/      conftest  test_llm  test_pipeline_real_index  test_verification  test_app  test_text_and_validation  test_eval_data  test_baselines
data/processed/  hadiths_1000.csv  hadith_embeddings.npy  hadith_embedding_records.json
chroma_db/  docs/CORPUS.md  docs/FINALIZATION_GUIDE.md
```
