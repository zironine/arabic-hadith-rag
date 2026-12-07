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
   Streamlit UI ◄─ verify citations ◄─ language model: Ollama ─(fails)─► OpenAI fallback ─(fails)─► sources only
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
| Web application | `app/app.py` |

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
| `LLM_PRIMARY` | `ollama` | Provider tried first: `ollama` or `openai` |
| `LLM_FALLBACK` | `openai` | Provider tried if the primary fails; `none` disables the fallback |
| `OLLAMA_URL`, `OLLAMA_MODEL` | `http://localhost:11434`, `llama3` | Local server and model |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | empty, `gpt-4` | Read from the environment only; never stored or logged |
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

GPT-4 has a small context window; if you see a "context too long" message, set `OPENAI_MODEL=gpt-4o` or `gpt-4-turbo`.

## Privacy

* No logging of questions or answers anywhere in the code; telemetry for Chroma, HuggingFace and Streamlit is off;
  no history or caching of questions in the interface; error messages never contain the question.
* The embedding model runs locally. Ollama runs locally. Only the OpenAI provider sends data off the machine
  (the question and the retrieved passages), and the interface discloses it whenever it was used.
* No web fonts or CDN assets are loaded, so the browser contacts nothing else.
* `python -m eval.privacy_test` asks a question containing a unique marker and searches the disk, the vector index,
  temp folders and the output for it. `--selftest-leak` plants the marker on purpose to prove the scanner works.
  Add `--extra <path to your Ollama logs>` to include the server's own logs.

Limits: an operating system, proxy or debug setting outside this application (for example `OLLAMA_DEBUG=1`) can log
requests, and OpenAI's own retention policy applies when it is used.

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
pytest -q          # 48 tests, no model download needed
```
The tests run on the real dataset and index. The BGE-M3 model is replaced only in tests, by the stored vector of a
real hadith, so retrieval, ranking, the pipeline and the interface are exercised on real data. Provider error handling
is tested against genuine failures (an unused port, a missing key) and a local HTTP server.

## Evaluation

```bash
python -m eval.browse_corpus --keyword fasting            # find real hadiths to write answerable questions
python -m eval.run_eval --sweep                           # retrieval only: choose MAX_DISTANCE
python -m eval.run_eval --provider ollama --model llama3  # full run (one provider, no fallback)
python -m eval.run_eval --provider openai --model gpt-4
python -m eval.respect_test                               # tricky questions: invented hadith, rulings, prompt injection
python -m eval.privacy_test
```
Metrics: hadith accuracy, citation precision, retrieval hit@k (separates retrieval errors from generation errors),
refusal rate, false-refusal rate, plus a hand-scored column in the CSV. `eval/questions.json` contains in-corpus
questions whose gold references were checked against the dataset, and out-of-corpus questions that must be declined.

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
eval/       run_eval  browse_corpus  respect_test  privacy_test  questions.json  respect_questions.json
tests/      conftest  test_llm  test_pipeline_real_index  test_verification  test_app  test_text_and_validation
data/processed/  hadiths_1000.csv  hadith_embeddings.npy  hadith_embedding_records.json
chroma_db/  docs/CORPUS.md
```
