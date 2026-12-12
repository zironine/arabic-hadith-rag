# Arabic Hadith RAG with Privacy-Preserving Citations

An Arabic Retrieval-Augmented Generation (RAG) system for retrieving Hadiths from selected collections and presenting their original texts with source references.

## Project Overview

This project is developed as part of the **Generative AI course (5 ING)** at the University Ferhat Abbas Sétif 1.

It aims to build an Arabic and English Hadith retrieval system using Retrieval-Augmented Generation (RAG). Given a user's question, the system searches a collection of Hadiths, retrieves relevant passages, and uses them as the source context for generating a response with verifiable references.

The project places particular emphasis on:

- Reliable retrieval of relevant Hadiths.
- Preservation of the original Arabic text.
- Accurate source references and citations.
- Responsible use of generative AI.
- Minimizing the collection and storage of user queries.

The system is designed to provide access to relevant Hadith sources, **not to issue religious rulings (Fatwas) or produce independent religious interpretations.**

## Objectives

The main objectives are to:

- Support questions in Arabic and English.
- Retrieve relevant Hadiths from selected collections.
- Display the original Arabic text and available English translations.
- Provide collection names and source references.
- Preserve the original Hadith text without modifying its content.
- Reduce unnecessary storage and logging of user queries.
- Use retrieved Hadiths as the basis for generated responses.
- Verify generated citations against the retrieved source references.
- Avoid generating religious rulings or unsupported interpretations.

## Dataset

### Source

The project uses the [`meeAtif/hadith_datasets`](https://huggingface.co/datasets/meeAtif/hadith_datasets) dataset from Hugging Face.

### Selected Collections

The initial dataset includes two Hadith collections:

- Sahih al-Bukhari
- Sahih Muslim

### Initial Processed Dataset

The initial processed dataset contains **1,000 Hadith records**:

| Collection | Number of records |
|---|---:|
| Sahih al-Bukhari | 500 |
| Sahih Muslim | 500 |
| **Total** | **1,000** |

The records were randomly sampled from the selected collections using `random_state = 42` to make the sampling reproducible.

### Data Fields

The processed dataset includes fields such as:

- `hadith_id`: Hadith identifier.
- `collection`: Name of the Hadith collection.
- `Arabic_Text`: Original Arabic Hadith text.
- `English_Text`: Available English translation.
- `Chapter_Number`: Chapter number.
- `Chapter_Title_Arabic_Clean`: Cleaned Arabic chapter title.
- `Chapter_Title_English_Clean`: Cleaned English chapter title.
- `Reference`: Source reference.
- `reference_id`: Reference identifier.
- `In-book reference`: Reference within the collection.
- `source_row`: Original dataset row identifier.

English translations and some chapter metadata may be unavailable for certain records. The original Arabic text and available source references are retained as important retrieval and citation information.

## System Architecture

The project follows two main stages: **offline indexing** and **online retrieval and generation**.

### 1. Offline Indexing

This stage prepares the Hadith collection before the application is used.

1. Load the processed Hadith dataset.
2. Prepare the document text and associated metadata.
3. Generate vector embeddings using the BGE-M3 model.
4. Save the generated embeddings and corresponding records.
5. Import the embeddings and metadata into ChromaDB.

### 2. Online Retrieval and Generation

When a user submits a question:

1. The application receives and validates the question.
2. BGE-M3 converts the question into an embedding.
3. ChromaDB searches for the most relevant Hadith records.
4. The retrieval results are filtered using a similarity-distance threshold.
5. Relevant Hadiths and their references are prepared as context.
6. The configured language model generates a response using the retrieved context.
7. Citation verification checks generated references against the retrieved sources.
8. The application presents the response and relevant Hadith sources.

If generation is unavailable or a response cannot pass citation verification, the application can still present the retrieved source Hadiths rather than relying on an unsupported generated answer.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| BGE-M3 | Multilingual text embedding and semantic retrieval |
| ChromaDB | Vector storage and similarity search |
| NumPy | Embedding storage and numerical operations |
| Streamlit | User interface |
| Ollama | Local language-model inference |
| Gemini API | Optional cloud-based language-model provider |
| Hugging Face Datasets | Dataset source |
| Pytest | Automated testing |

**Note:** The available language-model providers depend on the application's configuration. The embedding and retrieval components are separate from the language-model generation component.

## Privacy Considerations

Privacy is an important design consideration in this project.

The application aims to minimize unnecessary collection and storage of user questions.

The privacy approach includes:

- Avoiding persistent storage of user queries as part of the normal interaction workflow.
- Keeping current interaction results in application session state.
- Providing a way to reset the current session.
- Disabling unnecessary Streamlit usage statistics.
- Supporting local language-model inference through Ollama.

### Local and Cloud Processing

The privacy characteristics depend on the selected language-model provider.

- **Ollama:** Language-model inference can run locally, allowing questions and retrieved context to remain on the machine running the model.
- **Gemini API:** When cloud-based generation is used, the user's question and the retrieved Hadith context included in the prompt are sent to the external API provider.

Therefore, using a cloud-based fallback means that the entire generation process is not local. Users should consider the applicable provider data-handling terms when selecting a configuration.

## Project Structure

The repository is organized into separate modules for data preparation, embedding generation, retrieval, generation, evaluation, and the user interface.

```text
arabic-hadith-rag/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── records.py
│   ├── text_utils.py
│   ├── embed_from_csv.py
│   ├── import_embeddings.py
│   ├── retriever.py
│   ├── rag.py
│   ├── llm.py
│   ├── prompts.py
│   ├── privacy.py
│   └── doctor.py
│
├── eval/
│   ├── run_eval.py
│   ├── respect_test.py
│   └── privacy_test.py
│
├── tests/
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The exact files and folders may evolve as development continues.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/zironine/arabic-hadith-rag.git
cd arabic-hadith-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using the example configuration:

```bash
cp .env.example .env
```

Update the configuration according to the language-model provider and settings you intend to use.

Do not commit `.env` or expose API keys in the repository.

### 5. Prepare the Vector Index

Generate embeddings from the processed dataset:

```bash
python -m src.embed_from_csv
```

Import the generated embeddings into ChromaDB:

```bash
python -m src.import_embeddings
```

Run the project's diagnostic command to check the index and configuration:

```bash
python -m src.doctor
```

The vector index must be prepared before using the retrieval application.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal by Streamlit.

The application provides pages for interacting with the system and accessing its available features, including the Hadith collection, settings, privacy information, and help.

## Evaluation and Testing

The project includes evaluation scripts and automated tests to assess retrieval quality, citation behavior, refusal behavior, and application reliability.

### Retrieval and RAG Evaluation

Run the threshold calibration experiment:

```bash
python -m eval.run_eval --sweep
```

Run the RAG evaluation with the selected provider and model:

```bash
python -m eval.run_eval --provider ollama --model llama3
```

### Refusal Evaluation

```bash
python -m eval.respect_test --provider ollama --model llama3
```

### Privacy Checks

```bash
python -m eval.privacy_test
```

### Automated Tests

```bash
pytest -q
```

### Evaluation Criteria

The evaluation considers several aspects:

- **Hit@K:** Measures whether at least one expected Hadith reference appears among the top K retrieved results.
- **Hadith Accuracy:** Evaluates whether the retrieved or cited Hadith sources match the expected references.
- **Citation Precision:** Measures the correctness of generated citations against the expected source references.
- **Refusal Rate:** Evaluates whether the system correctly declines questions outside the supported Hadith collection.
- **False Refusal Rate:** Measures how often the system incorrectly declines questions that should be answerable.
- **Human Evaluation:** Allows responses to be assessed for correctness, faithfulness to sources, and clarity.

Quantitative results should be reported only after running the evaluation scripts on the final test set.

## Limitations

The current project has several limitations:

- The initial processed dataset contains only 1,000 Hadith records from two collections.
- Retrieval quality depends on the coverage and quality of the available dataset.
- Some records do not contain English translations or complete chapter metadata.
- Semantic similarity does not guarantee that a retrieved Hadith directly answers a question.
- Generated responses may still contain unsupported statements even when their citations are valid.
- Citation verification checks source identifiers; it does not independently prove that every statement in a response is supported by the cited text.
- Cloud-based language-model providers introduce external data-processing considerations.

## Future Improvements

Possible future improvements include:

- Expanding the dataset with additional Hadith collections.
- Increasing the size and diversity of the evaluation question set.
- Comparing BGE-M3 with alternative retrieval methods and embedding models.
- Improving Arabic-specific retrieval and query processing.
- Investigating more effective retrieval and ranking strategies.
- Improving answer faithfulness and citation verification.
- Strengthening privacy controls and local-only operation.

## Academic Context

This project is developed as part of the **Generative AI course – 5 ING**, University Ferhat Abbas Sétif 1.

Its main goal is to explore how Retrieval-Augmented Generation can be applied to Arabic Hadith retrieval while emphasizing source traceability, preservation of original texts, and responsible handling of user queries.

## Acknowledgements

- The contributors to the `meeAtif/hadith_datasets` Hugging Face dataset.
- The developers and maintainers of BGE-M3, ChromaDB, Streamlit, and the other open-source tools used in this project.

---

**Project:** Arabic Hadith RAG with Privacy-Preserving Citations  
**Course:** Generative AI – 5 ING  
**Institution:** University Ferhat Abbas Sétif 1
