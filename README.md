# Arabic Hadith RAG with Privacy-Preserving Citations
## Project Overview:
This project is a requirement for our 5 ING course Generative AI , it aims to build an Arabic Hadith Retrieval-Augmented Generation (RAG) system that retrieves relevant Hadiths and presents their original texts with accurate source citations.
The system focuses on reliable retrieval, presevation of the original Hadith text, and user query privacy.
## Objectives
 - Support Arabic and English queries.
 - Retrieve relevant Hadiths from selected collections.
 - Display orignal Arabic text and available English transaltions.
 - Provide collection names and source references.
 - Preserve the original text without modifications.
 - Minimize the storage and logging fof user queries(Privacy).
 - Avoid generating religious rulings (Fatwah) or independent interpretations.
## Dataset
**Source:** meeAtif/hadith_datasets
	Collections:
	 - Sahih al-Bukhari
	 - Sahih Muslim
Initial processed dataset:
 - 500 randomly sampled records from Bukhari.
 - 500 ramdomly sampled records from Muslim.
 - Total: 1000 records.
Sampling uses random_state = 42 for reproducibility.
