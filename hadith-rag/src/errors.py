"""Typed errors, so the UI can say exactly what went wrong without guessing."""


class HadithRAGError(Exception):
    """Base class. `user_message` is always safe to show: it never contains the question or any secret."""
    user_message = "An unexpected error occurred."

    def __init__(self, user_message: str | None = None):
        super().__init__(user_message or self.user_message)
        if user_message:
            self.user_message = user_message


class EmbeddingModelError(HadithRAGError):
    user_message = "The embedding model BAAI/bge-m3 could not be loaded."


class IndexUnavailableError(HadithRAGError):
    user_message = "The vector index is missing. Run: python -m src.import_embeddings"


class IndexIncompatibleError(HadithRAGError):
    user_message = "The vector index is not compatible with the embedding model."


class ArtifactError(HadithRAGError):
    user_message = "The dataset or embedding files are missing or inconsistent."
