"""
ChromaDB service - the semantic layer of the reusable knowledge base.

Responsibility: given a finding's claim text, embed it and store it.
Given a new sub-question, embed it and find semantically similar
existing findings. This is the mechanism behind "check existing
knowledge before searching the web again."

Deliberately kept separate from db/ (SQLite holds the structured
relational truth - IDs, links, traceability). ChromaDB only holds
embeddings + enough metadata to look the real record up in SQLite.

Model choice: all-MiniLM-L6-v2 - small, fast, runs fully locally,
no API key, no per-call cost. Good enough for semantic retrieval at
this scale. This keeps our external paid/rate-limited dependencies
confined to the search (Tavily) and LLM (Groq) layers only.
"""
import os
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
COLLECTION_NAME = "findings"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class ChromaService:
    def __init__(self, persist_path: str = CHROMA_PATH):
        os.makedirs(persist_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_path)
        # IMPORTANT: ChromaDB's actual default distance metric is L2 (Euclidean),
        # not cosine. We explicitly request cosine here because our similarity
        # conversion (1 - distance) and threshold below only make sense for
        # cosine distance, which is bounded to [0, 2].
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._model = None  # lazy-loaded - avoid paying model load cost at import time

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._model

    def embed(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()

    def add_finding(self, finding_id: int, claim: str, research_question_id: int,
                     source_id: int, dimension: str | None = None) -> None:
        """Embed a finding's claim and store it, keyed by SQLite finding_id."""
        embedding = self.embed(claim)
        self.collection.upsert(
            ids=[str(finding_id)],
            embeddings=[embedding],
            documents=[claim],
            metadatas=[{
                "finding_id": finding_id,
                "research_question_id": research_question_id,
                "source_id": source_id,
                "dimension": dimension or "",
            }],
        )

    def search_similar_findings(self, query_text: str, n_results: int = 5,
                                 similarity_threshold: float = 0.55) -> list[dict]:
        """
        Semantic search for existing findings relevant to a new sub-question.

        similarity_threshold is an engineering choice, not a brief requirement -
        chosen experimentally, configurable, documented as such.

        Because the collection is configured with hnsw:space="cosine",
        ChromaDB returns cosine DISTANCE (lower = more similar, range [0,2]).
        We convert to a similarity score (1 - distance) for a more intuitive
        threshold and return only results that clear it.
        """
        if self.collection.count() == 0:
            return []

        query_embedding = self.embed(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self.collection.count()),
        )

        matches = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for id_, doc, meta, dist in zip(ids, documents, metadatas, distances):
            similarity = 1 - dist  # cosine distance -> similarity
            if similarity >= similarity_threshold:
                matches.append({
                    "finding_id": int(id_),
                    "claim": doc,
                    "similarity": round(similarity, 4),
                    "research_question_id": meta.get("research_question_id"),
                    "source_id": meta.get("source_id"),
                    "dimension": meta.get("dimension"),
                })
        return matches

    def count(self) -> int:
        return self.collection.count()


# Module-level singleton - reused across the app rather than re-instantiating
# (re-instantiating would reload the embedding model every call, which is slow).
_chroma_service: ChromaService | None = None


def get_chroma_service() -> ChromaService:
    global _chroma_service
    if _chroma_service is None:
        _chroma_service = ChromaService()
    return _chroma_service