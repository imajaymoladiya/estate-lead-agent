"""FAQ retrieval (RAG): embeds faq.csv into Chroma and searches it by meaning."""
import csv
import hashlib
import sys
import types
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from ..config import Settings


def _import_chromadb():
    """Import Chroma, even where Windows Smart App Control blocks the gRPC library.

    Chroma needs gRPC only to export its own tracing, which this project doesn't use. If it can't
    load, an empty exporter takes its place, so the bot still starts.
    """
    exporter = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
    try:
        __import__(exporter)
    except ImportError:
        stub = types.ModuleType(exporter)
        stub.OTLPSpanExporter = type("OTLPSpanExporter", (), {"__init__": lambda self, *args, **kwargs: None})
        sys.modules[exporter] = stub
    import chromadb

    return chromadb


chromadb = _import_chromadb()


@dataclass(frozen=True)
class FaqHit:
    question: str
    answer: str
    score: float  # cosine similarity, 1.0 is identical


class LocalEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 on ONNX Runtime. Free, private and much lighter than PyTorch."""

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embeddings(settings: Settings) -> Embeddings:
    provider, model, key = settings.embedding_provider, settings.embedding_model, settings.embedding_api_key
    if provider == "local":
        if model.split("/")[-1] != "all-MiniLM-L6-v2":
            raise ValueError("EMBEDDING_PROVIDER=local supports only all-MiniLM-L6-v2")
        return LocalEmbeddings()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model, api_key=key)
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=key)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER '{provider}'")


class FaqStore:
    def __init__(self, settings: Settings, embeddings: Embeddings | None = None):
        self._embeddings = embeddings or create_embeddings(settings)
        self.min_score = settings.faq_min_score
        path = settings.data_dir / "faq.csv"
        # A changed CSV or embedding model gets a new collection, so the index is never stale.
        version = hashlib.sha256(
            path.read_bytes() + f"{settings.embedding_provider}:{settings.embedding_model}".encode()
        ).hexdigest()[:16]
        client = chromadb.PersistentClient(
            path=str(settings.var_dir / "chroma"), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        self._collection = client.get_or_create_collection(
            f"faq-{version}", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if self._collection.count() != len(rows):
            texts = [f"{r['question']}\n{r['answer']}" for r in rows]
            self._collection.upsert(
                ids=[r["faq_id"] for r in rows],
                embeddings=self._embeddings.embed_documents(texts),
                metadatas=[{"question": r["question"], "answer": r["answer"]} for r in rows],
            )

    def search(self, query: str, k: int = 6) -> list[FaqHit]:
        result = self._collection.query(
            query_embeddings=[self._embeddings.embed_query(query)], n_results=k, include=["metadatas", "distances"]
        )
        hits = [FaqHit(m["question"], m["answer"], 1 - d)
                for m, d in zip(result["metadatas"][0], result["distances"][0])]
        return [h for h in hits if h.score >= self.min_score]
