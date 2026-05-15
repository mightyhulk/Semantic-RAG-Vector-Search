from dataclasses import dataclass
from .embeddings import EmbeddingModel
from .storage import VectorStore
from .query_expansion import MockGenerativeModel

@dataclass
class RetrievalResult:
    chunk_id: str
    title: str
    content: str
    score: float
    rank: int

class Retriever:
    """Handles different retrieval strategies."""
    
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore, query_expander: MockGenerativeModel):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.query_expander = query_expander
        
    def strategy_a(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Raw Vector Search: Embeds the raw query and searches."""
        query_embedding = self.embedding_model.embed_text(query)
        results = self.vector_store.search(query_embedding, top_k)
        
        return [
            RetrievalResult(
                chunk_id=res["id"],
                title=res["title"],
                content=res["content"],
                score=res["score"],
                rank=res["rank"]
            )
            for res in results
        ]
        
    def strategy_b(self, query: str, top_k: int = 3) -> tuple[str, list[RetrievalResult]]:
        """AI-Enhanced Retrieval: Expands the query before searching."""
        expanded_query = self.query_expander.expand_query(query)
        query_embedding = self.embedding_model.embed_text(expanded_query)
        results = self.vector_store.search(query_embedding, top_k)
        
        parsed_results = [
            RetrievalResult(
                chunk_id=res["id"],
                title=res["title"],
                content=res["content"],
                score=res["score"],
                rank=res["rank"]
            )
            for res in results
        ]
        
        return expanded_query, parsed_results
