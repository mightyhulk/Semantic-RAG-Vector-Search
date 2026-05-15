import json
from .embeddings import EmbeddingModel
from .storage import VectorStore
from .query_expansion import MockGenerativeModel
from .retrieval import Retriever

class RAGPipeline:
    """Orchestrates the data ingestion and retrieval processes."""
    
    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore()
        self.query_expander = MockGenerativeModel()
        self.retriever = Retriever(self.embedding_model, self.vector_store, self.query_expander)
        
    def ingest(self, data_path: str):
        """Loads corpus JSON, generates embeddings, and inserts into vector store."""
        with open(data_path, "r") as f:
            corpus = json.load(f)
            
        ids = []
        texts_to_embed = []
        metadata = []
        
        for doc in corpus:
            ids.append(doc["id"])
            # Combine title and content for a richer embedding representation
            texts_to_embed.append(f"{doc['title']}. {doc['content']}")
            metadata.append({
                "title": doc["title"],
                "content": doc["content"]
            })
            
        embeddings = self.embedding_model.embed_batch(texts_to_embed)
        self.vector_store.add(ids, embeddings, metadata)
        print(f"Ingested {len(corpus)} documents into vector store.")
        
    def benchmark(self, queries: list[str], top_k: int = 3) -> dict:
        """Runs both strategies and returns comparison results."""
        results = {}
        
        for q in queries:
            print(f"Benchmarking query: {q}")
            res_a = self.retriever.strategy_a(q, top_k)
            expanded_q, res_b = self.retriever.strategy_b(q, top_k)
            
            results[q] = {
                "strategy_a": {
                    "raw_query": q,
                    "results": [
                        {
                            "chunk_id": r.chunk_id,
                            "title": r.title,
                            "score": round(r.score, 4)
                        } for r in res_a
                    ]
                },
                "strategy_b": {
                    "expanded_query": expanded_q,
                    "results": [
                        {
                            "chunk_id": r.chunk_id,
                            "title": r.title,
                            "score": round(r.score, 4)
                        } for r in res_b
                    ]
                }
            }
            
        return results
