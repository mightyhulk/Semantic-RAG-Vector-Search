import faiss
import numpy as np

class VectorStore:
    """FAISS-backed vector store for semantic search."""
    
    def __init__(self, embedding_dim: int = 384):
        # We use IndexFlatIP for Cosine Similarity (assuming vectors are L2-normalized)
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.metadata = {}  # Map internal FAISS index (int) to dict metadata
        self._current_id = 0
        
    def add(self, ids: list[str], embeddings: np.ndarray, metadata: list[dict]):
        """Adds a batch of embeddings and metadata to the store."""
        if len(ids) != embeddings.shape[0] or len(ids) != len(metadata):
            raise ValueError("Mismatched batch sizes.")
            
        self.index.add(embeddings)
        
        for i in range(len(ids)):
            self.metadata[self._current_id] = {
                "id": ids[i],
                **metadata[i]
            }
            self._current_id += 1
            
    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        """Searches for top-k similar vectors."""
        if self.index.ntotal == 0:
            return []
            
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        # Limit top_k to the number of available elements
        k = min(top_k, self.index.ntotal)
        
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:
                meta = self.metadata[idx].copy()
                meta["score"] = float(score)
                meta["rank"] = rank + 1
                results.append(meta)
        return results
        
    def clear(self):
        """Clears the store."""
        self.index.reset()
        self.metadata.clear()
        self._current_id = 0
        
    def size(self) -> int:
        """Returns the number of stored vectors."""
        return self.index.ntotal
