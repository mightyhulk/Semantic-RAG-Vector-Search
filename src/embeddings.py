import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    """Wraps sentence-transformers to provide a standard interface for embedding generation."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        
    def embed_text(self, text: str) -> np.ndarray:
        """Embeds a single string and returns a numpy array."""
        return self.model.encode(text, normalize_embeddings=True)
        
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embeds a batch of strings and returns a 2D numpy array."""
        return self.model.encode(texts, normalize_embeddings=True)


class MockTextEmbeddingModel:
    """Mocks the behavior of vertexai.language_models.TextEmbeddingModel."""
    
    def __init__(self, model_name: str = "textembedding-gecko-001"):
        self.model_name = model_name
        self.local_model = EmbeddingModel()
        
    def get_embeddings(self, texts: list[str]) -> list:
        """Mocks the Vertex AI get_embeddings behavior."""
        embeddings = self.local_model.embed_batch(texts)
        # Return a list of mock objects simulating GCP SDK output
        class MockEmbedding:
            def __init__(self, values):
                self.values = values.tolist()
                
        return [MockEmbedding(emb) for emb in embeddings]
