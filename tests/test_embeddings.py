import pytest
import numpy as np
from src.embeddings import EmbeddingModel, MockTextEmbeddingModel

def test_embedding_model():
    model = EmbeddingModel()
    text = "This is a test document."
    
    emb = model.embed_text(text)
    assert isinstance(emb, np.ndarray)
    assert emb.shape[0] > 0
    # L2 norm should be close to 1
    assert np.isclose(np.linalg.norm(emb), 1.0)
    
def test_embedding_batch():
    model = EmbeddingModel()
    texts = ["First document", "Second document", "Third document"]
    
    embs = model.embed_batch(texts)
    assert isinstance(embs, np.ndarray)
    assert embs.shape == (3, model.model.get_sentence_embedding_dimension())
    
def test_mock_text_embedding_model():
    mock_model = MockTextEmbeddingModel()
    texts = ["Test one", "Test two"]
    
    embeddings = mock_model.get_embeddings(texts)
    
    assert len(embeddings) == 2
    assert hasattr(embeddings[0], 'values')
    assert isinstance(embeddings[0].values, list)
    assert len(embeddings[0].values) > 0
