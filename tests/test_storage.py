import pytest
import numpy as np
from src.storage import VectorStore

def test_vector_store_add_and_search():
    store = VectorStore(embedding_dim=4)
    
    # 3 mock vectors
    embeddings = np.array([
        [1.0, 0.0, 0.0, 0.0],  # doc1
        [0.0, 1.0, 0.0, 0.0],  # doc2
        [0.0, 0.0, 1.0, 0.0]   # doc3
    ], dtype=np.float32)
    
    ids = ["doc1", "doc2", "doc3"]
    metadata = [{"title": "t1"}, {"title": "t2"}, {"title": "t3"}]
    
    store.add(ids, embeddings, metadata)
    
    assert store.size() == 3
    
    # Query matching doc1
    query = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=2)
    
    assert len(results) == 2
    assert results[0]["id"] == "doc1"
    assert results[0]["rank"] == 1
    assert "score" in results[0]
    
def test_vector_store_clear():
    store = VectorStore(embedding_dim=4)
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    store.add(["d1"], embeddings, [{"t": "t"}])
    
    assert store.size() == 1
    store.clear()
    assert store.size() == 0
    
def test_vector_store_mismatched_batch():
    store = VectorStore(embedding_dim=4)
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    
    with pytest.raises(ValueError):
        store.add(["d1", "d2"], embeddings, [{"t": "t"}])
