from src.embeddings import EmbeddingModel
from src.storage import VectorStore
from src.query_expansion import MockGenerativeModel
from src.retrieval import Retriever

def test_retriever_strategies():
    # Setup
    embedding_model = EmbeddingModel()
    vector_store = VectorStore(embedding_dim=embedding_model.model.get_sentence_embedding_dimension())
    query_expander = MockGenerativeModel()
    
    retriever = Retriever(embedding_model, vector_store, query_expander)
    
    # Dummy data
    ids = ["d1", "d2"]
    texts = ["To handle peak load we use autoscaling and horizontal scaling.", "Security is done with AES-256."]
    embeddings = embedding_model.embed_batch(texts)
    metadata = [{"title": "t1", "content": texts[0]}, {"title": "t2", "content": texts[1]}]
    
    vector_store.add(ids, embeddings, metadata)
    
    # Test Strategy A
    res_a = retriever.strategy_a("peak load", top_k=1)
    assert len(res_a) == 1
    assert res_a[0].chunk_id == "d1"
    
    # Test Strategy B
    expanded_q, res_b = retriever.strategy_b("peak load", top_k=1)
    assert len(res_b) == 1
    assert "autoscaling" in expanded_q
    assert res_b[0].chunk_id == "d1"
