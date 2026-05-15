import os
import json
from src.pipeline import RAGPipeline

def test_pipeline_integration(tmp_path):
    # Setup dummy corpus
    corpus = [
        {"id": "doc1", "title": "Test 1", "content": "Content about peak load scaling."},
        {"id": "doc2", "title": "Test 2", "content": "Content about monitoring and prometheus."}
    ]
    
    data_path = os.path.join(tmp_path, "corpus.json")
    with open(data_path, "w") as f:
        json.dump(corpus, f)
        
    pipeline = RAGPipeline()
    
    # Test ingestion
    pipeline.ingest(data_path)
    assert pipeline.vector_store.size() == 2
    
    # Test benchmarking
    queries = ["peak load", "monitoring"]
    results = pipeline.benchmark(queries, top_k=1)
    
    assert len(results) == 2
    assert "peak load" in results
    assert "monitoring" in results
    
    assert "strategy_a" in results["peak load"]
    assert "strategy_b" in results["peak load"]
    assert len(results["peak load"]["strategy_a"]["results"]) == 1
