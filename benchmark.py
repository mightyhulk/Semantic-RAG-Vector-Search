import os
import json
from src.pipeline import RAGPipeline

def format_markdown_table(results):
    md = "# RAG Retrieval Strategy Benchmark\n\n"
    md += "This document compares two retrieval strategies:\n"
    md += "1. **Strategy A**: Raw Vector Search (direct embedding similarity)\n"
    md += "2. **Strategy B**: AI-Enhanced Retrieval (query expansion via mocked GenerativeModel)\n\n"
    
    for query, data in results.items():
        md += f'## Query: "{query}"\n\n'
        md += f"**Expanded Query (Strategy B)**: {data['strategy_b']['expanded_query']}\n\n"
        md += "| Rank | Strategy A (Raw Search) | Score A | Strategy B (AI-Enhanced) | Score B |\n"
        md += "|---|---|---|---|---|\n"
        
        # Assume both strategies return the same number of results
        res_a = data['strategy_a']['results']
        res_b = data['strategy_b']['results']
        
        max_len = max(len(res_a), len(res_b))
        for i in range(max_len):
            chunk_a = res_a[i]['title'] if i < len(res_a) else "N/A"
            score_a = f"{res_a[i]['score']:.4f}" if i < len(res_a) else "N/A"
            
            chunk_b = res_b[i]['title'] if i < len(res_b) else "N/A"
            score_b = f"{res_b[i]['score']:.4f}" if i < len(res_b) else "N/A"
            
            # Simple highlight if different chunk
            if chunk_a != chunk_b and chunk_a != "N/A" and chunk_b != "N/A":
                chunk_b = f"**{chunk_b}**"
                
            md += f"| {i+1} | {chunk_a} | {score_a} | {chunk_b} | {score_b} |\n"
            
        md += "\n---\n\n"
        
    return md

def main():
    # Complex queries for testing
    queries = [
        "How does the system handle peak load?",
        "What strategies are used for data consistency across services?",
        "How is the system monitored for failures and performance degradation?"
    ]
    
    data_path = os.path.join(os.path.dirname(__file__), "data", "corpus.json")

    print("Initializing pipeline...")
    pipeline = RAGPipeline()

    print(f"Ingesting data from {data_path}...")
    pipeline.ingest(data_path)
    
    print("Running benchmarks...")
    results = pipeline.benchmark(queries, top_k=3)
    
    # Save structured JSON
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Save Markdown report
    md_report = format_markdown_table(results)
    with open("retrieval_benchmark.md", "w") as f:
        f.write(md_report)
        
    print("Benchmark complete. Results written to retrieval_benchmark.md and benchmark_results.json")

if __name__ == "__main__":
    main()
