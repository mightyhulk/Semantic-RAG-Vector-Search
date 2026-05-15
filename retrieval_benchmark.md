# RAG Retrieval Strategy Benchmark

This document compares two retrieval strategies:
1. **Strategy A**: Raw Vector Search (direct embedding similarity)
2. **Strategy B**: AI-Enhanced Retrieval (query expansion via mocked GenerativeModel)

## Query: "How does the system handle peak load?"

**Expanded Query (Strategy B)**: Rewrite and expand the following query with relevant technical keywords for a semantic search engine:\nQuery: How does the system handle peak load?\nExpanded query: (Related technical concepts: peak load high traffic scaling autoscaling horizontal scaling load balancer throughput)

| Rank | Strategy A (Raw Search) | Score A | Strategy B (AI-Enhanced) | Score B |
|---|---|---|---|---|
| 1 | Handling Peak Load | 0.6675 | Handling Peak Load | 0.4268 |
| 2 | System Architecture Overview | 0.3043 | **Caching Strategy** | 0.3503 |
| 3 | Fault Tolerance and Circuit Breakers | 0.2848 | **API Rate Limiting** | 0.2774 |

---

## Query: "What strategies are used for data consistency across services?"

**Expanded Query (Strategy B)**: Rewrite and expand the following query with relevant technical keywords for a semantic search engine:\nQuery: What strategies are used for data consistency across services?\nExpanded query: (Related technical concepts: data consistency distributed transactions saga pattern two phase commit eventual consistency locking)

| Rank | Strategy A (Raw Search) | Score A | Strategy B (AI-Enhanced) | Score B |
|---|---|---|---|---|
| 1 | Data Consistency Across Services | 0.7004 | Data Consistency Across Services | 0.4717 |
| 2 | Database Sharding and Replication | 0.4487 | **Caching Strategy** | 0.3832 |
| 3 | Caching Strategy | 0.4080 | **Database Sharding and Replication** | 0.3359 |

---

## Query: "How is the system monitored for failures and performance degradation?"

**Expanded Query (Strategy B)**: Rewrite and expand the following query with relevant technical keywords for a semantic search engine:\nQuery: How is the system monitored for failures and performance degradation?\nExpanded query: (Related technical concepts: failures fault tolerance circuit breaker retry fallback cascading failures resilience)

| Rank | Strategy A (Raw Search) | Score A | Strategy B (AI-Enhanced) | Score B |
|---|---|---|---|---|
| 1 | Monitoring and Observability | 0.5054 | **Fault Tolerance and Circuit Breakers** | 0.3836 |
| 2 | Fault Tolerance and Circuit Breakers | 0.4591 | **Caching Strategy** | 0.3269 |
| 3 | System Architecture Overview | 0.3345 | **Database Sharding and Replication** | 0.2480 |

---

