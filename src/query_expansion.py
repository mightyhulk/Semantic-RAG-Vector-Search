class MockGenerativeModel:
    """Mocks vertexai.generative_models.GenerativeModel for query expansion."""
    
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        
        # A simple deterministic rule-based expansion to mock LLM behavior
        # In a real app, an LLM would interpret the query and generate these
        self.expansion_rules = {
            "peak load": "peak load high traffic scaling autoscaling horizontal scaling load balancer throughput",
            "data consistency": "data consistency distributed transactions saga pattern two phase commit eventual consistency locking",
            "failures": "failures fault tolerance circuit breaker retry fallback cascading failures resilience",
            "monitoring": "monitoring observability telemetry prometheus grafana tracing distributed tracing metrics",
            "deploy": "deploy deployment CI/CD continuous integration continuous deployment github actions blue green rollout"
        }
        
    def generate_content(self, prompt: str):
        """Mocks the Vertex AI generate_content behavior."""
        
        # We'll extract the user's base query from the prompt for the fallback
        try:
            base_query = prompt.split("Query: ")[1].split("\\n")[0]
        except IndexError:
            base_query = prompt
            
        expanded = base_query
        user_query_lower = base_query.lower()
        
        added_keywords = []
        for keyword, expansion in self.expansion_rules.items():
            if keyword in user_query_lower:
                added_keywords.append(expansion)
                
        if added_keywords:
            # We'll just append the extra context
            expanded = f"{prompt} (Related technical concepts: {' '.join(added_keywords)})"
            
        class MockResponse:
            def __init__(self, text):
                self.text = text
                
        return MockResponse(expanded)

    def expand_query(self, query: str) -> str:
        """Utility wrapper that builds the prompt and returns the text."""
        prompt = f"Rewrite and expand the following query with relevant technical keywords for a semantic search engine:\\nQuery: {query}\\nExpanded query:"
        response = self.generate_content(prompt)
        return response.text
