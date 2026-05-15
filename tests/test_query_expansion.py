from src.query_expansion import MockGenerativeModel

def test_mock_query_expansion():
    model = MockGenerativeModel()
    
    # Test a query that should hit our deterministic expansion rules
    query = "How do we handle peak load in the system?"
    expanded = model.expand_query(query)
    
    assert "peak load" in expanded
    assert "autoscaling" in expanded
    assert "horizontal scaling" in expanded
    assert expanded != query
    assert len(expanded) > len(query)

def test_mock_query_expansion_no_match():
    model = MockGenerativeModel()
    
    # Test a query with no matches
    query = "What is the meaning of life?"
    expanded = model.expand_query(query)
    
    assert expanded == query
