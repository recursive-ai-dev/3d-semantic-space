import pytest
from semantic_engine import SemanticEngine

@pytest.fixture(scope="module")
def engine():
    return SemanticEngine(model_name="en_core_web_md")

def test_semantic_engine_initialization(engine):
    assert engine is not None
    assert engine.nlp is not None

def test_process_prompt_question(engine):
    result = engine.process_prompt("Will the bank transfer my money tomorrow?")
    assert result["intent"] == "QUESTION"
    assert result["vantage_point"] == "ORBIT"
    assert "base_concept" in result
    assert result["base_concept"] is not None
    assert len(result["tokens"]) > 0

def test_process_prompt_statement(engine):
    result = engine.process_prompt("The quick brown fox jumped over the lazy dog.")
    assert result["intent"] == "STATEMENT/COMMAND"
    assert result["vantage_point"] == "LOCKED_90"

def test_global_orientation(engine):
    result = engine.process_prompt("It will fail.")
    assert "global_orientation_euler" in result
    assert len(result["global_orientation_euler"]) == 3

def test_context_cone(engine):
    result = engine.process_prompt("The quick brown fox jumped over the lazy dog.")
    assert "context_cone" in result
    assert isinstance(result["context_cone"], list)
    assert len(result["context_cone"]) <= 5
