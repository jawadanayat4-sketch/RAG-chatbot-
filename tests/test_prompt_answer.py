from src.models import Chunk, Hit
from src.rag import build_prompt, answer

def test_prompt_includes_question_source_and_grounding_instruction():
    hit = Hit(Chunk("Testing checks software behaviour.", "testing.txt", 0), 0.9)
    prompt = build_prompt("What is testing?", [hit])
    assert "What is testing?" in prompt
    assert "testing.txt" in prompt
    assert "ONLY" in prompt

def test_answer_returns_llm_text_and_unique_sources(fake_embed, sample_index):
    class LLM:
        def __call__(self, prompt):
            assert "Question:" in prompt
            return "Testing answer"
    result = answer("both", sample_index, fake_embed, LLM(), k=3, min_score=0.0)
    assert result.text == "Testing answer"
    assert result.sources[0] == "a.txt" or "c.txt" in result.sources

def test_answer_does_not_call_llm_when_no_hits(fake_embed):
    class NeverCall:
        def __call__(self, prompt):
            raise AssertionError("LLM must not be called")
    result = answer("zero", [], fake_embed, NeverCall(), min_score=0.3)
    assert result.text == "I don't know"
    assert result.sources == []
    assert result.hits == []

def test_answer_calls_llm_when_relevant_hit_exists(fake_embed):
    from src.models import Chunk
    class CountingLLM:
        calls = 0
        def __call__(self, prompt):
            self.calls += 1
            return "answer"
    llm = CountingLLM()
    answer("alpha", [Chunk("alpha", "a.txt", 0)], fake_embed, llm, min_score=0.9)
    assert llm.calls == 1
