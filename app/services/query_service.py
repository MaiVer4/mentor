from typing import Tuple
from app.core.query import Query
from app.core.answer import Answer
from app.core.retrieval_result import RetrievalResult
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.builders.prompt_builder import PromptBuilder


class QueryService:
    def __init__(self, engine: KnowledgeEngine, prompt_builder: PromptBuilder | None = None):
        self.engine = engine
        self.prompt_builder = prompt_builder or PromptBuilder()

    def retrieve(self, query: Query) -> RetrievalResult:
        return self.engine.retrieve(query)

    def prepare_prompt(self, query: Query) -> Tuple[str, RetrievalResult]:
        result = self.engine.retrieve(query)
        prompt = self.prompt_builder.build(query, result.chunks)
        return prompt, result

    def create_answer(self, prompt: str, response_text: str, retrieval_result: RetrievalResult) -> Answer:
        metadata = {
            "query": retrieval_result.query.text,
            "retrieved_chunks": [chunk.id for chunk in retrieval_result.chunks],
            **retrieval_result.metadata,
        }
        return Answer(prompt=prompt, response_text=response_text, metadata=metadata)
