from abc import ABC, abstractmethod
from typing import Optional

class BaseLLMClient(ABC):
    @abstractmethod
    def ask(self, system_prompt: str, user_prompt: str, **kwargs) -> Optional[str]:
        """Send a prompt to the LLM and return the generated text response."""
        raise NotImplementedError
