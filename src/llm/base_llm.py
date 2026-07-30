from abc import ABC, abstractmethod

class BaseLLM(ABC):
    """
    Abstract interface for all Large Language Model (LLM) providers.

    Every LLM implementation must support selecting an API endpoint,
    analyzing API responses, and generating auxiliary text.
    """
    @abstractmethod
    def select_api(self, user_query, top_k_apis):
        pass

    @abstractmethod
    def analyze_response(self, user_query, endpoint, data):
        pass

    @abstractmethod
    def generate_text(self, prompt, system_prompt):
        pass