"""
Factory functions for creating LLM-related services.

This module instantiates the configured LLM provider based on the
`LLM_PROVIDER` environment variable and provides helper functions
for creating both the main chatbot LLM and the query reformulation service.
"""

import os
from dotenv import load_dotenv
from .gemini_llm import GeminiLLM
from .qwen_llm import QwenLLM
from .claude_llm import ClaudeLLM
from .reformulator import QueryReformulator

load_dotenv()
provider = os.getenv("LLM_PROVIDER")

def get_llm():
    """
    Creates and returns the configured LLM provider.

    The provider is selected based on the `LLM_PROVIDER` environment
    variable. Supported providers include Gemini, Qwen, and Claude.

    Returns:
        BaseLLM: An initialized LLM implementation.

    Raises:
        ValueError: If the configured provider is not supported.
    """
    if provider == "gemini":
        return GeminiLLM()
    
    elif provider == "qwen":
        return QwenLLM()

    elif provider == "claude":
        return ClaudeLLM()
    
    raise ValueError(f"Unknown provider: {provider}")

def get_reformulator_llm():
    """
    Creates a query reformulation service using the configured LLM provider.

    The selected LLM is wrapped in a `QueryReformulator`, which is responsible
    for rewriting user queries into clearer, more retrieval-friendly versions
    before semantic search.

    Returns:
        QueryReformulator: Configured query reformulation service.
    """
    if provider == "gemini":
        llm = GeminiLLM()
    
    elif provider == "qwen":
        llm = QwenLLM()

    elif provider == "claude":
        llm = ClaudeLLM()
    
    return QueryReformulator(llm_client = llm)
    