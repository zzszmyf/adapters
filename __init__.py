"""
Protocol adapters for converting external protocol outputs to OpenAI Agent SDK format.

This module provides adapters to convert outputs from various AI frameworks and protocols
(LangChain, Anthropic SDK, etc.) into the OpenAI Agent SDK's standard format.
"""

from .base import ExternalProtocolAdapter
from .factory import AdapterFactory
from .langchain_adapter import LangChainAdapter
from .anthropic_adapter import AnthropicAdapter

__all__ = [
    "ExternalProtocolAdapter",
    "AdapterFactory",
    "LangChainAdapter",
    "AnthropicAdapter",
]
