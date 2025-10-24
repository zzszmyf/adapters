"""
Base adapter class for converting external protocol outputs to OpenAI Agent SDK format.
"""

from abc import ABC, abstractmethod
from typing import Any, Generic, Optional, TypeVar

TContext = TypeVar("TContext")
TExternalOutput = TypeVar("TExternalOutput")


class ExternalProtocolAdapter(ABC, Generic[TExternalOutput]):
    """
    Abstract base class for adapters that convert external protocol outputs
    to OpenAI Agent SDK format.

    This adapter pattern allows you to:
    - Convert outputs from different AI frameworks (LangChain, Anthropic, etc.)
    - Standardize the output format to OpenAI Agent SDK's RunResult
    - Maintain compatibility with the existing agent ecosystem
    """

    @abstractmethod
    async def adapt_to_run_result(
        self,
        external_output: TExternalOutput,
        context: Optional[TContext] = None,
    ) -> "RunResult":
        """
        Convert external protocol output to OpenAI Agent SDK's RunResult.

        Args:
            external_output: The output from the external protocol/framework
            context: Optional context to include in the result

        Returns:
            RunResult: Standardized OpenAI Agent SDK result format
        """
        pass

    @abstractmethod
    async def adapt_to_model_response(
        self,
        external_output: TExternalOutput,
    ) -> "ModelResponse":
        """
        Convert external protocol output to OpenAI Agent SDK's ModelResponse.

        Args:
            external_output: The output from the external protocol/framework

        Returns:
            ModelResponse: Standardized OpenAI Agent SDK model response format
        """
        pass

    @abstractmethod
    def validate_input(self, external_output: Any) -> bool:
        """
        Validate that the input is in the expected format for this adapter.

        Args:
            external_output: The output to validate

        Returns:
            bool: True if input is valid for this adapter
        """
        pass
