"""
Adapter for converting Anthropic SDK outputs to OpenAI Agent SDK format.
"""

from typing import Any, Optional, List
from dataclasses import dataclass

from .base import ExternalProtocolAdapter


@dataclass
class AnthropicResponseOutput:
    """Represents the expected structure of Anthropic API response."""
    content: List[dict]
    id: str
    input_tokens: int
    output_tokens: int
    stop_reason: str = ""
    model: str = ""


class AnthropicAdapter(ExternalProtocolAdapter[dict]):
    """
    Adapter to convert Anthropic SDK API responses to OpenAI Agent SDK format.

    Example Anthropic output structure:
    {
        "content": [
            {"type": "text", "text": "The answer is..."},
            {"type": "tool_use", "id": "...", "name": "...", "input": {...}}
        ],
        "id": "msg-123",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50
        },
        "stop_reason": "end_turn",
        "model": "claude-3-sonnet-20240229"
    }
    """

    def __init__(self):
        """Initialize the Anthropic adapter."""
        self.name = "anthropic"
        self.protocol_version = "1.0"

    def validate_input(self, external_output: Any) -> bool:
        """
        Validate that the input is a valid Anthropic response format.

        Args:
            external_output: The output to validate

        Returns:
            bool: True if input has the expected Anthropic structure
        """
        if not isinstance(external_output, dict):
            return False

        required_keys = {"content", "id"}
        return required_keys.issubset(external_output.keys())

    async def adapt_to_run_result(
        self,
        external_output: dict,
        context: Optional[Any] = None,
    ) -> "RunResult":
        """
        Convert Anthropic response to OpenAI Agent SDK's RunResult.

        Args:
            external_output: Anthropic API response
            context: Optional context for the run

        Returns:
            RunResult: Standardized format
        """
        try:
            from run import RunResult
            from run_context import RunContextWrapper
            from items import RunItem
        except ImportError:
            from ..run import RunResult
            from ..run_context import RunContextWrapper
            from ..items import RunItem

        if not self.validate_input(external_output):
            raise ValueError("Invalid Anthropic response format")

        # Extract content blocks
        content_blocks = external_output.get("content", [])

        # Extract text output (filter out tool use blocks)
        final_output = ""
        new_items: List[RunItem] = []

        for block in content_blocks:
            if block.get("type") == "text":
                final_output = block.get("text", "")
            elif block.get("type") == "tool_use":
                # Tool use blocks can be processed here if needed
                pass

        # Convert to model response
        model_response = await self.adapt_to_model_response(external_output)

        # Create context wrapper
        context_wrapper = RunContextWrapper(context=context)

        # Build and return RunResult
        return RunResult(
            input="",  # Anthropic responses don't typically include input
            new_items=new_items,
            raw_responses=[model_response],
            final_output=final_output,
            _last_agent=None,
            input_guardrail_results=[],
            output_guardrail_results=[],
            context_wrapper=context_wrapper,
        )

    async def adapt_to_model_response(
        self,
        external_output: dict,
    ) -> "ModelResponse":
        """
        Convert Anthropic response to OpenAI Agent SDK's ModelResponse.

        Args:
            external_output: Anthropic API response

        Returns:
            ModelResponse: Standardized model response
        """
        try:
            from run import ModelResponse
            from usage import Usage
        except ImportError:
            from ..run import ModelResponse
            from ..usage import Usage

        # Extract usage information
        usage_info = external_output.get("usage", {})
        input_tokens = usage_info.get("input_tokens", 0)
        output_tokens = usage_info.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # Create usage object
        usage = Usage(
            requests=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

        # Get content blocks as output
        output_content = external_output.get("content", [])

        # Create and return ModelResponse
        return ModelResponse(
            output=output_content,
            usage=usage,
            response_id=external_output.get("id", ""),
        )

    async def extract_tool_uses(self, external_output: dict) -> List[dict]:
        """
        Extract tool use blocks from Anthropic response.

        Args:
            external_output: Anthropic API response

        Returns:
            List of tool use blocks
        """
        content_blocks = external_output.get("content", [])
        tool_uses = [block for block in content_blocks if block.get("type") == "tool_use"]
        return tool_uses

    async def extract_text_content(self, external_output: dict) -> str:
        """
        Extract all text content from Anthropic response.

        Args:
            external_output: Anthropic API response

        Returns:
            Combined text content
        """
        content_blocks = external_output.get("content", [])
        text_blocks = [
            block.get("text", "") for block in content_blocks if block.get("type") == "text"
        ]
        return "".join(text_blocks)
