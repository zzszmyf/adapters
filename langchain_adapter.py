"""
Adapter for converting LangChain outputs to OpenAI Agent SDK format.
"""

from typing import Any, Optional, List
from dataclasses import dataclass

from .base import ExternalProtocolAdapter


@dataclass
class LangChainAgentOutput:
    """Represents the expected structure of LangChain AgentExecutor output."""
    input: str
    output: Any
    intermediate_steps: List[tuple] = None
    input_tokens: int = 0
    output_tokens: int = 0
    run_id: str = ""


class LangChainAdapter(ExternalProtocolAdapter[dict]):
    """
    Adapter to convert LangChain AgentExecutor outputs to OpenAI Agent SDK format.

    Example LangChain output structure:
    {
        "input": "What is the capital of France?",
        "output": "The capital of France is Paris.",
        "intermediate_steps": [
            (AgentAction(...), "Some observation"),
            ...
        ],
        "run_id": "run-123",
        "input_tokens": 100,
        "output_tokens": 50,
    }
    """

    def __init__(self):
        """Initialize the LangChain adapter."""
        self.name = "langchain"
        self.protocol_version = "1.0"

    def validate_input(self, external_output: Any) -> bool:
        """
        Validate that the input is a valid LangChain output format.

        Args:
            external_output: The output to validate

        Returns:
            bool: True if input has the expected LangChain structure
        """
        if not isinstance(external_output, dict):
            return False

        required_keys = {"input", "output"}
        return required_keys.issubset(external_output.keys())

    async def adapt_to_run_result(
        self,
        external_output: dict,
        context: Optional[Any] = None,
    ) -> "RunResult":
        """
        Convert LangChain output to OpenAI Agent SDK's RunResult.

        Args:
            external_output: LangChain AgentExecutor output
            context: Optional context for the run

        Returns:
            RunResult: Standardized format
        """
        try:
            from run import RunResult
            from run_context import RunContextWrapper
            from items import RunItem, TextItem
        except ImportError:
            from ..run import RunResult
            from ..run_context import RunContextWrapper
            from ..items import RunItem, TextItem

        if not self.validate_input(external_output):
            raise ValueError("Invalid LangChain output format")

        # Extract basic information
        original_input = external_output.get("input", "")
        final_output = external_output.get("output", "")

        # Convert intermediate steps to RunItems
        new_items: List[RunItem] = []
        intermediate_steps = external_output.get("intermediate_steps", [])

        for step_idx, (action, observation) in enumerate(intermediate_steps):
            # Create text item for the action and observation
            step_text = f"Step {step_idx + 1}: {str(action)}\nObservation: {observation}"
            # Note: You may need to adjust this based on your actual RunItem types
            # This is a simplified version

        # Convert to model response
        model_response = await self.adapt_to_model_response(external_output)

        # Create context wrapper
        context_wrapper = RunContextWrapper(context=context)

        # Build and return RunResult
        return RunResult(
            input=original_input,
            new_items=new_items,
            raw_responses=[model_response],
            final_output=final_output,
            _last_agent=None,  # LangChain doesn't have explicit agent tracking
            input_guardrail_results=[],
            output_guardrail_results=[],
            context_wrapper=context_wrapper,
        )

    async def adapt_to_model_response(
        self,
        external_output: dict,
    ) -> "ModelResponse":
        """
        Convert LangChain output to OpenAI Agent SDK's ModelResponse.

        Args:
            external_output: LangChain output dictionary

        Returns:
            ModelResponse: Standardized model response
        """
        try:
            from run import ModelResponse
            from usage import Usage
        except ImportError:
            from ..run import ModelResponse
            from ..usage import Usage

        # Extract token usage information
        input_tokens = external_output.get("input_tokens", 0)
        output_tokens = external_output.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # Create usage object
        usage = Usage(
            requests=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

        # Create and return ModelResponse
        return ModelResponse(
            output=[{"type": "text", "text": str(external_output.get("output", ""))}],
            usage=usage,
            response_id=external_output.get("run_id", ""),
        )

    async def adapt_tool_calls(
        self,
        intermediate_steps: List[tuple],
    ) -> List[dict]:
        """
        Convert LangChain intermediate steps to tool call items.

        Args:
            intermediate_steps: List of (AgentAction, observation) tuples from LangChain

        Returns:
            List of formatted tool calls
        """
        tool_calls = []

        for action, observation in intermediate_steps:
            tool_call = {
                "tool": getattr(action, "tool", "unknown"),
                "input": getattr(action, "tool_input", {}),
                "observation": observation,
                "log": getattr(action, "log", ""),
            }
            tool_calls.append(tool_call)

        return tool_calls
