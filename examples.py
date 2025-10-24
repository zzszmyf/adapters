"""
Usage examples for the protocol adapters.

This module demonstrates how to use the adapters to convert outputs
from different protocols to OpenAI Agent SDK format.
"""

import asyncio
from typing import Any, Dict
import sys
import os

# Add parent directory to path to allow imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.factory import AdapterFactory


# ============================================================================
# Example 1: Using the Anthropic Adapter
# ============================================================================

async def example_anthropic_adapter():
    """
    Example of converting an Anthropic API response to OpenAI Agent SDK format.
    """
    print("=" * 70)
    print("Example 1: Anthropic Adapter")
    print("=" * 70)

    # Simulated Anthropic API response
    anthropic_response = {
        "content": [
            {
                "type": "text",
                "text": "Paris is the capital of France. It's known for the Eiffel Tower and has a population of about 2.1 million.",
            },
        ],
        "id": "msg-0123456789abcdef",
        "model": "claude-3-sonnet-20240229",
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 15,
            "output_tokens": 42,
        },
    }

    # Get the Anthropic adapter
    adapter = AdapterFactory.get_adapter("anthropic")

    # Convert to RunResult
    run_result = await adapter.adapt_to_run_result(anthropic_response)

    print(f"\nConverted RunResult:")
    print(f"  Final Output: {run_result.final_output}")
    print(f"  Input: {run_result.input}")
    print(f"  Raw Responses Count: {len(run_result.raw_responses)}")
    print(f"  Usage: {run_result.raw_responses[0].usage}")
    print(f"  Response ID: {run_result.raw_responses[0].response_id}")


# ============================================================================
# Example 2: Using the LangChain Adapter
# ============================================================================

async def example_langchain_adapter():
    """
    Example of converting a LangChain AgentExecutor output to OpenAI Agent SDK format.
    """
    print("\n" + "=" * 70)
    print("Example 2: LangChain Adapter")
    print("=" * 70)

    # Simulated LangChain output
    langchain_output = {
        "input": "What is 25 * 4?",
        "output": "The result of 25 * 4 is 100.",
        "intermediate_steps": [
            # Each step is (AgentAction, observation)
            # We'll represent them as tuples for this example
        ],
        "run_id": "run-langchain-001",
        "input_tokens": 20,
        "output_tokens": 15,
    }

    # Get the LangChain adapter
    adapter = AdapterFactory.get_adapter("langchain")

    # Validate input
    if not adapter.validate_input(langchain_output):
        print("Invalid LangChain output format!")
        return

    # Convert to RunResult
    run_result = await adapter.adapt_to_run_result(langchain_output)

    print(f"\nConverted RunResult:")
    print(f"  Input: {run_result.input}")
    print(f"  Final Output: {run_result.final_output}")
    print(f"  Raw Responses Count: {len(run_result.raw_responses)}")
    print(f"  Usage: {run_result.raw_responses[0].usage}")


# ============================================================================
# Example 3: Using the Adapter Factory
# ============================================================================

def example_adapter_factory():
    """
    Example of using the AdapterFactory to manage adapters.
    """
    print("\n" + "=" * 70)
    print("Example 3: Adapter Factory Management")
    print("=" * 70)

    # List all registered adapters
    print("\nRegistered adapters:")
    for protocol in AdapterFactory.list_protocols():
        print(f"  - {protocol}")

    # Check if a protocol is registered
    is_registered = AdapterFactory.is_registered("anthropic")
    print(f"\nIs 'anthropic' registered? {is_registered}")

    # Get adapter info
    adapters = AdapterFactory.list_adapters()
    print(f"\nTotal adapters registered: {len(adapters)}")

    # Get specific adapter
    anthropic_adapter = AdapterFactory.get_adapter("anthropic")
    print(f"\nGot adapter: {anthropic_adapter.__class__.__name__}")


# ============================================================================
# Example 4: Custom Adapter Registration
# ============================================================================

class CustomProtocolAdapter(AdapterFactory._adapters.get("anthropic", type)):
    """
    Example of creating a custom adapter.
    This demonstrates how to extend the adapter framework.
    """

    def __init__(self):
        """Initialize the custom adapter."""
        self.name = "custom_protocol"
        self.protocol_version = "1.0"

    def validate_input(self, external_output: Any) -> bool:
        """
        Validate custom protocol format.
        """
        if not isinstance(external_output, dict):
            return False
        return "custom_field" in external_output

    async def adapt_to_run_result(self, external_output: Dict, context=None) -> Any:
        """Convert to RunResult."""
        from ..run import RunResult
        from ..run_context import RunContextWrapper

        model_response = await self.adapt_to_model_response(external_output)

        return RunResult(
            input=external_output.get("input", ""),
            new_items=[],
            raw_responses=[model_response],
            final_output=external_output.get("result", ""),
            _last_agent=None,
            input_guardrail_results=[],
            output_guardrail_results=[],
            context_wrapper=RunContextWrapper(context=context),
        )

    async def adapt_to_model_response(self, external_output: Dict) -> Any:
        """Convert to ModelResponse."""
        from ..run import ModelResponse
        from ..usage import Usage

        return ModelResponse(
            output=[{"type": "text", "text": external_output.get("result", "")}],
            usage=Usage(requests=1, input_tokens=0, output_tokens=0, total_tokens=0),
            response_id=external_output.get("id", ""),
        )


async def example_custom_adapter():
    """
    Example of registering and using a custom adapter.
    """
    print("\n" + "=" * 70)
    print("Example 4: Custom Adapter Registration")
    print("=" * 70)

    # Register custom adapter
    try:
        # First, clear the factory to avoid conflicts
        # AdapterFactory.clear()
        # Re-register built-in adapters if needed
        AdapterFactory.register("custom_protocol", CustomProtocolAdapter)
        print("Successfully registered 'custom_protocol' adapter")
    except ValueError as e:
        print(f"Note: {e}")

    # Use the custom adapter
    custom_output = {
        "input": "test input",
        "result": "test result",
        "custom_field": "some custom data",
        "id": "custom-123",
    }

    adapter = AdapterFactory.get_adapter("custom_protocol")
    if adapter.validate_input(custom_output):
        run_result = await adapter.adapt_to_run_result(custom_output)
        print(f"\nCustom adapter result:")
        print(f"  Final Output: {run_result.final_output}")
        print(f"  Input: {run_result.input}")


# ============================================================================
# Example 5: Error Handling
# ============================================================================

async def example_error_handling():
    """
    Example of error handling with adapters.
    """
    print("\n" + "=" * 70)
    print("Example 5: Error Handling")
    print("=" * 70)

    # Try to get non-existent adapter
    try:
        adapter = AdapterFactory.get_adapter("nonexistent")
    except ValueError as e:
        print(f"\nCaught error: {e}")

    # Try to use adapter with invalid input
    anthropic_adapter = AdapterFactory.get_adapter("anthropic")

    invalid_output = {
        "some_field": "value",
        # Missing required 'content' and 'id' fields
    }

    if not anthropic_adapter.validate_input(invalid_output):
        print("\nInput validation failed - output doesn't match expected format")
    else:
        try:
            result = await anthropic_adapter.adapt_to_run_result(invalid_output)
        except ValueError as e:
            print(f"Conversion error: {e}")


# ============================================================================
# Main execution
# ============================================================================

async def main():
    """Run all examples."""
    print("\nRunning Protocol Adapter Examples\n")

    # Example 1: Anthropic Adapter
    await example_anthropic_adapter()

    # Example 2: LangChain Adapter
    await example_langchain_adapter()

    # Example 3: Factory Management
    example_adapter_factory()

    # Example 4: Custom Adapter
    await example_custom_adapter()

    # Example 5: Error Handling
    await example_error_handling()

    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
