"""
Simplified demo of protocol adapters without external dependencies.

This demo shows how the adapters work without requiring the full OpenAI SDK.
"""

import asyncio
from typing import Any, Dict, List
from dataclasses import dataclass, field

# ============================================================================
# Mock Classes (simulating OpenAI Agent SDK classes)
# ============================================================================

@dataclass
class Usage:
    """Mock Usage class."""
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_tokens_details: Dict = field(default_factory=dict)
    output_tokens_details: Dict = field(default_factory=dict)

    def add(self, other: "Usage") -> None:
        """Add another Usage to this one."""
        if other:
            self.requests += other.requests
            self.input_tokens += other.input_tokens
            self.output_tokens += other.output_tokens
            self.total_tokens += other.total_tokens

    def __str__(self) -> str:
        return (
            f"Usage(requests={self.requests}, input_tokens={self.input_tokens}, "
            f"output_tokens={self.output_tokens}, total_tokens={self.total_tokens})"
        )


@dataclass
class ModelResponse:
    """Mock ModelResponse class."""
    output: List[Dict[str, Any]]
    usage: Usage
    response_id: str


@dataclass
class RunContextWrapper:
    """Mock RunContextWrapper class."""
    context: Any = None


@dataclass
class RunResult:
    """Mock RunResult class."""
    input: Any
    new_items: List = field(default_factory=list)
    raw_responses: List[ModelResponse] = field(default_factory=list)
    final_output: Any = None
    _last_agent: Any = None
    input_guardrail_results: List = field(default_factory=list)
    output_guardrail_results: List = field(default_factory=list)
    context_wrapper: RunContextWrapper = field(default_factory=RunContextWrapper)


# ============================================================================
# Adapter Base Class
# ============================================================================

from abc import ABC, abstractmethod


class ExternalProtocolAdapter(ABC):
    """Abstract base class for protocol adapters."""

    @abstractmethod
    async def adapt_to_run_result(
        self,
        external_output: Dict,
        context: Any = None,
    ) -> RunResult:
        """Convert external protocol output to RunResult."""
        pass

    @abstractmethod
    async def adapt_to_model_response(
        self,
        external_output: Dict,
    ) -> ModelResponse:
        """Convert external protocol output to ModelResponse."""
        pass

    @abstractmethod
    def validate_input(self, external_output: Any) -> bool:
        """Validate that input matches expected format."""
        pass


# ============================================================================
# Anthropic Adapter
# ============================================================================

class AnthropicAdapter(ExternalProtocolAdapter):
    """Adapter for Anthropic API responses."""

    def __init__(self):
        self.name = "anthropic"
        self.protocol_version = "1.0"

    def validate_input(self, external_output: Any) -> bool:
        """Validate Anthropic response format."""
        if not isinstance(external_output, dict):
            return False
        required_keys = {"content", "id"}
        return required_keys.issubset(external_output.keys())

    async def adapt_to_run_result(
        self,
        external_output: dict,
        context: Any = None,
    ) -> RunResult:
        """Convert Anthropic response to RunResult."""
        if not self.validate_input(external_output):
            raise ValueError("Invalid Anthropic response format")

        content_blocks = external_output.get("content", [])
        final_output = ""

        for block in content_blocks:
            if block.get("type") == "text":
                final_output = block.get("text", "")

        model_response = await self.adapt_to_model_response(external_output)

        return RunResult(
            input="",
            new_items=[],
            raw_responses=[model_response],
            final_output=final_output,
            _last_agent=None,
            input_guardrail_results=[],
            output_guardrail_results=[],
            context_wrapper=RunContextWrapper(context=context),
        )

    async def adapt_to_model_response(
        self,
        external_output: dict,
    ) -> ModelResponse:
        """Convert Anthropic response to ModelResponse."""
        usage_info = external_output.get("usage", {})
        input_tokens = usage_info.get("input_tokens", 0)
        output_tokens = usage_info.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        usage = Usage(
            requests=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

        output_content = external_output.get("content", [])

        return ModelResponse(
            output=output_content,
            usage=usage,
            response_id=external_output.get("id", ""),
        )

    async def extract_tool_uses(self, external_output: dict) -> List[dict]:
        """Extract tool use blocks from Anthropic response."""
        content_blocks = external_output.get("content", [])
        tool_uses = [block for block in content_blocks if block.get("type") == "tool_use"]
        return tool_uses

    async def extract_text_content(self, external_output: dict) -> str:
        """Extract all text content from Anthropic response."""
        content_blocks = external_output.get("content", [])
        text_blocks = [
            block.get("text", "") for block in content_blocks if block.get("type") == "text"
        ]
        return "".join(text_blocks)


# ============================================================================
# LangChain Adapter
# ============================================================================

class LangChainAdapter(ExternalProtocolAdapter):
    """Adapter for LangChain AgentExecutor outputs."""

    def __init__(self):
        self.name = "langchain"
        self.protocol_version = "1.0"

    def validate_input(self, external_output: Any) -> bool:
        """Validate LangChain output format."""
        if not isinstance(external_output, dict):
            return False
        required_keys = {"input", "output"}
        return required_keys.issubset(external_output.keys())

    async def adapt_to_run_result(
        self,
        external_output: dict,
        context: Any = None,
    ) -> RunResult:
        """Convert LangChain output to RunResult."""
        if not self.validate_input(external_output):
            raise ValueError("Invalid LangChain output format")

        original_input = external_output.get("input", "")
        final_output = external_output.get("output", "")
        model_response = await self.adapt_to_model_response(external_output)

        return RunResult(
            input=original_input,
            new_items=[],
            raw_responses=[model_response],
            final_output=final_output,
            _last_agent=None,
            input_guardrail_results=[],
            output_guardrail_results=[],
            context_wrapper=RunContextWrapper(context=context),
        )

    async def adapt_to_model_response(
        self,
        external_output: dict,
    ) -> ModelResponse:
        """Convert LangChain output to ModelResponse."""
        input_tokens = external_output.get("input_tokens", 0)
        output_tokens = external_output.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        usage = Usage(
            requests=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

        return ModelResponse(
            output=[{"type": "text", "text": str(external_output.get("output", ""))}],
            usage=usage,
            response_id=external_output.get("run_id", ""),
        )


# ============================================================================
# Adapter Factory
# ============================================================================

class AdapterFactory:
    """Factory for managing protocol adapters."""

    _adapters: Dict[str, type] = {}
    _instances: Dict[str, ExternalProtocolAdapter] = {}

    @classmethod
    def register(cls, protocol_name: str, adapter_class: type) -> None:
        """Register a new adapter."""
        if protocol_name in cls._adapters:
            raise ValueError(f"Protocol '{protocol_name}' is already registered")
        cls._adapters[protocol_name] = adapter_class
        cls._instances[protocol_name] = adapter_class()

    @classmethod
    def get_adapter(cls, protocol_name: str) -> ExternalProtocolAdapter:
        """Get an adapter instance."""
        if protocol_name not in cls._adapters:
            raise ValueError(
                f"Unknown protocol: '{protocol_name}'. "
                f"Available: {', '.join(cls.list_protocols())}"
            )
        return cls._instances[protocol_name]

    @classmethod
    def list_protocols(cls) -> list:
        """List all registered protocols."""
        return list(cls._adapters.keys())

    @classmethod
    def is_registered(cls, protocol_name: str) -> bool:
        """Check if protocol is registered."""
        return protocol_name in cls._adapters


# Register built-in adapters
AdapterFactory.register("anthropic", AnthropicAdapter)
AdapterFactory.register("langchain", LangChainAdapter)


# ============================================================================
# Demo Examples
# ============================================================================

async def demo_anthropic_adapter():
    """Demo: Converting Anthropic API response."""
    print("=" * 70)
    print("Demo 1: Anthropic Adapter")
    print("=" * 70)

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

    adapter = AdapterFactory.get_adapter("anthropic")
    run_result = await adapter.adapt_to_run_result(anthropic_response)

    print(f"\n✓ Successfully converted Anthropic response to RunResult")
    print(f"  Final Output: {run_result.final_output}")
    print(f"  Input: {run_result.input or '(empty)'}")
    print(f"  Raw Responses Count: {len(run_result.raw_responses)}")
    print(f"  Usage: {run_result.raw_responses[0].usage}")
    print(f"  Response ID: {run_result.raw_responses[0].response_id}")


async def demo_langchain_adapter():
    """Demo: Converting LangChain output."""
    print("\n" + "=" * 70)
    print("Demo 2: LangChain Adapter")
    print("=" * 70)

    langchain_output = {
        "input": "What is 25 * 4?",
        "output": "The result of 25 * 4 is 100.",
        "intermediate_steps": [],
        "run_id": "run-langchain-001",
        "input_tokens": 20,
        "output_tokens": 15,
    }

    adapter = AdapterFactory.get_adapter("langchain")

    if not adapter.validate_input(langchain_output):
        print("✗ Invalid LangChain output format!")
        return

    run_result = await adapter.adapt_to_run_result(langchain_output)

    print(f"\n✓ Successfully converted LangChain output to RunResult")
    print(f"  Input: {run_result.input}")
    print(f"  Final Output: {run_result.final_output}")
    print(f"  Raw Responses Count: {len(run_result.raw_responses)}")
    print(f"  Usage: {run_result.raw_responses[0].usage}")
    print(f"  Response ID: {run_result.raw_responses[0].response_id}")


def demo_adapter_factory():
    """Demo: Adapter Factory management."""
    print("\n" + "=" * 70)
    print("Demo 3: Adapter Factory Management")
    print("=" * 70)

    print("\n✓ Registered adapters:")
    for protocol in AdapterFactory.list_protocols():
        print(f"  - {protocol}")

    print(f"\n✓ Is 'anthropic' registered? {AdapterFactory.is_registered('anthropic')}")
    print(f"✓ Is 'nonexistent' registered? {AdapterFactory.is_registered('nonexistent')}")

    print(f"\n✓ Total adapters registered: {len(AdapterFactory.list_protocols())}")

    adapter = AdapterFactory.get_adapter("anthropic")
    print(f"✓ Got adapter instance: {adapter.__class__.__name__}")


async def demo_error_handling():
    """Demo: Error handling."""
    print("\n" + "=" * 70)
    print("Demo 4: Error Handling")
    print("=" * 70)

    # Try to get non-existent adapter
    try:
        adapter = AdapterFactory.get_adapter("nonexistent")
    except ValueError as e:
        print(f"\n✓ Caught expected error: {e}")

    # Try to use adapter with invalid input
    anthropic_adapter = AdapterFactory.get_adapter("anthropic")
    invalid_output = {"some_field": "value"}

    if not anthropic_adapter.validate_input(invalid_output):
        print("\n✓ Input validation failed as expected")
        print(f"  Output doesn't match Anthropic format (missing 'content' and 'id')")
    else:
        try:
            result = await anthropic_adapter.adapt_to_run_result(invalid_output)
        except ValueError as e:
            print(f"\n✓ Conversion error caught: {e}")


async def demo_tool_extraction():
    """Demo: Tool call extraction."""
    print("\n" + "=" * 70)
    print("Demo 5: Tool Use Extraction (Anthropic)")
    print("=" * 70)

    response_with_tools = {
        "content": [
            {"type": "text", "text": "I'll help you with that."},
            {
                "type": "tool_use",
                "id": "tool-call-1",
                "name": "calculator",
                "input": {"operation": "multiply", "x": 25, "y": 4},
            },
            {
                "type": "tool_use",
                "id": "tool-call-2",
                "name": "search",
                "input": {"query": "Paris population"},
            },
        ],
        "id": "msg-456",
        "usage": {"input_tokens": 30, "output_tokens": 50},
    }

    adapter = AdapterFactory.get_adapter("anthropic")

    # Extract tool uses
    tool_uses = await adapter.extract_tool_uses(response_with_tools)
    print(f"\n✓ Extracted {len(tool_uses)} tool calls:")
    for i, tool in enumerate(tool_uses, 1):
        print(f"  {i}. {tool['name']} (ID: {tool['id']})")
        print(f"     Input: {tool['input']}")

    # Extract text
    text = await adapter.extract_text_content(response_with_tools)
    print(f"\n✓ Extracted text content:")
    print(f"  '{text}'")


async def main():
    """Run all demos."""
    print("\n" + "🚀 " * 35)
    print("\nProtocol Adapter Demonstration\n")
    print("🚀 " * 35 + "\n")

    await demo_anthropic_adapter()
    await demo_langchain_adapter()
    demo_adapter_factory()
    await demo_error_handling()
    await demo_tool_extraction()

    print("\n" + "=" * 70)
    print("✓ All demos completed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
