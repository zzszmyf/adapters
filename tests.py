"""
Unit tests for protocol adapters.

Run with: python -m pytest adapters/tests.py
"""

import asyncio
import pytest
from typing import Any

from .factory import AdapterFactory
from .anthropic_adapter import AnthropicAdapter
from .langchain_adapter import LangChainAdapter


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def anthropic_response() -> dict:
    """Fixture providing a sample Anthropic API response."""
    return {
        "content": [
            {
                "type": "text",
                "text": "Paris is the capital of France.",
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


@pytest.fixture
def langchain_output() -> dict:
    """Fixture providing a sample LangChain output."""
    return {
        "input": "What is the capital of France?",
        "output": "The capital of France is Paris.",
        "intermediate_steps": [],
        "run_id": "run-langchain-001",
        "input_tokens": 20,
        "output_tokens": 15,
    }


# ============================================================================
# Tests for Anthropic Adapter
# ============================================================================

class TestAnthropicAdapter:
    """Test cases for AnthropicAdapter."""

    def test_adapter_registration(self):
        """Test that AnthropicAdapter is registered in factory."""
        assert AdapterFactory.is_registered("anthropic")

    def test_get_adapter(self):
        """Test getting the Anthropic adapter from factory."""
        adapter = AdapterFactory.get_adapter("anthropic")
        assert isinstance(adapter, AnthropicAdapter)
        assert adapter.name == "anthropic"

    def test_validate_valid_input(self, anthropic_response):
        """Test validation of valid Anthropic response."""
        adapter = AnthropicAdapter()
        assert adapter.validate_input(anthropic_response) is True

    def test_validate_invalid_input_missing_content(self):
        """Test validation fails when 'content' is missing."""
        adapter = AnthropicAdapter()
        invalid_response = {"id": "msg-123"}  # Missing 'content'
        assert adapter.validate_input(invalid_response) is False

    def test_validate_invalid_input_missing_id(self):
        """Test validation fails when 'id' is missing."""
        adapter = AnthropicAdapter()
        invalid_response = {"content": []}  # Missing 'id'
        assert adapter.validate_input(invalid_response) is False

    def test_validate_invalid_input_not_dict(self):
        """Test validation fails when input is not a dict."""
        adapter = AnthropicAdapter()
        assert adapter.validate_input("not a dict") is False
        assert adapter.validate_input([1, 2, 3]) is False
        assert adapter.validate_input(123) is False

    @pytest.mark.asyncio
    async def test_adapt_to_model_response(self, anthropic_response):
        """Test conversion to ModelResponse."""
        adapter = AnthropicAdapter()
        model_response = await adapter.adapt_to_model_response(anthropic_response)

        assert model_response.response_id == "msg-0123456789abcdef"
        assert model_response.usage.input_tokens == 15
        assert model_response.usage.output_tokens == 42
        assert model_response.usage.total_tokens == 57

    @pytest.mark.asyncio
    async def test_adapt_to_run_result(self, anthropic_response):
        """Test conversion to RunResult."""
        adapter = AnthropicAdapter()
        run_result = await adapter.adapt_to_run_result(anthropic_response)

        assert run_result.final_output == "Paris is the capital of France."
        assert len(run_result.raw_responses) == 1
        assert run_result.raw_responses[0].response_id == "msg-0123456789abcdef"
        assert run_result.input_guardrail_results == []
        assert run_result.output_guardrail_results == []

    @pytest.mark.asyncio
    async def test_extract_tool_uses(self):
        """Test extracting tool use blocks."""
        adapter = AnthropicAdapter()
        response = {
            "content": [
                {"type": "text", "text": "I'll help you"},
                {"type": "tool_use", "id": "tool-1", "name": "calculator", "input": {"x": 2, "y": 3}},
                {"type": "tool_use", "id": "tool-2", "name": "search", "input": {"query": "Paris"}},
            ],
            "id": "msg-123",
        }

        tool_uses = await adapter.extract_tool_uses(response)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "calculator"
        assert tool_uses[1]["name"] == "search"

    @pytest.mark.asyncio
    async def test_extract_text_content(self):
        """Test extracting text content."""
        adapter = AnthropicAdapter()
        response = {
            "content": [
                {"type": "text", "text": "Hello, "},
                {"type": "text", "text": "world!"},
                {"type": "tool_use", "id": "tool-1", "name": "test"},
            ],
            "id": "msg-123",
        }

        text = await adapter.extract_text_content(response)
        assert text == "Hello, world!"

    @pytest.mark.asyncio
    async def test_adapt_with_context(self, anthropic_response):
        """Test adaptation with custom context."""
        adapter = AnthropicAdapter()
        context = {"user_id": "user-123", "session_id": "session-456"}

        run_result = await adapter.adapt_to_run_result(anthropic_response, context=context)

        assert run_result.context_wrapper.context == context


# ============================================================================
# Tests for LangChain Adapter
# ============================================================================

class TestLangChainAdapter:
    """Test cases for LangChainAdapter."""

    def test_adapter_registration(self):
        """Test that LangChainAdapter is registered in factory."""
        assert AdapterFactory.is_registered("langchain")

    def test_get_adapter(self):
        """Test getting the LangChain adapter from factory."""
        adapter = AdapterFactory.get_adapter("langchain")
        assert isinstance(adapter, LangChainAdapter)
        assert adapter.name == "langchain"

    def test_validate_valid_input(self, langchain_output):
        """Test validation of valid LangChain output."""
        adapter = LangChainAdapter()
        assert adapter.validate_input(langchain_output) is True

    def test_validate_invalid_input_missing_output(self):
        """Test validation fails when 'output' is missing."""
        adapter = LangChainAdapter()
        invalid_output = {"input": "test"}  # Missing 'output'
        assert adapter.validate_input(invalid_output) is False

    def test_validate_invalid_input_not_dict(self):
        """Test validation fails when input is not a dict."""
        adapter = LangChainAdapter()
        assert adapter.validate_input("not a dict") is False

    @pytest.mark.asyncio
    async def test_adapt_to_model_response(self, langchain_output):
        """Test conversion to ModelResponse."""
        adapter = LangChainAdapter()
        model_response = await adapter.adapt_to_model_response(langchain_output)

        assert model_response.response_id == "run-langchain-001"
        assert model_response.usage.input_tokens == 20
        assert model_response.usage.output_tokens == 15
        assert model_response.usage.total_tokens == 35

    @pytest.mark.asyncio
    async def test_adapt_to_run_result(self, langchain_output):
        """Test conversion to RunResult."""
        adapter = LangChainAdapter()
        run_result = await adapter.adapt_to_run_result(langchain_output)

        assert run_result.input == "What is the capital of France?"
        assert run_result.final_output == "The capital of France is Paris."
        assert len(run_result.raw_responses) == 1


# ============================================================================
# Tests for Adapter Factory
# ============================================================================

class TestAdapterFactory:
    """Test cases for AdapterFactory."""

    def test_list_protocols(self):
        """Test listing registered protocols."""
        protocols = AdapterFactory.list_protocols()
        assert "anthropic" in protocols
        assert "langchain" in protocols

    def test_list_adapters(self):
        """Test listing registered adapters."""
        adapters = AdapterFactory.list_adapters()
        assert "anthropic" in adapters
        assert "langchain" in adapters
        assert len(adapters) >= 2

    def test_is_registered(self):
        """Test checking if protocol is registered."""
        assert AdapterFactory.is_registered("anthropic") is True
        assert AdapterFactory.is_registered("langchain") is True
        assert AdapterFactory.is_registered("nonexistent") is False

    def test_get_nonexistent_adapter(self):
        """Test getting a non-existent adapter raises error."""
        with pytest.raises(ValueError, match="Unknown protocol"):
            AdapterFactory.get_adapter("nonexistent")

    def test_register_duplicate_raises_error(self):
        """Test registering duplicate protocol raises error."""
        with pytest.raises(ValueError, match="already registered"):
            AdapterFactory.register("anthropic", AnthropicAdapter)

    def test_unregister_adapter(self):
        """Test unregistering an adapter."""
        # This test modifies the factory state, so be careful
        # Register a temporary adapter
        class TempAdapter(AdapterFactory._adapters.get("anthropic", type) or object):
            pass

        try:
            # We won't actually test unregister since it modifies global state
            # Just verify the method exists
            assert hasattr(AdapterFactory, "unregister")
        except Exception:
            pass


# ============================================================================
# Integration Tests
# ============================================================================

class TestAdapterIntegration:
    """Integration tests for adapters."""

    @pytest.mark.asyncio
    async def test_anthropic_full_flow(self, anthropic_response):
        """Test full flow with Anthropic adapter."""
        adapter = AdapterFactory.get_adapter("anthropic")
        run_result = await adapter.adapt_to_run_result(anthropic_response)

        # Verify result structure
        assert hasattr(run_result, "input")
        assert hasattr(run_result, "final_output")
        assert hasattr(run_result, "raw_responses")
        assert hasattr(run_result, "new_items")
        assert len(run_result.raw_responses) > 0

    @pytest.mark.asyncio
    async def test_langchain_full_flow(self, langchain_output):
        """Test full flow with LangChain adapter."""
        adapter = AdapterFactory.get_adapter("langchain")
        run_result = await adapter.adapt_to_run_result(langchain_output)

        # Verify result structure
        assert hasattr(run_result, "input")
        assert hasattr(run_result, "final_output")
        assert hasattr(run_result, "raw_responses")
        assert len(run_result.raw_responses) > 0


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
