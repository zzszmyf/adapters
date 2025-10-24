# Protocol Adapters

This module provides adapters to convert outputs from various AI frameworks and protocols (LangChain, Anthropic SDK, etc.) into the OpenAI Agent SDK's standard format.

## Overview

The adapters follow the **Adapter Pattern** to provide a unified interface for converting different protocol outputs to the OpenAI Agent SDK's `RunResult` and `ModelResponse` formats.

### Key Components

- **`base.py`**: Abstract base class for all adapters (`ExternalProtocolAdapter`)
- **`factory.py`**: Factory for managing adapter registration and instantiation
- **`anthropic_adapter.py`**: Adapter for Anthropic SDK responses
- **`langchain_adapter.py`**: Adapter for LangChain AgentExecutor outputs
- **`examples.py`**: Usage examples and demonstrations

## Quick Start

### Basic Usage

```python
from adapters import AdapterFactory

# Get an adapter
adapter = AdapterFactory.get_adapter("anthropic")

# Convert output
anthropic_response = {
    "content": [{"type": "text", "text": "Hello, world!"}],
    "id": "msg-123",
    "usage": {"input_tokens": 10, "output_tokens": 5}
}

run_result = await adapter.adapt_to_run_result(anthropic_response)
```

### Using with Different Protocols

```python
# Anthropic SDK
anthropic_adapter = AdapterFactory.get_adapter("anthropic")
result = await anthropic_adapter.adapt_to_run_result(anthropic_response)

# LangChain
langchain_adapter = AdapterFactory.get_adapter("langchain")
result = await langchain_adapter.adapt_to_run_result(langchain_output)
```

## Creating Custom Adapters

To create an adapter for a new protocol:

```python
from adapters import ExternalProtocolAdapter

class MyProtocolAdapter(ExternalProtocolAdapter):
    def __init__(self):
        self.name = "my_protocol"

    def validate_input(self, external_output):
        # Check if output matches expected format
        return isinstance(external_output, dict) and "required_field" in external_output

    async def adapt_to_run_result(self, external_output, context=None):
        # Convert to RunResult
        model_response = await self.adapt_to_model_response(external_output)
        return RunResult(
            input=external_output.get("input", ""),
            final_output=external_output.get("output", ""),
            raw_responses=[model_response],
            # ... other fields
        )

    async def adapt_to_model_response(self, external_output):
        # Convert to ModelResponse
        return ModelResponse(
            output=external_output.get("content", []),
            usage=Usage(
                input_tokens=external_output.get("input_tokens", 0),
                output_tokens=external_output.get("output_tokens", 0),
                # ...
            ),
            response_id=external_output.get("id", ""),
        )

# Register the adapter
AdapterFactory.register("my_protocol", MyProtocolAdapter)
```

## Adapter Factory API

### Registering Adapters

```python
# Register a new adapter
AdapterFactory.register("protocol_name", AdapterClass)

# Register with singleton behavior (default)
AdapterFactory.register("protocol_name", AdapterClass, singleton=True)

# Register without singleton behavior
AdapterFactory.register("protocol_name", AdapterClass, singleton=False)
```

### Retrieving Adapters

```python
# Get adapter instance
adapter = AdapterFactory.get_adapter("protocol_name")

# Check if protocol is registered
if AdapterFactory.is_registered("protocol_name"):
    adapter = AdapterFactory.get_adapter("protocol_name")

# List all registered protocols
protocols = AdapterFactory.list_protocols()

# Get all adapters
adapters = AdapterFactory.list_adapters()
```

### Unregistering and Clearing

```python
# Unregister a single adapter
AdapterFactory.unregister("protocol_name")

# Clear all adapters
AdapterFactory.clear()
```

## Supported Protocols

### Anthropic SDK Adapter

Converts Anthropic API responses to OpenAI Agent SDK format.

**Expected Input Format:**
```python
{
    "content": [
        {"type": "text", "text": "..."},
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
```

**Features:**
- Extracts text content
- Handles tool use blocks
- Converts token usage
- Preserves response metadata

### LangChain Adapter

Converts LangChain AgentExecutor outputs to OpenAI Agent SDK format.

**Expected Input Format:**
```python
{
    "input": "user input",
    "output": "agent output",
    "intermediate_steps": [
        (AgentAction(...), "observation"),
        ...
    ],
    "run_id": "run-123",
    "input_tokens": 100,
    "output_tokens": 50,
}
```

**Features:**
- Extracts agent input/output
- Processes intermediate steps
- Converts tool calls
- Handles token usage

## Error Handling

Adapters provide validation and error handling:

```python
adapter = AdapterFactory.get_adapter("anthropic")

# Validate input before conversion
if adapter.validate_input(external_output):
    result = await adapter.adapt_to_run_result(external_output)
else:
    print("Invalid format for this adapter")

# Handle conversion errors
try:
    result = await adapter.adapt_to_run_result(external_output)
except ValueError as e:
    print(f"Conversion failed: {e}")
```

## Examples

Run the examples to see adapters in action:

```bash
python -m adapters.examples
```

This runs demonstrations of:
1. Anthropic adapter usage
2. LangChain adapter usage
3. Factory management
4. Custom adapter registration
5. Error handling

## Design Patterns

### Adapter Pattern
Each protocol adapter implements the `ExternalProtocolAdapter` interface, providing a uniform way to convert different formats.

### Factory Pattern
The `AdapterFactory` manages adapter registration and instantiation, making it easy to add new protocols without modifying existing code.

### Singleton Pattern
By default, adapter instances are cached and reused via the factory for efficiency.

## Architecture

```
adapters/
├── __init__.py              # Package initialization
├── base.py                  # Abstract base class
├── factory.py               # Factory for adapter management
├── anthropic_adapter.py     # Anthropic implementation
├── langchain_adapter.py     # LangChain implementation
├── examples.py              # Usage examples
└── README.md                # This file
```

## Integration with OpenAI Agent SDK

Once converted using an adapter, the output can be used seamlessly with OpenAI Agent SDK:

```python
from adapters import AdapterFactory
from run import Runner

# Convert external protocol output
adapter = AdapterFactory.get_adapter("anthropic")
run_result = await adapter.adapt_to_run_result(anthropic_response)

# Use with Agent SDK
print(f"Final output: {run_result.final_output}")
print(f"Usage: {run_result.raw_responses[0].usage}")
```

## Future Enhancements

- More built-in adapters (Cohere, Hugging Face, etc.)
- Async stream conversion support
- Tool call mapping utilities
- Structured output validation
- Metrics and logging integration

## Contributing

To add a new adapter:

1. Create a new file `{protocol}_adapter.py`
2. Implement `ExternalProtocolAdapter` interface
3. Add validation and conversion logic
4. Register in the factory
5. Add examples and documentation
6. Write tests for the adapter

## License

Same as OpenAI Agent SDK
