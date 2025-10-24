"""
Factory for managing and instantiating protocol adapters.
"""

from typing import Dict, Type, Optional
from .base import ExternalProtocolAdapter
from .langchain_adapter import LangChainAdapter
from .anthropic_adapter import AnthropicAdapter


class AdapterFactory:
    """
    Factory class for registering and retrieving protocol adapters.

    This factory manages adapters for different protocols and provides a unified
    interface for adapter instantiation and management.

    Example usage:
        # Register a custom adapter
        AdapterFactory.register("custom_protocol", CustomAdapter)

        # Get an adapter instance
        adapter = AdapterFactory.get_adapter("langchain")

        # List all available adapters
        adapters = AdapterFactory.list_adapters()
    """

    _adapters: Dict[str, Type[ExternalProtocolAdapter]] = {}
    _instances: Dict[str, ExternalProtocolAdapter] = {}

    @classmethod
    def register(
        cls,
        protocol_name: str,
        adapter_class: Type[ExternalProtocolAdapter],
        singleton: bool = True,
    ) -> None:
        """
        Register a new adapter for a protocol.

        Args:
            protocol_name: The name of the protocol (e.g., "langchain", "anthropic")
            adapter_class: The adapter class to register
            singleton: If True, adapter instances are cached and reused

        Raises:
            ValueError: If the adapter_class is not a subclass of ExternalProtocolAdapter
            ValueError: If the protocol is already registered
        """
        if not issubclass(adapter_class, ExternalProtocolAdapter):
            raise ValueError(
                f"{adapter_class.__name__} must be a subclass of ExternalProtocolAdapter"
            )

        if protocol_name in cls._adapters:
            raise ValueError(f"Protocol '{protocol_name}' is already registered")

        cls._adapters[protocol_name] = adapter_class

        if singleton:
            cls._instances[protocol_name] = adapter_class()

    @classmethod
    def unregister(cls, protocol_name: str) -> None:
        """
        Unregister an adapter for a protocol.

        Args:
            protocol_name: The name of the protocol to unregister

        Raises:
            KeyError: If the protocol is not registered
        """
        if protocol_name not in cls._adapters:
            raise KeyError(f"Protocol '{protocol_name}' is not registered")

        del cls._adapters[protocol_name]
        if protocol_name in cls._instances:
            del cls._instances[protocol_name]

    @classmethod
    def get_adapter(cls, protocol_name: str) -> ExternalProtocolAdapter:
        """
        Get an adapter instance for a protocol.

        Args:
            protocol_name: The name of the protocol (e.g., "langchain", "anthropic")

        Returns:
            ExternalProtocolAdapter: An instance of the adapter

        Raises:
            ValueError: If the protocol is not registered
        """
        if protocol_name not in cls._adapters:
            raise ValueError(
                f"Unknown protocol: '{protocol_name}'. "
                f"Available protocols: {', '.join(cls.list_protocols())}"
            )

        # Return cached instance if available
        if protocol_name in cls._instances:
            return cls._instances[protocol_name]

        # Otherwise create a new instance
        adapter_class = cls._adapters[protocol_name]
        return adapter_class()

    @classmethod
    def list_protocols(cls) -> list[str]:
        """
        List all registered protocol names.

        Returns:
            list[str]: List of registered protocol names
        """
        return list(cls._adapters.keys())

    @classmethod
    def list_adapters(cls) -> Dict[str, Type[ExternalProtocolAdapter]]:
        """
        Get all registered adapters.

        Returns:
            Dict[str, Type[ExternalProtocolAdapter]]: Dictionary mapping protocol names to adapter classes
        """
        return cls._adapters.copy()

    @classmethod
    def is_registered(cls, protocol_name: str) -> bool:
        """
        Check if a protocol is registered.

        Args:
            protocol_name: The name of the protocol to check

        Returns:
            bool: True if the protocol is registered, False otherwise
        """
        return protocol_name in cls._adapters

    @classmethod
    def clear(cls) -> None:
        """
        Clear all registered adapters.

        This is useful for testing or resetting the factory state.
        """
        cls._adapters.clear()
        cls._instances.clear()


# Register built-in adapters
def _register_builtin_adapters():
    """Register all built-in adapters."""
    try:
        AdapterFactory.register("langchain", LangChainAdapter)
    except ValueError:
        pass  # Already registered

    try:
        AdapterFactory.register("anthropic", AnthropicAdapter)
    except ValueError:
        pass  # Already registered


# Auto-register built-in adapters when module is imported
_register_builtin_adapters()
