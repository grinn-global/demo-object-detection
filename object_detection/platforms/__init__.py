from importlib import import_module

PLATFORM = "astra"

platform_config = import_module(f".{PLATFORM}", __package__)
