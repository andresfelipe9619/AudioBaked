"""Make main.py importable in tests without WhisperX, torch or a GPU.

Heavy or optional packages are replaced by stubs only when they aren't installed,
so the suite also runs against a full install.
"""
import importlib.util
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _missing(name):
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


# whisperx and torch are always stubbed: tests must never load real models.
_stub("whisperx")
_stub("whisperx.diarize")
sys.modules["whisperx"].diarize = sys.modules["whisperx.diarize"]
_stub("torch", cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None))

if _missing("rich"):
    class _Console:
        def __init__(self, *args, **kwargs):
            pass

        def print(self, *args, **kwargs):
            pass

        def rule(self, *args, **kwargs):
            pass

    _stub("rich")
    _stub("rich.console", Console=_Console)

if _missing("dotenv"):
    _stub("dotenv", load_dotenv=lambda *a, **k: None)

if _missing("openai"):
    class _OpenAI:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("openai is not installed; tests must pass a fake client")

    _stub("openai", OpenAI=_OpenAI)
