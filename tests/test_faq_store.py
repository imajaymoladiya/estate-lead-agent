"""The FAQ store must load on machines that block the gRPC library."""
import subprocess
import sys

from estate_lead_agent.config import ROOT

_BLOCK_GRPC = """
import sys
sys.modules["grpc"] = None  # importing it now raises ImportError, like a blocked DLL
from estate_lead_agent.stores import faq
assert faq.chromadb.PersistentClient
"""


def test_starts_when_grpc_is_blocked():
    result = subprocess.run([sys.executable, "-c", _BLOCK_GRPC], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
