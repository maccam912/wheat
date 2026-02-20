import os
import pytest
from unittest.mock import patch

@pytest.fixture(autouse=True)
def mock_env_setup():
    """Ensure OPENROUTER_API_KEY is set for all tests."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-mock-key"}):
        yield
