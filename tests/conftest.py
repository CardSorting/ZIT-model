import sys
import os
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Add project root to sys.path to allow importing 'common' and 'app'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 1. Mock modal before any application code imports it
mock_modal = MagicMock()
sys.modules["modal"] = mock_modal

def mock_decorator(*args, **kwargs):
    def decorator(cls_or_func):
        return cls_or_func
    return decorator

def mock_method(*args, **kwargs):
    def decorator(func):
        func.spawn = MagicMock()
        return func
    return decorator

# Setup App and module mocks
mock_app = MagicMock()
mock_app.cls = mock_decorator
mock_app.function = mock_decorator
mock_app.asgi_app = mock_decorator

mock_modal.App.return_value = mock_app
mock_modal.concurrent = mock_decorator
mock_modal.asgi_app = mock_decorator
mock_modal.method = mock_method

# Mock the Volume class specifically
class MockVolume:
    def __init__(self, name=None, create_if_missing=True):
        self.name = name
    def commit(self): pass
    def reload(self): pass
    @classmethod
    def from_name(cls, name, create_if_missing=True):
        return cls(name, create_if_missing)

mock_modal.Volume = MockVolume

# 2. Import the app components
# We need to ensure we don't trigger real modal decorators if possible, 
# but since we mocked the module, they should just be MagicMocks.
from common import create_fastapi_app
from app import ZITService, ZITEnhancedService

@pytest.fixture
def mock_results_dir(tmp_path):
    """Provides a temporary directory for job status files."""
    d = tmp_path / "results"
    d.mkdir()
    return str(d)

@pytest.fixture
def mock_volume():
    """Provides a mocked Modal volume."""
    return MockVolume("test-vol")

@pytest.fixture
def client_turbo(mock_results_dir, mock_volume):
    """TestClient for the standard ZITService (Turbo)."""
    app = create_fastapi_app(
        title="Test Turbo API",
        service_cls=ZITService,
        results_dir=mock_results_dir,
        results_vol=mock_volume
    )
    return TestClient(app)

@pytest.fixture
def client_base(mock_results_dir, mock_volume):
    """TestClient for the ZITEnhancedService (Base)."""
    app = create_fastapi_app(
        title="Test Base API",
        service_cls=ZITEnhancedService,
        results_dir=mock_results_dir,
        results_vol=mock_volume
    )
    return TestClient(app)
