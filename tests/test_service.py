import pytest
import sys
import os
from unittest.mock import MagicMock, patch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import after sys path config
from app import ZITService, ZITEnhancedService

@pytest.fixture
def mock_pipeline():
    """Provides a mocked diffusion pipeline."""
    pipe = MagicMock()
    pipe.images = [MagicMock()]
    return pipe

def test_zit_service_steps_capping(mock_pipeline):
    """Verify that ZITService (Turbo) caps steps at 9."""
    service = ZITService()
    service.pipe = mock_pipeline
    service.device = "cpu"
    
    # Mock status update and save image methods
    service._update_status = MagicMock()
    
    with patch("common.get_responsive_negative_prompt", return_value="neg_prompt"), \
         patch("PIL.Image.Image.save") as mock_save:
        
        # Test capping logic with high step count (50 steps)
        service.generate(
            job_id="test_job",
            prompt="test prompt",
            steps=50,
            width=1024,
            height=1024
        )
        
        # Verify the pipeline was called with num_inference_steps=9 (capped)
        _, kwargs = mock_pipeline.call_args
        assert kwargs["num_inference_steps"] == 9

def test_zit_service_steps_default(mock_pipeline):
    """Verify that ZITService (Turbo) defaults steps to 8 if not specified."""
    service = ZITService()
    service.pipe = mock_pipeline
    service.device = "cpu"
    service._update_status = MagicMock()
    
    with patch("common.get_responsive_negative_prompt", return_value="neg_prompt"), \
         patch("PIL.Image.Image.save") as mock_save:
        
        service.generate(
            job_id="test_job",
            prompt="test prompt",
            steps=None,
            width=1024,
            height=1024
        )
        
        _, kwargs = mock_pipeline.call_args
        assert kwargs["num_inference_steps"] == 8

def test_zit_enhanced_service_steps_capping(mock_pipeline):
    """Verify that ZITEnhancedService (Base) caps steps at 28."""
    service = ZITEnhancedService()
    service.pipe = mock_pipeline
    service.device = "cpu"
    service._update_status = MagicMock()
    
    with patch("common.get_responsive_negative_prompt", return_value="neg_prompt"), \
         patch("PIL.Image.Image.save") as mock_save:
        
        # Base model capping limit is 28
        service.generate(
            job_id="test_job",
            prompt="test prompt",
            steps=50,
            width=1024,
            height=1024
        )
        
        _, kwargs = mock_pipeline.call_args
        assert kwargs["num_inference_steps"] == 28

def test_zit_enhanced_service_steps_default(mock_pipeline):
    """Verify that ZITEnhancedService (Base) defaults steps to 28 if not specified."""
    service = ZITEnhancedService()
    service.pipe = mock_pipeline
    service.device = "cpu"
    service._update_status = MagicMock()
    
    with patch("common.get_responsive_negative_prompt", return_value="neg_prompt"), \
         patch("PIL.Image.Image.save") as mock_save:
        
        service.generate(
            job_id="test_job",
            prompt="test prompt",
            steps=None,
            width=1024,
            height=1024
        )
        
        _, kwargs = mock_pipeline.call_args
        assert kwargs["num_inference_steps"] == 28

def test_generation_dimension_snapping(mock_pipeline):
    """Verify that dimensions are snapped to multiples of 8 before execution."""
    service = ZITService()
    service.pipe = mock_pipeline
    service.device = "cpu"
    service._update_status = MagicMock()
    
    with patch("common.get_responsive_negative_prompt", return_value="neg_prompt"), \
         patch("PIL.Image.Image.save") as mock_save:
        
        # Pass dimensions that are not multiples of 8
        service.generate(
            job_id="test_job",
            prompt="test prompt",
            steps=8,
            width=1023,
            height=517
        )
        
        _, kwargs = mock_pipeline.call_args
        # 1023 -> 1016, 517 -> 512
        assert kwargs["width"] == 1016
        assert kwargs["height"] == 512
