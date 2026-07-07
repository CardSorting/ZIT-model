import pytest
import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common import get_responsive_negative_prompt, get_dimensions

def test_get_responsive_negative_prompt_universal():
    """Verify that universal negatives are always present in the generated negative prompt."""
    prompt = "a random dog"
    neg = get_responsive_negative_prompt(prompt)
    assert "text" in neg
    assert "watermark" in neg
    assert "low quality" in neg

def test_get_responsive_negative_prompt_human():
    """Verify portrait/human related terms add specific negatives."""
    prompt = "portrait of a beautiful girl, close up"
    neg = get_responsive_negative_prompt(prompt)
    assert "bad face" in neg
    assert "asymmetrical eyes" in neg
    # Should also have anime negatives since anime is not mentioned
    assert "text" in neg

def test_get_responsive_negative_prompt_scenery():
    """Verify scenery keywords add foreground/background blur negatives."""
    prompt = "a quiet landscape with mountains"
    neg = get_responsive_negative_prompt(prompt)
    assert "blurry foreground" in neg
    assert "unfocused" in neg

def test_get_responsive_negative_prompt_anime():
    """Verify anime style constraints add photorealistic negatives."""
    prompt = "anime style illustration of a warrior"
    neg = get_responsive_negative_prompt(prompt)
    assert "photorealistic" in neg
    assert "3d" in neg
    assert "realistic" in neg

def test_get_responsive_negative_prompt_photorealistic():
    """Verify photorealistic style constraints add anime/painting negatives."""
    prompt = "photorealistic camera portrait of a cat"
    neg = get_responsive_negative_prompt(prompt)
    assert "anime" in neg
    assert "cartoon" in neg
    assert "painting" in neg

def test_get_responsive_negative_prompt_user_custom():
    """Verify user custom negative prompt is prepended correctly."""
    prompt = "a car"
    user_neg = "no trees"
    neg = get_responsive_negative_prompt(prompt, user_neg)
    assert neg.startswith("no trees")
    assert "text" in neg

def test_get_dimensions_presets():
    """Verify that preset aspect ratios return correct resolution tuples."""
    assert get_dimensions("1:1", None, None) == (1024, 1024)
    assert get_dimensions("16:9", None, None) == (1344, 768)
    assert get_dimensions("9:16", None, None) == (768, 1344)
    assert get_dimensions("21:9", None, None) == (1536, 640)

def test_get_dimensions_explicit():
    """Verify explicit dimensions override presets."""
    assert get_dimensions(None, 512, 512) == (512, 512)
    assert get_dimensions("16:9", 800, 600) == (800, 600) # Width/height overrides ratio

def test_get_dimensions_defaults():
    """Verify default fallback to 1024x1024."""
    assert get_dimensions(None, None, None) == (1024, 1024)

def test_get_responsive_negative_prompt_indoor_outdoor():
    """Verify indoor and outdoor keywords generate reciprocal environment negatives."""
    # Indoor trigger
    neg_indoor = get_responsive_negative_prompt("a cat inside a cozy living room")
    assert "outdoor" in neg_indoor
    assert "landscape" in neg_indoor
    assert "sky" in neg_indoor
    
    # Outdoor trigger
    neg_outdoor = get_responsive_negative_prompt("a dog running in the park under the sky")
    assert "indoor" in neg_outdoor
    assert "wall" in neg_outdoor
    assert "furniture" in neg_outdoor

def test_get_responsive_negative_prompt_styles_art_3d():
    """Verify specific art styles and 3D rendering keywords trigger appropriate negatives."""
    # 3D Render trigger
    neg_3d = get_responsive_negative_prompt("3d render of an futuristic spaceship, unreal engine")
    assert "photo" in neg_3d
    assert "2d" in neg_3d
    assert "anime" in neg_3d
    
    # Painting trigger
    neg_paint = get_responsive_negative_prompt("oil painting of a sailboat, canvas texture")
    assert "photo" in neg_paint
    assert "realistic" in neg_paint
    assert "cgi" in neg_paint

def test_get_responsive_negative_prompt_lighting():
    """Verify lighting conditions (dark/night vs bright/day) trigger correct negatives."""
    # Dark/Night trigger
    neg_night = get_responsive_negative_prompt("a quiet street at midnight with streetlights")
    assert "overexposed" in neg_night
    assert "daylight" in neg_night
    
    # Bright/Day trigger
    neg_day = get_responsive_negative_prompt("a bright sunny day at the beach")
    assert "underexposed" in neg_day
    assert "pitch black" in neg_day

def test_get_responsive_negative_prompt_mixed_combos():
    """Verify mixed context triggers combine smoothly in a single negative prompt."""
    prompt = "portrait of an anime girl in a dark forest at night, oil painting style"
    neg = get_responsive_negative_prompt(prompt)
    
    # Check that human, scenery, night, anime, and painting negatives are all represented
    assert "bad face" in neg        # from portrait
    assert "unfocused" in neg       # from scenery
    assert "daylight" in neg        # from night
    assert "photorealistic" in neg  # from anime
    assert "cgi" in neg             # from painting

def test_get_dimensions_edge_cases():
    """Verify fallback and edge case inputs for get_dimensions."""
    # Invalid preset ratio should fallback to 1024x1024
    assert get_dimensions("invalid_ratio", None, None) == (1024, 1024)
    assert get_dimensions("99:99", None, None) == (1024, 1024)
    
    # Partial dimensions (only width provided, only height provided)
    assert get_dimensions(None, 800, None) == (800, 1024)
    assert get_dimensions(None, None, 600) == (1024, 600)

