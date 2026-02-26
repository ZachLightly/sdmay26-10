"""
Unit tests for GestureConfig module.

Tests configuration loading and defaults.
"""

import unittest
import json
import os
import tempfile
from backend.GestureConfig import GestureConfig


class TestGestureConfigDefaults(unittest.TestCase):
    """Test GestureConfig default values"""

    def setUp(self):
        """Create a config instance with defaults"""
        # Use a non-existent path to force default loading
        self.config = GestureConfig(config_path="nonexistent_config.json")

    def test_default_values_present(self):
        """Test that all default values are loaded"""
        # Check a few key defaults
        self.assertEqual(self.config.get('finger_extension_angle'), 155.0)
        self.assertEqual(self.config.get('scroll_sensitivity'), 100)
        self.assertEqual(self.config.get('pinch_threshold'), 0.15)

    def test_default_detection_thresholds(self):
        """Test hand detection confidence defaults"""
        self.assertEqual(self.config.get('hand_min_detection_confidence'), 0.55)
        self.assertEqual(self.config.get('hand_min_presence_confidence'), 0.45)
        self.assertEqual(self.config.get('hand_min_tracking_confidence'), 0.4)

    def test_default_performance_settings(self):
        """Test performance configuration defaults"""
        self.assertEqual(self.config.get('target_max_fps'), 60)
        self.assertEqual(self.config.get('preview_max_fps'), 30)
        self.assertEqual(self.config.get('camera_buffer_size'), 1)

    def test_default_mouse_settings(self):
        """Test mouse-related defaults"""
        self.assertEqual(self.config.get('mouse_move_min_delta_px'), 2)
        self.assertEqual(self.config.get('mouse_move_cadence_ms'), 75)

    def test_all_required_keys(self):
        """Test that all DEFAULT_CONFIG keys are present"""
        default_keys = set(GestureConfig.DEFAULT_CONFIG.keys())
        config_keys = set(self.config.config.keys())
        
        # Config should have at least all default keys
        self.assertTrue(default_keys.issubset(config_keys))


class TestGestureConfigFileLoading(unittest.TestCase):
    """Test configuration file loading"""

    def setUp(self):
        """Create temporary config file"""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.temp_dir, 'test_config.json')

    def tearDown(self):
        """Clean up temporary files"""
        if os.path.exists(self.config_path):
            os.remove(self.config_path)
        os.rmdir(self.temp_dir)

    def test_load_custom_config(self):
        """Test loading custom configuration from file"""
        custom_config = {
            'finger_extension_angle': 160.0,
            'scroll_sensitivity': 200,
        }
        
        with open(self.config_path, 'w') as f:
            json.dump(custom_config, f)
        
        config = GestureConfig(config_path=self.config_path)
        
        # Custom values should override defaults
        self.assertEqual(config.get('finger_extension_angle'), 160.0)
        self.assertEqual(config.get('scroll_sensitivity'), 200)

    def test_merge_with_defaults(self):
        """Test that file configs merge with defaults"""
        custom_config = {
            'finger_extension_angle': 170.0,
            # Note: NOT setting scroll_sensitivity, should use default
        }
        
        with open(self.config_path, 'w') as f:
            json.dump(custom_config, f)
        
        config = GestureConfig(config_path=self.config_path)
        
        # Custom value
        self.assertEqual(config.get('finger_extension_angle'), 170.0)
        # Default value (not overridden)
        self.assertEqual(config.get('scroll_sensitivity'), 100)

    def test_load_nonexistent_file(self):
        """Test that nonexistent file falls back to defaults"""
        config = GestureConfig(config_path="this_does_not_exist.json")
        
        # Should still have defaults
        self.assertEqual(config.get('finger_extension_angle'), 155.0)

    def test_invalid_json(self):
        """Test handling of invalid JSON"""
        with open(self.config_path, 'w') as f:
            f.write("{ invalid json }")
        
        # Should not crash, fall back to defaults
        config = GestureConfig(config_path=self.config_path)
        self.assertEqual(config.get('finger_extension_angle'), 155.0)


class TestGestureConfigGetMethod(unittest.TestCase):
    """Test the get() method"""

    def setUp(self):
        """Create a config instance"""
        self.config = GestureConfig(config_path="nonexistent.json")

    def test_get_existing_key(self):
        """Test getting an existing key"""
        value = self.config.get('finger_extension_angle')
        self.assertEqual(value, 155.0)

    def test_get_nonexistent_key(self):
        """Test getting a nonexistent key returns None"""
        value = self.config.get('nonexistent_key')
        self.assertIsNone(value)

    def test_get_with_default(self):
        """Test get with default fallback"""
        value = self.config.get('nonexistent_key', 'default_value')
        self.assertEqual(value, 'default_value')

    def test_get_none_value(self):
        """Test getting a key with None value"""
        # camera_dynamic_exposure_min defaults to None
        value = self.config.get('camera_dynamic_exposure_min')
        self.assertIsNone(value)

    def test_get_boolean_value(self):
        """Test getting boolean configuration values"""
        value = self.config.get('debug_mode')
        self.assertIsInstance(value, bool)
        self.assertTrue(value)

    def test_get_numeric_values(self):
        """Test getting different numeric types"""
        # Float value
        float_val = self.config.get('pinch_threshold')
        self.assertIsInstance(float_val, float)
        
        # Int value
        int_val = self.config.get('scroll_sensitivity')
        self.assertIsInstance(int_val, int)


class TestGestureConfigEdgeCases(unittest.TestCase):
    """Test edge cases and special scenarios"""

    def test_config_path_attribute(self):
        """Test that config_path is stored"""
        config = GestureConfig(config_path="test.json")
        self.assertEqual(config.config_path, "test.json")

    def test_config_dict_attribute(self):
        """Test that config dict is accessible"""
        config = GestureConfig(config_path="nonexistent.json")
        self.assertIsInstance(config.config, dict)
        self.assertGreater(len(config.config), 0)


if __name__ == '__main__':
    unittest.main()
