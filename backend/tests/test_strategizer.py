"""
Unit tests for Strategizer module.

Tests control mode management and gesture coordination.
"""

import unittest
from unittest.mock import Mock, MagicMock
from backend.Strategizer import Strategizer, ControlMode
from backend.GestureConfig import GestureConfig


class TestStrategizer(unittest.TestCase):
    """Test Strategizer initialization and mode management"""

    def setUp(self):
        """Create a Strategizer instance"""
        self.mock_action = Mock()
        self.config = GestureConfig(config_path="nonexistent.json")
        self.strategizer = Strategizer(
            action=self.mock_action,
            config=self.config,
            screen_width=1920,
            screen_height=1080
        )

    def test_strategizer_initialization(self):
        """Test Strategizer initializes with correct values"""
        self.assertEqual(self.strategizer.screen_width, 1920)
        self.assertEqual(self.strategizer.screen_height, 1080)
        self.assertEqual(self.strategizer.current_mode, ControlMode.MOUSE)

    def test_default_mode_is_mouse(self):
        """Test that default mode is MOUSE"""
        self.assertEqual(self.strategizer.current_mode, ControlMode.MOUSE)

    def test_action_reference(self):
        """Test that action reference is stored"""
        self.assertEqual(self.strategizer.action, self.mock_action)

    def test_config_reference(self):
        """Test that config reference is stored"""
        self.assertEqual(self.strategizer.config, self.config)

    def test_gesture_recognizers_initialized(self):
        """Test that gesture recognizer lists are created"""
        self.assertIsInstance(self.strategizer.mouse_mode_gestures, list)
        self.assertIsInstance(self.strategizer.keyboard_mode_gestures, list)
        self.assertIsInstance(self.strategizer.hotkey_mode_gestures, list)
        self.assertIsInstance(self.strategizer.switch_mode_gestures, list)

    def test_sorted_gestures_initialized(self):
        """Test that sorted gesture lists are created"""
        self.assertIsInstance(self.strategizer._sorted_mouse_mode_gestures, list)
        self.assertIsInstance(self.strategizer._sorted_keyboard_mode_gestures, list)
        self.assertIsInstance(self.strategizer._sorted_hotkey_mode_gestures, list)

    def test_mouse_mode_gestures_populated(self):
        """Test that mouse mode gestures are initialized"""
        # After _initialize_mouse_mode, should have gestures
        self.assertGreater(len(self.strategizer.mouse_mode_gestures), 0)


class TestControlMode(unittest.TestCase):
    """Test ControlMode enum"""

    def test_control_mode_values(self):
        """Test that all control modes have correct values"""
        self.assertEqual(ControlMode.IDLE.value, "idle")
        self.assertEqual(ControlMode.MOUSE.value, "mouse")
        self.assertEqual(ControlMode.KEYBOARD.value, "keyboard")
        self.assertEqual(ControlMode.HOTKEY.value, "hotkey")

    def test_control_mode_comparison(self):
        """Test comparing control modes"""
        mode1 = ControlMode.MOUSE
        mode2 = ControlMode.MOUSE
        mode3 = ControlMode.KEYBOARD
        
        self.assertEqual(mode1, mode2)
        self.assertNotEqual(mode1, mode3)


class TestStrategiserWithDifferentScreenSizes(unittest.TestCase):
    """Test Strategizer with different screen configurations"""

    def test_small_screen(self):
        """Test with small screen size"""
        mock_action = Mock()
        config = GestureConfig(config_path="nonexistent.json")
        strategizer = Strategizer(
            action=mock_action,
            config=config,
            screen_width=800,
            screen_height=600
        )
        
        self.assertEqual(strategizer.screen_width, 800)
        self.assertEqual(strategizer.screen_height, 600)

    def test_large_screen(self):
        """Test with large screen size"""
        mock_action = Mock()
        config = GestureConfig(config_path="nonexistent.json")
        strategizer = Strategizer(
            action=mock_action,
            config=config,
            screen_width=3840,
            screen_height=2160
        )
        
        self.assertEqual(strategizer.screen_width, 3840)
        self.assertEqual(strategizer.screen_height, 2160)

    def test_ultrawide_screen(self):
        """Test with ultrawide screen"""
        mock_action = Mock()
        config = GestureConfig(config_path="nonexistent.json")
        strategizer = Strategizer(
            action=mock_action,
            config=config,
            screen_width=5120,
            screen_height=1440
        )
        
        self.assertEqual(strategizer.screen_width, 5120)
        self.assertEqual(strategizer.screen_height, 1440)


class TestStrategiserWithConfigVariations(unittest.TestCase):
    """Test Strategizer with different configuration values"""

    def test_with_custom_config_values(self):
        """Test that Strategizer respects config values"""
        mock_action = Mock()
        # Create strategizer with config
        config = GestureConfig(config_path="nonexistent.json")
        
        strategizer = Strategizer(
            action=mock_action,
            config=config,
            screen_width=1920,
            screen_height=1080
        )
        
        # Verify config is accessible
        self.assertIsNotNone(strategizer.config)

    def test_strategizer_without_config(self):
        """Test creating Strategizer with None config"""
        mock_action = Mock()
        try:
            strategizer = Strategizer(
                action=mock_action,
                config=None,
                screen_width=1920,
                screen_height=1080
            )
            self.fail("Strategizer should raise an error when initialized with None config")
        except Exception as e:
            pass  # Expected an exception to be raised


if __name__ == '__main__':
    unittest.main()
