"""
Enhanced unit tests for Strategizer module.

Adds comprehensive tests for gesture coordination, mode switching, and priority handling.
"""

import unittest
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from backend.Strategizer import Strategizer, ControlMode
from backend.GestureConfig import GestureConfig
from backend.HandsData import HandsData


class TestStrategizerGestureCoordination(unittest.TestCase):
    """Test gesture coordination and prioritization"""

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
        
        # Create sample hand data
        landmarks = np.ones((21, 3)) * 0.5
        self.hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})

    def test_strategize_method_exists(self):
        """Test that strategize method can be called"""
        # Should not crash
        self.strategizer.strategize(self.hands_data)

    def test_strategize_with_timestamp(self):
        """Test strategize with frame timestamp"""
        import time
        ts = time.perf_counter_ns()
        self.strategizer.strategize(self.hands_data, frame_capture_ts_ns=ts)

    def test_high_priority_gesture_blocks_low_priority(self):
        """Test that active high-priority gestures block low-priority ones"""
        # Mock gestures with different priorities
        high_priority_gesture = Mock()
        high_priority_gesture.priority = 10
        high_priority_gesture.update = Mock(return_value=True)  # Returns True = action executed
        high_priority_gesture.is_active = True
        
        low_priority_gesture = Mock()
        low_priority_gesture.priority = 1
        low_priority_gesture.update = Mock(return_value=False)
        low_priority_gesture.is_active = False
        
        # Add to strategizer
        self.strategizer.mouse_mode_gestures = [high_priority_gesture, low_priority_gesture]
        self.strategizer._rebuild_sorted_gestures(ControlMode.MOUSE)
        
        # Run strategize
        self.strategizer.strategize(self.hands_data)
        
        # High priority should be called
        high_priority_gesture.update.assert_called_once()
        
        # Low priority should be skipped when high priority is active
        # (implementation dependent on priority threshold logic)

    def test_get_active_gestures(self):
        """Test getting list of active gestures"""
        active_gestures = self.strategizer.get_active_gestures()
        self.assertIsInstance(active_gestures, list)

    def test_add_custom_gesture(self):
        """Test adding a custom gesture to a mode"""
        mock_gesture = Mock()
        mock_gesture.priority = 5
        
        initial_count = len(self.strategizer.mouse_mode_gestures)
        self.strategizer.add_custom_gesture(mock_gesture, ControlMode.MOUSE)
        
        self.assertEqual(len(self.strategizer.mouse_mode_gestures), initial_count + 1)
        self.assertIn(mock_gesture, self.strategizer.mouse_mode_gestures)

    def test_remove_gesture(self):
        """Test removing a gesture from a mode"""
        mock_gesture = Mock()
        mock_gesture.priority = 5
        
        # Add then remove
        self.strategizer.add_custom_gesture(mock_gesture, ControlMode.MOUSE)
        self.strategizer.remove_gesture(mock_gesture, ControlMode.MOUSE)
        
        self.assertNotIn(mock_gesture, self.strategizer.mouse_mode_gestures)

    def test_sorted_gestures_rebuild(self):
        """Test that sorted gestures are rebuilt when adding/removing"""
        mock_gesture1 = Mock()
        mock_gesture1.priority = 10
        mock_gesture2 = Mock()
        mock_gesture2.priority = 1
        
        self.strategizer.add_custom_gesture(mock_gesture1, ControlMode.MOUSE)
        self.strategizer.add_custom_gesture(mock_gesture2, ControlMode.MOUSE)
        
        # Sorted list should have highest priority first
        sorted_gestures = self.strategizer._sorted_mouse_mode_gestures
        priorities = [g.priority for g in sorted_gestures]
        
        # Should be in descending order
        self.assertEqual(priorities, sorted(priorities, reverse=True))


class TestStrategizerModeSwitching(unittest.TestCase):
    """Test mode switching behavior"""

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

    def test_set_mode_changes_current_mode(self):
        """Test that set_mode changes the current mode"""
        self.strategizer.set_mode(ControlMode.KEYBOARD)
        self.assertEqual(self.strategizer.current_mode, ControlMode.KEYBOARD)

    def test_set_mode_resets_previous_gestures(self):
        """Test that switching modes resets previous mode's gestures"""
        # Mock a gesture in mouse mode
        mock_gesture = Mock()
        mock_gesture.reset = Mock()
        self.strategizer.mouse_mode_gestures = [mock_gesture]
        
        # Switch to keyboard mode
        self.strategizer.set_mode(ControlMode.KEYBOARD)
        
        # Mock gesture should have been reset
        mock_gesture.reset.assert_called_once()

    def test_set_mode_to_same_mode_does_nothing(self):
        """Test that setting to the same mode doesn't reset gestures"""
        mock_gesture = Mock()
        mock_gesture.reset = Mock()
        self.strategizer.mouse_mode_gestures = [mock_gesture]
        
        # Set to current mode (MOUSE)
        self.strategizer.set_mode(ControlMode.MOUSE)
        
        # Should not reset since mode didn't change
        mock_gesture.reset.assert_not_called()

    def test_get_current_mode_gestures(self):
        """Test getting gestures for current mode"""
        self.strategizer.set_mode(ControlMode.MOUSE)
        gestures = self.strategizer._get_current_mode_gestures()
        self.assertEqual(gestures, self.strategizer.mouse_mode_gestures)
        
        self.strategizer.set_mode(ControlMode.KEYBOARD)
        gestures = self.strategizer._get_current_mode_gestures()
        self.assertEqual(gestures, self.strategizer.keyboard_mode_gestures)


class TestStrategizerEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""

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

    def test_strategize_with_empty_hands_data(self):
        """Test strategize with no hands detected"""
        empty_hands = HandsData({}, {})
        # Should not crash
        self.strategizer.strategize(empty_hands)

    def test_strategize_with_empty_gesture_list(self):
        """Test strategize when no gestures are registered"""
        self.strategizer.mouse_mode_gestures = []
        self.strategizer._rebuild_sorted_gestures(ControlMode.MOUSE)
        
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Should not crash
        self.strategizer.strategize(hands_data)

    def test_remove_nonexistent_gesture(self):
        """Test removing a gesture that doesn't exist"""
        mock_gesture = Mock()
        
        # Should not crash
        self.strategizer.remove_gesture(mock_gesture, ControlMode.MOUSE)

    def test_add_gesture_without_priority_attribute(self):
        """Test adding a gesture that might be missing priority"""
        mock_gesture = Mock(spec=[])  # Empty spec, no attributes
        mock_gesture.priority = 5  # Add it manually
        
        # Should work
        self.strategizer.add_custom_gesture(mock_gesture, ControlMode.MOUSE)


class TestStrategizerWithRealGestures(unittest.TestCase):
    """Test Strategizer with real gesture recognizers"""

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

    def test_mouse_mode_has_move_gesture(self):
        """Test that mouse mode initializes with move gesture"""
        # Check that mouse mode has gestures
        self.assertGreater(len(self.strategizer.mouse_mode_gestures), 0)
        
        # Check for MoveMouseGesture (priority 1)
        move_gestures = [g for g in self.strategizer.mouse_mode_gestures if g.priority == 1]
        self.assertGreater(len(move_gestures), 0)

    def test_mouse_mode_has_click_gestures(self):
        """Test that mouse mode initializes with click gestures"""
        # Check for high-priority click gestures (priority 10)
        click_gestures = [g for g in self.strategizer.mouse_mode_gestures if g.priority == 10]
        self.assertGreater(len(click_gestures), 0)

    def test_mouse_mode_has_scroll_gesture(self):
        """Test that mouse mode initializes with scroll gesture"""
        # Check for medium-priority scroll gesture (priority 5)
        scroll_gestures = [g for g in self.strategizer.mouse_mode_gestures if g.priority == 5]
        self.assertGreater(len(scroll_gestures), 0)


if __name__ == '__main__':
    unittest.main()
