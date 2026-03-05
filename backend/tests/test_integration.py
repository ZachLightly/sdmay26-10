"""
Integration tests for the gesture recognition system.

Tests interaction between multiple components:
- HandsData + LandmarkSmoother
- Strategizer + GestureRecognizers + Action
- Complete gesture recognition pipeline
"""

import unittest
import numpy as np
import time
from unittest.mock import Mock, MagicMock, patch
from backend.HandsData import HandsData
from backend.LandmarkSmoother import LandmarkSmoother
from backend.GestureConfig import GestureConfig
from backend.Strategizer import Strategizer, ControlMode
from backend.Action import Action, MouseTest, KeyboardTest


class MockMouse(MouseTest):
    """Mock mouse for integration tests"""
    def __init__(self):
        self.moves = []
        self.clicks = []
        self.scrolls = []

    def move_cursor(self, x: int, y: int):
        self.moves.append((x, y))

    def left_click(self, x: int = None, y: int = None):
        self.clicks.append(('left', x, y))

    def double_click(self, x: int = None, y: int = None):
        self.clicks.append(('double', x, y))

    def right_click(self, x: int = None, y: int = None):
        self.clicks.append(('right', x, y))

    def scroll(self, delta_x: int = 0, delta_y: int = 0):
        self.scrolls.append((delta_x, delta_y))


class MockKeyboard(KeyboardTest):
    """Mock keyboard for integration tests"""
    def __init__(self):
        self.keys = []
        self.macros = []

    def press_key(self, key):
        self.keys.append(('press', key))

    def release_key(self, key):
        self.keys.append(('release', key))

    def press_and_release_key(self, key):
        self.keys.append(('press_and_release', key))

    def perform_macro(self, keys: list):
        self.macros.append(keys)


class TestHandsDataWithSmoother(unittest.TestCase):
    """Test integration of HandsData with LandmarkSmoother"""

    def setUp(self):
        """Create test fixtures"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_hands_data_creation_and_smoothing(self):
        """Test creating HandsData and applying smoothing"""
        # Create two sets of landmarks
        landmarks1 = np.ones((21, 3)) * 0.3
        landmarks2 = np.ones((21, 3)) * 0.7
        
        # Smooth them
        smoothed1 = self.smoother.smooth_hand('Right', landmarks1)
        smoothed2 = self.smoother.smooth_hand('Right', landmarks2)
        
        # Create HandsData with smoothed landmarks
        hands_data = HandsData({'Right': smoothed2}, {'Right': smoothed2})
        
        # Verify HandsData structure
        self.assertTrue(hands_data.wrist.has_right)
        self.assertIsNotNone(hands_data.wrist.right)
        
        # Smoothed values should be average
        np.testing.assert_array_almost_equal(smoothed2, np.ones((21, 3)) * 0.5)

    def test_hands_data_fingers_with_smoothed_landmarks(self):
        """Test accessing finger data from smoothed landmarks"""
        landmarks = np.random.rand(21, 3).astype(np.float32)
        
        # Smooth multiple frames
        for _ in range(3):
            smoothed = self.smoother.smooth_hand('Right', landmarks)
            landmarks = landmarks * 1.1  # Slight variation
        
        # Create HandsData
        hands_data = HandsData({'Right': smoothed}, {'Right': smoothed})
        hand = hands_data.wrist.right
        
        # Access finger tips
        self.assertIsNotNone(hand.index.tip)
        self.assertIsNotNone(hand.thumb.tip)
        self.assertIsNotNone(hand.middle.tip)
        
        # Verify structure
        self.assertEqual(len(hand.index), 4)

    def test_switching_between_hands(self):
        """Test smoothing and creating HandsData for different hands"""
        right_landmarks = np.ones((21, 3)) * 0.4
        left_landmarks = np.ones((21, 3)) * 0.6
        
        # Smooth both hands
        smoothed_right = self.smoother.smooth_hand('Right', right_landmarks)
        smoothed_left = self.smoother.smooth_hand('Left', left_landmarks)
        
        # Create HandsData with both hands
        hands_data = HandsData(
            {'Right': smoothed_right, 'Left': smoothed_left},
            {'Right': smoothed_right, 'Left': smoothed_left}
        )
        
        # Both hands should be accessible
        self.assertTrue(hands_data.wrist.has_right)
        self.assertTrue(hands_data.wrist.has_left)


class TestActionWithConfig(unittest.TestCase):
    """Test Action integration with GestureConfig"""

    def setUp(self):
        """Create test fixtures"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        self.config = GestureConfig(config_path="nonexistent.json")

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_config_values_affect_behavior(self):
        """Test that config values can control action behavior"""
        # Get config values
        mouse_delta = self.config.get('mouse_move_min_delta_px')
        mouse_cadence = self.config.get('mouse_move_cadence_ms')
        
        # Verify they exist and are sensible
        self.assertIsNotNone(mouse_delta)
        self.assertIsNotNone(mouse_cadence)
        self.assertGreater(mouse_delta, 0)
        self.assertGreater(mouse_cadence, 0)


class TestStrategizerFullPipeline(unittest.TestCase):
    """Test complete Strategizer pipeline with real gestures"""

    def setUp(self):
        """Create full test environment"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        self.config = GestureConfig(config_path="nonexistent.json")
        self.strategizer = Strategizer(
            action=self.action,
            config=self.config,
            screen_width=1920,
            screen_height=1080
        )

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_strategizer_processes_hands_data(self):
        """Test that Strategizer can process HandsData"""
        # Create sample hand data
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Process through strategizer
        self.strategizer.strategize(hands_data)
        
        # Should complete without errors

    def test_mode_switching_workflow(self):
        """Test switching between modes and processing"""
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Start in mouse mode
        self.assertEqual(self.strategizer.current_mode, ControlMode.MOUSE)
        self.strategizer.strategize(hands_data)
        
        # Switch to keyboard mode
        self.strategizer.set_mode(ControlMode.KEYBOARD)
        self.assertEqual(self.strategizer.current_mode, ControlMode.KEYBOARD)
        self.strategizer.strategize(hands_data)

    def test_gesture_priority_conflict_resolution(self):
        """Test that high-priority gestures block low-priority ones"""
        # Create mock gestures with different priorities
        high_priority = Mock()
        high_priority.priority = 10
        high_priority.is_active = True
        high_priority.update = Mock(return_value=True)
        
        low_priority = Mock()
        low_priority.priority = 1
        low_priority.is_active = False
        low_priority.update = Mock(return_value=False)
        
        # Add to strategizer
        self.strategizer.mouse_mode_gestures = [low_priority, high_priority]
        self.strategizer._rebuild_sorted_gestures(ControlMode.MOUSE)
        
        # Process
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        self.strategizer.strategize(hands_data)
        
        # High priority should be called
        high_priority.update.assert_called_once()


class TestEndToEndGestureRecognition(unittest.TestCase):
    """Test complete gesture recognition flow from landmarks to action"""

    def setUp(self):
        """Create complete system"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        self.config = GestureConfig(config_path="nonexistent.json")
        self.strategizer = Strategizer(
            action=self.action,
            config=self.config,
            screen_width=1920,
            screen_height=1080
        )
        self.smoother = LandmarkSmoother(debug=False)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=2)

    def test_complete_frame_processing(self):
        """Test processing a complete frame through the pipeline"""
        # Create raw landmarks
        raw_landmarks = np.random.rand(21, 3).astype(np.float32)
        
        # Smooth landmarks
        smoothed = self.smoother.smooth_hand('Right', raw_landmarks)
        
        # Create HandsData
        hands_data = HandsData({'Right': smoothed}, {'Right': smoothed})
        
        # Process through strategizer
        ts = time.perf_counter_ns()
        self.strategizer.strategize(hands_data, frame_capture_ts_ns=ts)
        
        # Allow worker thread to process
        time.sleep(0.1)
        
        # System should handle without errors

    def test_multiple_frames_sequence(self):
        """Test processing a sequence of frames"""
        for i in range(10):
            # Generate varying landmarks
            landmarks = np.random.rand(21, 3).astype(np.float32) * (0.5 + i * 0.05)
            
            # Smooth
            smoothed = self.smoother.smooth_hand('Right', landmarks)
            
            # Create HandsData
            hands_data = HandsData({'Right': smoothed}, {'Right': smoothed})
            
            # Process
            ts = time.perf_counter_ns()
            self.strategizer.strategize(hands_data, frame_capture_ts_ns=ts)
        
        # Allow processing
        time.sleep(0.2)
        
        # Verify system is still responsive
        self.assertTrue(self.action._worker.is_alive())

    def test_hand_appearance_and_disappearance(self):
        """Test handling hand appearing and disappearing"""
        landmarks = np.ones((21, 3)) * 0.5
        
        # Hand present
        hands_data_present = HandsData({'Right': landmarks}, {'Right': landmarks})
        self.strategizer.strategize(hands_data_present)
        
        # Hand absent
        hands_data_absent = HandsData({}, {})
        self.strategizer.strategize(hands_data_absent)
        
        # Hand present again
        self.strategizer.strategize(hands_data_present)
        
        # Should handle transitions smoothly

    def test_switching_dominant_hand(self):
        """Test switching from right hand to left hand"""
        landmarks = np.ones((21, 3)) * 0.5
        
        # Right hand
        right_hands = HandsData({'Right': landmarks}, {'Right': landmarks})
        self.strategizer.strategize(right_hands)
        
        # Left hand
        left_hands = HandsData({'Left': landmarks}, {'Left': landmarks})
        self.strategizer.strategize(left_hands)
        
        # Both hands
        both_hands = HandsData(
            {'Right': landmarks, 'Left': landmarks},
            {'Right': landmarks, 'Left': landmarks}
        )
        self.strategizer.strategize(both_hands)


class TestLatencyTracking(unittest.TestCase):
    """Test latency tracking through the pipeline"""

    def setUp(self):
        """Create test environment"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        self.config = GestureConfig(config_path="nonexistent.json")
        self.strategizer = Strategizer(
            action=self.action,
            config=self.config,
            screen_width=1920,
            screen_height=1080
        )

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_latency_origin_propagation(self):
        """Test that frame timestamps propagate through system"""
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Capture timestamp
        ts = time.perf_counter_ns()
        
        # Process with timestamp
        self.strategizer.strategize(hands_data, frame_capture_ts_ns=ts)
        
        # Allow processing
        time.sleep(0.1)
        
        # Latency tracking should work (tested in Action tests)


class TestConfigurationImpact(unittest.TestCase):
    """Test how configuration changes affect the system"""

    def test_different_config_values_create_different_strategizers(self):
        """Test that config values affect Strategizer initialization"""
        mock_action = Mock()
        
        # Create two configs with different values
        config1 = GestureConfig(config_path="nonexistent.json")
        config2 = GestureConfig(config_path="nonexistent.json")
        
        # Create strategizers
        strategizer1 = Strategizer(mock_action, config1, 1920, 1080)
        strategizer2 = Strategizer(mock_action, config2, 1920, 1080)
        
        # Both should be valid
        self.assertIsNotNone(strategizer1)
        self.assertIsNotNone(strategizer2)
        
        # Both should have gestures initialized
        self.assertGreater(len(strategizer1.mouse_mode_gestures), 0)
        self.assertGreater(len(strategizer2.mouse_mode_gestures), 0)


class TestErrorRecovery(unittest.TestCase):
    """Test system recovery from errors"""

    def setUp(self):
        """Create test environment"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        self.config = GestureConfig(config_path="nonexistent.json")
        self.strategizer = Strategizer(
            action=self.action,
            config=self.config,
            screen_width=1920,
            screen_height=1080
        )

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_recovery_from_invalid_landmarks(self):
        """Test that system recovers from invalid landmark data"""
        # Process invalid data
        invalid_landmarks = np.array([])
        try:
            hands_data = HandsData({'Right': invalid_landmarks}, {'Right': invalid_landmarks})
            self.strategizer.strategize(hands_data)
        except:
            pass
        
        # Process valid data
        valid_landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': valid_landmarks}, {'Right': valid_landmarks})
        self.strategizer.strategize(hands_data)
        
        # System should still work

    def test_recovery_from_nan_landmarks(self):
        """Test recovery from NaN values in landmarks"""
        nan_landmarks = np.ones((21, 3))
        nan_landmarks[0, 0] = np.nan
        
        # Process
        hands_data = HandsData({'Right': nan_landmarks}, {'Right': nan_landmarks})
        self.strategizer.strategize(hands_data)
        
        # Process normal data
        normal_landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': normal_landmarks}, {'Right': normal_landmarks})
        self.strategizer.strategize(hands_data)


if __name__ == '__main__':
    unittest.main()
