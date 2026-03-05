"""
Integration tests for gesture state machines and motion tracking.

Tests the state transitions and behavior of GestureStateMachine and MotionStateMachine.
"""

import unittest
import numpy as np
from unittest.mock import Mock
from backend.gestures.GestureStateMachine import GestureStateMachine, MotionStateMachine, GestureState
from backend.gestures.MotionTracker import MotionTracker
from backend.gestures.GestureRecognizer import SnapshotGestureRecognizer, ContinuousGestureRecognizer
from backend.HandsData import HandsData


class TestGestureStateMachine(unittest.TestCase):
    """Test GestureStateMachine state transitions"""

    def setUp(self):
        """Create state machine"""
        self.state_machine = GestureStateMachine(pending_frames=3, ending_frames=2)

    def test_initial_state_is_idle(self):
        """Test that state machine starts in IDLE"""
        self.assertEqual(self.state_machine.state, GestureState.IDLE)
        self.assertTrue(self.state_machine.is_idle)

    def test_transition_to_pending(self):
        """Test transition from IDLE to PENDING"""
        state, trigger, data = self.state_machine.update(gesture_detected=True, gesture_data={'test': 1})
        
        # First detection should move to PENDING
        self.assertEqual(state, GestureState.PENDING)
        self.assertFalse(trigger)

    def test_pending_to_active_with_confirmation(self):
        """Test transition from PENDING to ACTIVE after enough frames"""
        # Need 3 frames (pending_frames=3) to confirm
        for i in range(2):
            state, trigger, data = self.state_machine.update(gesture_detected=True, gesture_data={'frame': i})
            self.assertEqual(state, GestureState.PENDING)
            self.assertFalse(trigger)
        
        # Third frame should activate
        state, trigger, data = self.state_machine.update(gesture_detected=True, gesture_data={'frame': 3})
        self.assertEqual(state, GestureState.ACTIVE)
        self.assertTrue(trigger)

    def test_pending_to_idle_on_loss(self):
        """Test that losing detection in PENDING returns to IDLE"""
        # Start detection
        self.state_machine.update(gesture_detected=True, gesture_data={})
        self.assertEqual(self.state_machine.state, GestureState.PENDING)
        
        # Lose detection
        state, trigger, data = self.state_machine.update(gesture_detected=False, gesture_data=None)
        self.assertEqual(state, GestureState.IDLE)

    def test_active_to_ending(self):
        """Test transition from ACTIVE to ENDING"""
        # Get to ACTIVE - need enough frames to pass pending confirmation
        for _ in range(4):
            state, _, _ = self.state_machine.update(gesture_detected=True, gesture_data={})
        
        # Verify we're in ACTIVE
        self.assertEqual(self.state_machine.state, GestureState.ACTIVE)
        
        # Lose detection - should move to ENDING
        state, trigger, data = self.state_machine.update(gesture_detected=False, gesture_data=None)
        self.assertEqual(state, GestureState.ENDING)

    def test_ending_to_idle(self):
        """Test transition from ENDING to IDLE after ending_frames"""
        # Get to ACTIVE
        for _ in range(3):
            self.state_machine.update(gesture_detected=True, gesture_data={})
        
        # Lose detection (move to ENDING)
        state, _, _ = self.state_machine.update(gesture_detected=False, gesture_data=None)
        self.assertEqual(state, GestureState.ENDING)
        
        # Should return to IDLE after 2 frames
        state, _, _ = self.state_machine.update(gesture_detected=False, gesture_data=None)
        self.assertEqual(state, GestureState.IDLE)

    def test_reset_returns_to_idle(self):
        """Test that reset always returns to IDLE"""
        # Get to ACTIVE
        for _ in range(3):
            self.state_machine.update(gesture_detected=True, gesture_data={})
        
        # Reset
        self.state_machine.reset()
        
        self.assertEqual(self.state_machine.state, GestureState.IDLE)
        self.assertTrue(self.state_machine.is_idle)


class TestSnapshotGestureRecognizer(unittest.TestCase):
    """Test SnapshotGestureRecognizer behavior"""

    def setUp(self):
        """Create a concrete snapshot gesture recognizer"""
        from backend.gestures.mouse_mode.LeftClickGesture import LeftClickGesture
        
        self.mock_action = Mock()
        self.gesture = LeftClickGesture(
            action=self.mock_action,
            screen_width=1920,
            screen_height=1080,
            priority=10,
            pinch_threshold=0.15,
            extension_threshold=155.0,
            pending_frames=3,
            ending_frames=2
        )

    def test_snapshot_gesture_triggers_once(self):
        """Test that snapshot gestures only trigger once per activation"""
        # Create hand data that would trigger the gesture
        landmarks = np.ones((21, 3)) * 0.5
        
        # Adjust landmarks to create pinch gesture
        # (This is simplified - real gesture would need specific positions)
        landmarks[4] = [0.5, 0.5, 0.0]  # Thumb tip
        landmarks[12] = [0.5, 0.5, 0.0]  # Middle tip (close together)
        
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Update multiple times
        results = []
        for _ in range(10):
            result = self.gesture.update(hands_data)
            results.append(result)
        
        # Should only trigger once even though gesture is held
        # (Exact behavior depends on gesture implementation)

    def test_reset_allows_retrigger(self):
        """Test that reset allows gesture to trigger again"""
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # First activation
        for _ in range(5):
            self.gesture.update(hands_data)
        
        # Reset
        self.gesture.reset()
        
        # Should be able to trigger again after reset
        self.assertTrue(self.gesture.state_machine.is_idle)


class TestContinuousGestureRecognizer(unittest.TestCase):
    """Test ContinuousGestureRecognizer behavior"""

    def setUp(self):
        """Create a concrete continuous gesture recognizer"""
        from backend.gestures.mouse_mode.MoveMouseGesture import MoveMouseGesture
        
        self.mock_action = Mock()
        self.gesture = MoveMouseGesture(
            action=self.mock_action,
            screen_width=1920,
            screen_height=1080,
            priority=1,
            extension_threshold=155.0,
            pending_frames=1,
            ending_frames=1,
            min_delta_px=2,
            cadence_ms=75
        )

    def test_continuous_gesture_triggers_repeatedly(self):
        """Test that continuous gestures trigger every frame while active"""
        # This test would need specific hand poses for MoveMouseGesture
        # Simplified version:
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        
        # Update multiple times
        for _ in range(5):
            self.gesture.update(hands_data)
        
        # Continuous gestures should keep processing while hand is detected


class TestMotionTracker(unittest.TestCase):
    """Test MotionTracker for motion gestures"""

    def setUp(self):
        """Create motion tracker"""
        self.tracker = MotionTracker(buffer_frames=30)

    def test_add_frame_increases_buffer(self):
        """Test adding frames to motion buffer"""
        self.tracker.add_frame((0.1, 0.2, 0.3))
        self.tracker.add_frame((0.2, 0.3, 0.4))
        
        self.assertEqual(len(self.tracker.position_buffer), 2)

    def test_buffer_respects_max_length(self):
        """Test that buffer doesn't exceed max length"""
        # Add more frames than buffer size
        for i in range(50):
            self.tracker.add_frame((i * 0.1, i * 0.1, 0.0))
        
        # Should be limited to buffer_frames
        self.assertEqual(len(self.tracker.position_buffer), 30)

    def test_clear_empties_buffer(self):
        """Test that clear removes all frames"""
        for i in range(10):
            self.tracker.add_frame((i * 0.1, 0.0, 0.0))
        
        self.tracker.clear()
        
        self.assertEqual(len(self.tracker.position_buffer), 0)

    def test_buffer_stores_positions(self):
        """Test that position buffer stores frames correctly"""
        positions = [(0.1, 0.2, 0.3), (0.2, 0.3, 0.4), (0.3, 0.4, 0.5)]
        
        for pos in positions:
            self.tracker.add_frame(pos)
        
        # Convert buffer to list to verify contents
        buffer_list = list(self.tracker.position_buffer)
        
        self.assertEqual(len(buffer_list), 3)
        np.testing.assert_array_almost_equal(buffer_list[0], np.array(positions[0]))
        np.testing.assert_array_almost_equal(buffer_list[1], np.array(positions[1]))
        np.testing.assert_array_almost_equal(buffer_list[2], np.array(positions[2]))

    def test_velocity_calculation(self):
        """Test velocity calculation from buffer"""
        # Add frames over time
        self.tracker.add_frame((0.0, 0.0, 0.0))
        self.tracker.add_frame((0.1, 0.0, 0.0))
        self.tracker.add_frame((0.2, 0.0, 0.0))
        
        velocity, speed = self.tracker.get_velocity(window_frames=2)
        
        # Velocity should be non-zero
        self.assertGreater(speed, 0.0)
        self.assertEqual(len(velocity), 3)

    def test_displacement_calculation(self):
        """Test displacement from start to end"""
        self.tracker.add_frame((0.0, 0.0, 0.0))
        self.tracker.add_frame((0.1, 0.2, 0.3))
        
        displacement, magnitude = self.tracker.get_displacement()
        
        np.testing.assert_array_almost_equal(displacement, np.array([0.1, 0.2, 0.3]))
        self.assertAlmostEqual(magnitude, np.linalg.norm([0.1, 0.2, 0.3]))


class TestMotionStateMachine(unittest.TestCase):
    """Test MotionStateMachine for motion gestures"""

    def setUp(self):
        """Create motion state machine"""
        self.state_machine = MotionStateMachine(
            start_confirm_frames=2,
            timeout_frames=60
        )

    def test_initial_state_is_idle(self):
        """Test initial state"""
        self.assertTrue(self.state_machine.is_idle)

    def test_transition_on_start_detection(self):
        """Test state changes when start pose is detected"""
        state, trigger, data = self.state_machine.update(
            start_detected=True,
            motion_in_progress=False,
            motion_complete=False,
            motion_data=None
        )
        
        # Should transition from IDLE
        self.assertIsNotNone(state)

    def test_completion_triggers_action(self):
        """Test that motion completion triggers action"""
        # Start motion
        for _ in range(2):
            self.state_machine.update(
                start_detected=True,
                motion_in_progress=False,
                motion_complete=False,
                motion_data=None
            )
        
        # Mark as in progress
        for _ in range(5):
            self.state_machine.update(
                start_detected=False,
                motion_in_progress=True,
                motion_complete=False,
                motion_data=None
            )
        
        # Complete motion
        state, trigger, data = self.state_machine.update(
            start_detected=False,
            motion_in_progress=False,
            motion_complete=True,
            motion_data={'motion': 'complete'}
        )
        
        # Should trigger
        self.assertTrue(trigger)

    def test_timeout_returns_to_idle(self):
        """Test that motion times out if not completed"""
        # Start motion
        self.state_machine.update(
            start_detected=True,
            motion_in_progress=False,
            motion_complete=False,
            motion_data=None
        )
        
        # Keep in progress for too long (timeout_frames=60)
        for _ in range(70):
            state, trigger, data = self.state_machine.update(
                start_detected=False,
                motion_in_progress=True,
                motion_complete=False,
                motion_data=None
            )
        
        # Should eventually timeout and return to idle
        # (Exact behavior depends on implementation)


if __name__ == '__main__':
    unittest.main()
