"""
Unit tests for Action module.

Tests mouse/keyboard action execution and latency tracking.
Tests use mock objects to avoid actual system calls.
"""

import unittest
import time
from unittest.mock import Mock, MagicMock, patch
from backend.Action import Action, MouseTest, KeyboardTest


class MockMouse(MouseTest):
    """Mock mouse implementation for testing"""

    def __init__(self):
        self.call_history = []
        self.position = (0, 0)

    def move_cursor(self, x: int, y: int):
        self.call_history.append(('move', x, y))
        self.position = (x, y)

    def left_click(self, x: int = None, y: int = None):
        self.call_history.append(('left_click', x, y))

    def double_click(self, x: int = None, y: int = None):
        self.call_history.append(('double_click', x, y))

    def right_click(self, x: int = None, y: int = None):
        self.call_history.append(('right_click', x, y))

    def scroll(self, delta_x: int = 0, delta_y: int = 0):
        self.call_history.append(('scroll', delta_x, delta_y))


class MockKeyboard(KeyboardTest):
    """Mock keyboard implementation for testing"""

    def __init__(self):
        self.call_history = []

    def press_key(self, key):
        self.call_history.append(('press', key))

    def release_key(self, key):
        self.call_history.append(('release', key))

    def press_and_release_key(self, key):
        self.call_history.append(('press_and_release', key))

    def perform_macro(self, keys: list):
        self.call_history.append(('macro', keys))


class TestActionInitialization(unittest.TestCase):
    """Test Action class initialization"""

    def test_action_with_mocks(self):
        """Test creating Action with mock devices"""
        mock_mouse = MockMouse()
        mock_keyboard = MockKeyboard()
        
        action = Action(mouse=mock_mouse, keyboard_test=mock_keyboard)
        
        self.assertEqual(action.mouse, mock_mouse)
        self.assertEqual(action.keyboard, mock_keyboard)

    def test_action_without_mocks(self):
        """Test creating Action uses default devices if not provided"""
        action = Action()
        
        # Should create with default mouse and keyboard
        self.assertIsNotNone(action.mouse)
        self.assertIsNotNone(action.keyboard)

    def test_latency_tracking_initialization(self):
        """Test that latency tracking is initialized"""
        action = Action(mouse=MockMouse(), keyboard_test=MockKeyboard())
        
        self.assertEqual(len(action._latency_samples_ms), 0)
        self.assertIsNone(action._latest_latency_ms)
        self.assertIsNone(action._avg_latency_ms)
        self.assertIsNone(action._p95_latency_ms)

    def test_worker_thread_starts(self):
        """Test that worker thread is started"""
        action = Action(mouse=MockMouse(), keyboard_test=MockKeyboard())
        
        self.assertTrue(action._worker.is_alive())


class TestMouseActions(unittest.TestCase):
    """Test mouse action execution"""

    def setUp(self):
        """Create Action instance with mock mouse"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_move_cursor(self):
        """Test moving the cursor"""
        # Note: Action may queue this asynchronously
        x, y = 100, 200
        # Get method from action (if exposed)
        self.action.mouse.move_cursor(x, y)
        
        # Mock should record the call
        self.assertEqual(self.action.mouse.position, (x, y))

    def test_left_click(self):
        """Test left click"""
        self.action.mouse.left_click(100, 200)
        
        # Check call was recorded
        self.assertIn(('left_click', 100, 200), self.mock_mouse.call_history)

    def test_right_click(self):
        """Test right click"""
        self.action.mouse.right_click(150, 250)
        
        self.assertIn(('right_click', 150, 250), self.mock_mouse.call_history)

    def test_double_click(self):
        """Test double click"""
        self.action.mouse.double_click(100, 100)
        
        self.assertIn(('double_click', 100, 100), self.mock_mouse.call_history)

    def test_scroll(self):
        """Test scrolling"""
        self.action.mouse.scroll(delta_x=0, delta_y=3)
        
        self.assertIn(('scroll', 0, 3), self.mock_mouse.call_history)


class TestKeyboardActions(unittest.TestCase):
    """Test keyboard action execution"""

    def setUp(self):
        """Create Action instance with mock keyboard"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_press_key(self):
        """Test pressing a key"""
        self.action.keyboard.press_key('a')
        self.assertIn(('press', 'a'), self.mock_keyboard.call_history)

    def test_release_key(self):
        """Test releasing a key"""
        self.action.keyboard.release_key('a')
        self.assertIn(('release', 'a'), self.mock_keyboard.call_history)

    def test_press_and_release(self):
        """Test pressing and releasing a key"""
        self.action.keyboard.press_and_release_key('enter')
        self.assertIn(('press_and_release', 'enter'), self.mock_keyboard.call_history)

    def test_perform_macro(self):
        """Test performing a macro"""
        keys = ['ctrl', 'a']
        self.action.keyboard.perform_macro(keys)
        self.assertIn(('macro', keys), self.mock_keyboard.call_history)


class TestActionQueueing(unittest.TestCase):
    """Test action queueing and async execution"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=2)

    def test_action_queue_exists(self):
        """Test that action queue is created"""
        self.assertIsNotNone(self.action._action_queue)
        self.assertEqual(self.action._action_queue.maxsize, 256)

    def test_enqueue_action(self):
        """Test enqueueing an action"""
        def dummy_action():
            pass
        
        result = self.action._enqueue_action(dummy_action, args=())
        self.assertTrue(result)

    def test_enqueue_action_queue_full(self):
        """Test behavior when queue is full"""
        # Fill up the queue
        def dummy_action():
            pass
        
        # Try to fill beyond capacity with drop_if_full=True
        for i in range(300):
            result = self.action._enqueue_action(dummy_action, args=(), drop_if_full=True)
            # Some should succeed, some might be dropped
            self.assertIsNotNone(result)


class TestLatencyTracking(unittest.TestCase):
    """Test latency measurement and reporting"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_latency_recording(self):
        """Test that latency can be recorded"""
        origin_ns = time.perf_counter_ns()
        
        self.action._record_action_latency(origin_ns=origin_ns)
        
        # Should have recorded a sample
        self.assertGreater(len(self.action._latency_samples_ms), 0)

    def test_latest_latency(self):
        """Test retrieving latest latency"""
        origin_ns = time.perf_counter_ns()
        self.action._record_action_latency(origin_ns=origin_ns)
        
        self.assertIsNotNone(self.action._latest_latency_ms)
        self.assertGreaterEqual(self.action._latest_latency_ms, 0)

    def test_multiple_latency_samples(self):
        """Test accumulating multiple latency samples"""
        for _ in range(5):
            origin_ns = time.perf_counter_ns()
            self.action._record_action_latency(origin_ns=origin_ns)
        
        # Should have multiple samples
        self.assertEqual(len(self.action._latency_samples_ms), 5)


if __name__ == '__main__':
    unittest.main()
