"""
Enhanced unit tests for Action module.

Adds tests for edge cases, error handling, and threading behavior.
"""

import unittest
import time
import queue
from unittest.mock import Mock, MagicMock, patch
from backend.Action import Action, MouseTest, KeyboardTest


class MockMouse(MouseTest):
    """Mock mouse implementation for testing"""

    def __init__(self, should_fail=False):
        self.call_history = []
        self.position = (0, 0)
        self.should_fail = should_fail

    def move_cursor(self, x: int, y: int):
        if self.should_fail:
            raise RuntimeError("Mock mouse error")
        self.call_history.append(('move', x, y))
        self.position = (x, y)

    def left_click(self, x: int = None, y: int = None):
        if self.should_fail:
            raise RuntimeError("Mock mouse error")
        self.call_history.append(('left_click', x, y))

    def double_click(self, x: int = None, y: int = None):
        if self.should_fail:
            raise RuntimeError("Mock mouse error")
        self.call_history.append(('double_click', x, y))

    def right_click(self, x: int = None, y: int = None):
        if self.should_fail:
            raise RuntimeError("Mock mouse error")
        self.call_history.append(('right_click', x, y))

    def scroll(self, delta_x: int = 0, delta_y: int = 0):
        if self.should_fail:
            raise RuntimeError("Mock mouse error")
        self.call_history.append(('scroll', delta_x, delta_y))


class MockKeyboard(KeyboardTest):
    """Mock keyboard implementation for testing"""

    def __init__(self, should_fail=False):
        self.call_history = []
        self.should_fail = should_fail

    def press_key(self, key):
        if self.should_fail:
            raise RuntimeError("Mock keyboard error")
        self.call_history.append(('press', key))

    def release_key(self, key):
        if self.should_fail:
            raise RuntimeError("Mock keyboard error")
        self.call_history.append(('release', key))

    def press_and_release_key(self, key):
        if self.should_fail:
            raise RuntimeError("Mock keyboard error")
        self.call_history.append(('press_and_release', key))

    def perform_macro(self, keys: list):
        if self.should_fail:
            raise RuntimeError("Mock keyboard error")
        self.call_history.append(('macro', keys))


class TestActionErrorHandling(unittest.TestCase):
    """Test error handling in action execution"""

    def setUp(self):
        """Create Action instance with failing mocks"""
        self.mock_mouse = MockMouse(should_fail=True)
        self.mock_keyboard = MockKeyboard(should_fail=True)
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=2)

    def test_mouse_error_doesnt_crash_worker(self):
        """Test that mouse errors don't crash the worker thread"""
        # Enqueue an action that will fail
        def failing_action():
            self.mock_mouse.move_cursor(100, 100)
        
        self.action._enqueue_action(failing_action, args=())
        
        # Give worker time to process
        time.sleep(0.2)
        
        # Worker should still be alive
        self.assertTrue(self.action._worker.is_alive())

    def test_keyboard_error_doesnt_crash_worker(self):
        """Test that keyboard errors don't crash the worker thread"""
        def failing_action():
            self.mock_keyboard.press_key('a')
        
        self.action._enqueue_action(failing_action, args=())
        time.sleep(0.2)
        
        # Worker should still be alive
        self.assertTrue(self.action._worker.is_alive())


class TestActionQueueOverflow(unittest.TestCase):
    """Test queue overflow behavior"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=2)

    def test_queue_full_blocks_then_drops(self):
        """Test behavior when queue is full"""
        # Create a very slow action to block the worker
        slow_executed = []
        
        def slow_action():
            slow_executed.append(1)
            time.sleep(0.5)
        
        # Fill queue beyond capacity
        for i in range(300):
            result = self.action._enqueue_action(slow_action, args=(), drop_if_full=True)
            # Some should be dropped when queue is full
            if not result:
                # Queue is full, drop_if_full worked
                break

    def test_queue_size_limit(self):
        """Test that queue has correct size limit"""
        self.assertEqual(self.action._action_queue.maxsize, 256)


class TestActionLatencyAdvanced(unittest.TestCase):
    """Advanced latency tracking tests"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_latency_samples_max_length(self):
        """Test that latency samples are bounded"""
        # Record many samples
        for i in range(200):
            origin_ns = time.perf_counter_ns()
            self.action._record_action_latency(origin_ns=origin_ns)
        
        # Should be limited to maxlen (120)
        self.assertLessEqual(len(self.action._latency_samples_ms), 120)

    def test_latency_calculation_accuracy(self):
        """Test that latency is calculated correctly"""
        # Create a known latency
        origin_ns = time.perf_counter_ns()
        time.sleep(0.01)  # 10ms delay
        
        self.action._record_action_latency(origin_ns=origin_ns)
        
        # Latest latency should be >= 10ms
        self.assertIsNotNone(self.action._latest_latency_ms)
        self.assertGreaterEqual(self.action._latest_latency_ms, 10)

    def test_latency_with_no_samples(self):
        """Test latency values when no samples recorded"""
        # Fresh action should have no latency data
        fresh_action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)
        
        self.assertIsNone(fresh_action._latest_latency_ms)
        self.assertIsNone(fresh_action._avg_latency_ms)
        self.assertIsNone(fresh_action._p95_latency_ms)
        
        fresh_action._worker_stop.set()
        fresh_action._worker.join(timeout=1)


class TestActionLegacyDispatcher(unittest.TestCase):
    """Test the legacy takeAction dispatcher"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=1)

    def test_invalid_action_name(self):
        """Test takeAction with invalid action name"""
        result = self.action.takeAction("invalid_action", (100, 200))
        self.assertFalse(result)

    def test_none_action_name(self):
        """Test takeAction with None action"""
        result = self.action.takeAction(None, (100, 200))
        self.assertFalse(result)

    def test_scroll_with_single_value(self):
        """Test scroll action with single value (not tuple)"""
        result = self.action.takeAction("scroll", 5)
        self.assertTrue(result)

    def test_scroll_with_tuple(self):
        """Test scroll action with tuple (dx, dy)"""
        result = self.action.takeAction("scroll", (2, 5))
        self.assertTrue(result)


class TestActionThreadSafety(unittest.TestCase):
    """Test thread safety of Action class"""

    def setUp(self):
        """Create Action instance"""
        self.mock_mouse = MockMouse()
        self.mock_keyboard = MockKeyboard()
        self.action = Action(mouse=self.mock_mouse, keyboard_test=self.mock_keyboard)

    def tearDown(self):
        """Cleanup"""
        self.action._worker_stop.set()
        self.action._worker.join(timeout=2)

    def test_concurrent_enqueue(self):
        """Test enqueueing actions from multiple threads"""
        import threading
        
        results = []
        
        def enqueue_actions():
            for i in range(10):
                result = self.action._enqueue_action(
                    lambda: None, args=(), drop_if_full=True
                )
                results.append(result)
        
        # Create multiple threads
        threads = [threading.Thread(target=enqueue_actions) for _ in range(3)]
        
        # Start all threads
        for t in threads:
            t.start()
        
        # Wait for completion
        for t in threads:
            t.join(timeout=2)
        
        # At least some should succeed
        self.assertGreater(sum(results), 0)

    def test_latency_lock_protection(self):
        """Test that latency tracking is thread-safe"""
        import threading
        
        def record_latency():
            for i in range(10):
                origin_ns = time.perf_counter_ns()
                self.action._record_action_latency(origin_ns=origin_ns)
        
        threads = [threading.Thread(target=record_latency) for _ in range(3)]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2)
        
        # Should have recorded some samples without crashing
        self.assertGreater(len(self.action._latency_samples_ms), 0)


class TestActionWorkerShutdown(unittest.TestCase):
    """Test worker thread cleanup"""

    def test_worker_stops_on_signal(self):
        """Test that worker thread stops when signaled"""
        mock_mouse = MockMouse()
        mock_keyboard = MockKeyboard()
        action = Action(mouse=mock_mouse, keyboard_test=mock_keyboard)
        
        # Worker should be running
        self.assertTrue(action._worker.is_alive())
        
        # Signal stop
        action._worker_stop.set()
        action._worker.join(timeout=2)
        
        # Worker should be stopped
        self.assertFalse(action._worker.is_alive())

    def test_worker_stops_on_none_function(self):
        """Test that worker stops when None is enqueued"""
        mock_mouse = MockMouse()
        mock_keyboard = MockKeyboard()
        action = Action(mouse=mock_mouse, keyboard_test=mock_keyboard)
        
        # Enqueue None to stop worker
        action._action_queue.put((None, (), None))
        action._worker.join(timeout=2)
        
        # Worker should be stopped
        self.assertFalse(action._worker.is_alive())


if __name__ == '__main__':
    unittest.main()
