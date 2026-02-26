"""
Unit tests for GestureRecognizer base class and gesture state machine.

Tests gesture detection, state management, and action execution.
"""

import unittest
import numpy as np
from unittest.mock import Mock, MagicMock, call
from backend.gestures.GestureRecognizer import GestureRecognizer
from backend.HandsData import HandsData


class ConcreteGestureRecognizer(GestureRecognizer):
    """Concrete implementation of GestureRecognizer for testing"""

    def __init__(self, action, priority=0, detection_result=False):
        super().__init__(action, priority)
        self.detection_result = detection_result
        self.action_data = None

    def detect_gesture(self, hands_data: HandsData):
        """Simple detection for testing"""
        return (self.detection_result, self.action_data)

    def execute_action(self, data):
        """Simple action execution for testing"""
        if self.action is not None:
            self.action.execute(data)
         
    def update(self, hands_data: HandsData, frame_capture_ts_ns=None):
        """Update method to process hand data and manage state"""
        pass
            
    def reset(self):
        """Reset state for testing"""
        self.detection_result = False
        self.action_data = None
    
    def is_active(self):
        """Return active state for testing"""
        return self.detection_result
    
    def current_state(self):
        return super().current_state()


class TestGestureRecognizerInitialization(unittest.TestCase):
    """Test GestureRecognizer initialization"""

    def test_gesture_recognizer_creation(self):
        """Test creating a gesture recognizer"""
        mock_action = Mock()
        recognizer = ConcreteGestureRecognizer(action=mock_action, priority=5)
        
        self.assertEqual(recognizer.action, mock_action)
        self.assertEqual(recognizer.priority, 5)

    def test_default_priority(self):
        """Test default priority is 0"""
        mock_action = Mock()
        recognizer = ConcreteGestureRecognizer(action=mock_action)
        
        self.assertEqual(recognizer.priority, 0)

    def test_priority_comparison(self):
        """Test comparing recognizers by priority"""
        mock_action = Mock()
        recognizer1 = ConcreteGestureRecognizer(action=mock_action, priority=1)
        recognizer2 = ConcreteGestureRecognizer(action=mock_action, priority=5)
        
        self.assertLess(recognizer1.priority, recognizer2.priority)

    def test_none_action(self):
        """Test creating recognizer with None action"""
        recognizer = ConcreteGestureRecognizer(action=None)
        self.assertIsNone(recognizer.action)


class TestGestureDetection(unittest.TestCase):
    """Test gesture detection"""

    def setUp(self):
        """Create test fixtures"""
        self.mock_action = Mock()
        self.recognizer = ConcreteGestureRecognizer(action=self.mock_action)
        
        # Create sample hand data
        landmarks = np.ones((21, 3)) * 0.5
        self.hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})

    def test_detect_gesture_returns_tuple(self):
        """Test that detect_gesture returns tuple"""
        detected, data = self.recognizer.detect_gesture(self.hands_data)
        
        self.assertIsInstance(detected, bool)

    def test_positive_detection(self):
        """Test positive gesture detection"""
        self.recognizer.detection_result = True
        self.recognizer.action_data = {'position': (100, 200)}
        
        detected, data = self.recognizer.detect_gesture(self.hands_data)
        
        self.assertTrue(detected)
        self.assertEqual(data['position'], (100, 200))

    def test_negative_detection(self):
        """Test negative gesture detection"""
        self.recognizer.detection_result = False
        
        detected, data = self.recognizer.detect_gesture(self.hands_data)
        
        self.assertFalse(detected)

    def test_detection_with_empty_hands(self):
        """Test detection with empty hands"""
        empty_hands = HandsData({}, {})
        detected, data = self.recognizer.detect_gesture(empty_hands)
        
        self.assertFalse(detected)


class TestGestureActionExecution(unittest.TestCase):
    """Test gesture action execution"""

    def setUp(self):
        """Create test fixtures"""
        self.mock_action = Mock()
        self.recognizer = ConcreteGestureRecognizer(action=self.mock_action)

    def test_execute_action(self):
        """Test executing action"""
        test_data = {'x': 100, 'y': 200}
        self.recognizer.execute_action(test_data)
        
        # Mock action should have been called
        self.mock_action.execute.assert_called_once_with(test_data)

    def test_execute_with_none_action(self):
        """Test that None action doesn't cause errors"""
        recognizer = ConcreteGestureRecognizer(action=None)
        # Should not raise
        recognizer.execute_action({'data': 'test'})

    def test_action_receives_correct_data(self):
        """Test that action receives correct data"""
        test_data = {'gesture': 'click', 'x': 50, 'y': 75}
        self.recognizer.execute_action(test_data)
        
        self.mock_action.execute.assert_called_once_with(test_data)

    def test_multiple_action_executions(self):
        """Test executing action multiple times"""
        for i in range(3):
            self.recognizer.execute_action({'iteration': i})
        
        self.assertEqual(self.mock_action.execute.call_count, 3)


class TestGestureRecognizerPriority(unittest.TestCase):
    """Test gesture priority handling"""

    def test_priority_ordering(self):
        """Test that recognizers can be sorted by priority"""
        mock_action = Mock()
        
        recognizers = [
            ConcreteGestureRecognizer(action=mock_action, priority=1),
            ConcreteGestureRecognizer(action=mock_action, priority=10),
            ConcreteGestureRecognizer(action=mock_action, priority=5),
        ]
        
        sorted_recognizers = sorted(recognizers, key=lambda r: r.priority, reverse=True)
        
        priorities = [r.priority for r in sorted_recognizers]
        self.assertEqual(priorities, [10, 5, 1])

    def test_priority_zero_is_default(self):
        """Test that priority 0 works as default"""
        mock_action = Mock()
        recognizer = ConcreteGestureRecognizer(action=mock_action)
        
        self.assertEqual(recognizer.priority, 0)

    def test_negative_priority(self):
        """Test that negative priorities work"""
        mock_action = Mock()
        recognizer = ConcreteGestureRecognizer(action=mock_action, priority=-5)
        
        self.assertEqual(recognizer.priority, -5)


class TestGestureRecognitionWorkflow(unittest.TestCase):
    """Test complete gesture recognition workflow"""

    def setUp(self):
        """Create test fixtures"""
        self.mock_action = Mock()
        self.recognizer = ConcreteGestureRecognizer(action=self.mock_action)
        
        # Create sample hand data
        landmarks = np.ones((21, 3)) * 0.5
        self.hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})

    def test_full_detection_and_execution(self):
        """Test detecting gesture and executing action"""
        self.recognizer.detection_result = True
        self.recognizer.action_data = {'x': 100, 'y': 150}
        
        # Detect
        detected, data = self.recognizer.detect_gesture(self.hands_data)
        
        # Execute if detected
        if detected:
            self.recognizer.execute_action(data)
        
        # Verify
        self.assertTrue(detected)
        self.mock_action.execute.assert_called_once()

    def test_no_execution_on_non_detection(self):
        """Test that action is not executed if gesture not detected"""
        self.recognizer.detection_result = False
        
        detected, data = self.recognizer.detect_gesture(self.hands_data)
        
        # Don't execute if not detected
        if detected:
            self.recognizer.execute_action(data)
        
        # Action should not have been called
        self.mock_action.execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
