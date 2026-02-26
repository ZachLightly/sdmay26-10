"""
Unit tests for HandsData module.

Tests the data structures and accessors for hand landmarks.
"""

import unittest
import numpy as np
from backend.HandsData import HandsData


class TestHandStructure(unittest.TestCase):
    """Test Hand class structure and accessors"""

    def setUp(self):
        """Create sample landmark data (MediaPipe format: 21 landmarks)"""
        # 21 landmarks: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
        self.landmarks = np.array([
            [0.5, 0.5, 0.0],   # wrist (0)
            [0.6, 0.4, 0.0],   # thumb (1)
            [0.65, 0.3, 0.0],  # thumb (2)
            [0.7, 0.2, 0.0],   # thumb (3)
            [0.75, 0.1, 0.0],  # thumb (4)
            [0.6, 0.5, 0.0],   # index (5)
            [0.65, 0.6, 0.0],  # index (6)
            [0.7, 0.7, 0.0],   # index (7)
            [0.75, 0.8, 0.0],  # index (8)
            [0.7, 0.5, 0.0],   # middle (9)
            [0.75, 0.6, 0.0],  # middle (10)
            [0.8, 0.7, 0.0],   # middle (11)
            [0.85, 0.8, 0.0],  # middle (12)
            [0.75, 0.45, 0.0], # ring (13)
            [0.8, 0.55, 0.0],  # ring (14)
            [0.85, 0.65, 0.0], # ring (15)
            [0.9, 0.75, 0.0],  # ring (16)
            [0.8, 0.4, 0.0],   # pinky (17)
            [0.85, 0.45, 0.0], # pinky (18)
            [0.9, 0.5, 0.0],   # pinky (19)
            [0.95, 0.55, 0.0], # pinky (20)
        ])

    def test_hand_creation_valid(self):
        """Test creating a Hand with valid landmarks"""
        hand = HandsData.Hand(self.landmarks)
        self.assertTrue(hand.exists)
        self.assertIsNotNone(hand.wrist)

    def test_hand_creation_invalid(self):
        """Test creating a Hand with invalid/empty landmarks"""
        hand = HandsData.Hand(None)
        self.assertFalse(hand.exists)
        self.assertIsNone(hand.wrist)

    def test_finger_access(self):
        """Test accessing individual fingers"""
        hand = HandsData.Hand(self.landmarks)
        
        # Test all fingers exist
        self.assertEqual(len(hand.thumb), 4)
        self.assertEqual(len(hand.index), 4)
        self.assertEqual(len(hand.middle), 4)
        self.assertEqual(len(hand.ring), 4)
        self.assertEqual(len(hand.pinky), 4)

    def test_finger_joints(self):
        """Test accessing individual joints within a finger"""
        hand = HandsData.Hand(self.landmarks)
        
        # Test array access on finger
        self.assertIsNotNone(hand.index[0])  # base
        self.assertIsNotNone(hand.index[3])  # tip
        
        # Test out of bounds
        self.assertIsNone(hand.index[10])

    def test_finger_properties(self):
        """Test finger properties (tip, base)"""
        hand = HandsData.Hand(self.landmarks)
        
        # Tip is the last joint
        np.testing.assert_array_equal(hand.thumb.tip, self.landmarks[4])
        
        # Base is the first joint
        np.testing.assert_array_equal(hand.thumb.base, self.landmarks[1])

    def test_wrist_position(self):
        """Test that wrist position is correctly extracted"""
        hand = HandsData.Hand(self.landmarks)
        np.testing.assert_array_equal(hand.wrist, self.landmarks[0])

    def test_fingertips_container(self):
        """Test FingerTips container creation"""
        thumb_tip = self.landmarks[4]
        index_tip = self.landmarks[8]
        middle_tip = self.landmarks[12]
        ring_tip = self.landmarks[16]
        pinky_tip = self.landmarks[20]
        
        tips = HandsData.FingerTips(thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip)
        
        np.testing.assert_array_equal(tips.thumb, thumb_tip)
        np.testing.assert_array_equal(tips.index, index_tip)


class TestHandsData(unittest.TestCase):
    """Test the main HandsData class"""

    def setUp(self):
        """Create sample landmark data"""
        self.landmarks = np.ones((21, 3)) * 0.5

    def test_hands_data_creation(self):
        """Test creating HandsData instance"""
        landmarks = np.ones((21, 3)) * 0.5
        hands_data = HandsData({'Right': landmarks}, {'Right': landmarks})
        # Should create successfully even with no hands
        self.assertIsNotNone(hands_data)


class TestFinger(unittest.TestCase):
    """Test Finger class"""

    def test_finger_iteration(self):
        """Test iterating over finger joints"""
        joints = [np.array([0.1, 0.1, 0.0]), np.array([0.2, 0.2, 0.0])]
        finger = HandsData.Finger(joints)
        
        joints_list = list(finger)
        self.assertEqual(len(joints_list), 2)

    def test_empty_finger(self):
        """Test empty finger"""
        finger = HandsData.Finger([])
        self.assertEqual(len(finger), 0)
        self.assertIsNone(finger.tip)
        self.assertIsNone(finger.base)


if __name__ == '__main__':
    unittest.main()
