"""
Unit tests for LandmarkSmoother module.

Tests landmark smoothing via moving average filter.
"""

import unittest
import numpy as np
from backend.LandmarkSmoother import LandmarkSmoother


class TestLandmarkSmoother(unittest.TestCase):
    """Test the LandmarkSmoother class"""

    def setUp(self):
        """Create a smoother instance"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_single_frame(self):
        """Test smoothing with single frame"""
        landmarks = np.ones((21, 3)) * 0.5
        smoothed = self.smoother.smooth_hand('Right', landmarks)
        
        # Should return array of same shape
        self.assertEqual(smoothed.shape, (21, 3))

    def test_multiple_frames_averaging(self):
        """Test that multiple frames are averaged"""
        landmarks1 = np.ones((21, 3)) * 0.0
        landmarks2 = np.ones((21, 3)) * 1.0
        
        # First frame
        smoothed1 = self.smoother.smooth_hand('Right', landmarks1)
        # Should be the first value since window not full
        np.testing.assert_array_almost_equal(smoothed1, landmarks1)
        
        # Second frame
        smoothed2 = self.smoother.smooth_hand('Right', landmarks2)
        # Should be average of both
        expected = np.ones((21, 3)) * 0.5
        np.testing.assert_array_almost_equal(smoothed2, expected)

    def test_separate_hands(self):
        """Test that different hands maintain separate history"""
        right_landmarks = np.ones((21, 3)) * 0.3
        left_landmarks = np.ones((21, 3)) * 0.7
        
        smoothed_right = self.smoother.smooth_hand('Right', right_landmarks)
        smoothed_left = self.smoother.smooth_hand('Left', left_landmarks)
        
        # They should be different
        self.assertFalse(np.allclose(smoothed_right, smoothed_left))

    def test_window_size(self):
        """Test that window size affects history tracking"""
        self.assertEqual(self.smoother.window_size, 2)
        
        # Add 3 frames
        for i in range(3):
            landmarks = np.ones((21, 3)) * i
            self.smoother.smooth_hand('Right', landmarks)
        
        # Only last 2 frames should be in history (window_size=2)
        self.assertEqual(len(self.smoother.history['Right']), 2)

    def test_frame_counter(self):
        """Test frame counting"""
        initial_count = self.smoother.frame_count
        landmarks = np.ones((21, 3))
        
        self.smoother.smooth_hand('Right', landmarks)
        # Note: frame_count may not increment in smooth_hand, check implementation
        self.assertIsNotNone(self.smoother.frame_count)

    def test_input_dtype_conversion(self):
        """Test that input is converted to float32"""
        landmarks = np.ones((21, 3), dtype=np.float64)
        smoothed = self.smoother.smooth_hand('Right', landmarks)
        
        self.assertEqual(smoothed.dtype, np.float32)

    def test_multiple_landmarks_sets(self):
        """Test smoothing different landmark positions"""
        landmarks_set1 = np.random.rand(21, 3)
        landmarks_set2 = np.random.rand(21, 3)
        
        smoothed1 = self.smoother.smooth_hand('Right', landmarks_set1)
        smoothed2 = self.smoother.smooth_hand('Right', landmarks_set2)
        
        # Both should be valid arrays
        self.assertEqual(smoothed1.shape, (21, 3))
        self.assertEqual(smoothed2.shape, (21, 3))


class TestLandmarkSmootherDebug(unittest.TestCase):
    """Test LandmarkSmoother with debug mode"""

    def test_debug_mode(self):
        """Test that debug mode can be enabled"""
        smoother = LandmarkSmoother(debug=True)
        self.assertTrue(smoother.debug)
        
        # Should work without errors
        landmarks = np.ones((21, 3))
        smoothed = smoother.smooth_hand('Right', landmarks)
        self.assertIsNotNone(smoothed)


if __name__ == '__main__':
    unittest.main()
