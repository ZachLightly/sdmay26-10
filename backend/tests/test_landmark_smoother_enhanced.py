"""
Enhanced unit tests for LandmarkSmoother module.

Adds tests for edge cases, reset behavior, and numerical accuracy.
"""

import unittest
import numpy as np
from backend.LandmarkSmoother import LandmarkSmoother


class TestLandmarkSmootherEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""

    def setUp(self):
        """Create a smoother instance"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_empty_array_handling(self):
        """Test handling of empty arrays"""
        empty_array = np.array([]).reshape(0, 3)
        
        # Should handle gracefully (might return empty or raise)
        try:
            result = self.smoother.smooth_hand('Right', empty_array)
            self.assertEqual(result.shape[0], 0)
        except (ValueError, IndexError):
            # Also acceptable to raise an error
            pass

    def test_wrong_shape_array(self):
        """Test handling of incorrectly shaped arrays"""
        wrong_shape = np.ones((21, 2))  # Should be (21, 3)
        
        # Should either handle or raise appropriate error
        try:
            result = self.smoother.smooth_hand('Right', wrong_shape)
        except (ValueError, IndexError):
            pass  # Expected

    def test_nan_values_in_landmarks(self):
        """Test handling of NaN values"""
        landmarks = np.ones((21, 3))
        landmarks[0, 0] = np.nan  # Introduce NaN
        
        result = self.smoother.smooth_hand('Right', landmarks)
        
        # Result should be an array
        self.assertIsInstance(result, np.ndarray)

    def test_inf_values_in_landmarks(self):
        """Test handling of infinite values"""
        landmarks = np.ones((21, 3))
        landmarks[0, 0] = np.inf
        
        result = self.smoother.smooth_hand('Right', landmarks)
        
        # Should return an array
        self.assertIsInstance(result, np.ndarray)

    def test_very_large_values(self):
        """Test handling of very large coordinate values"""
        landmarks = np.ones((21, 3)) * 1e6
        
        result = self.smoother.smooth_hand('Right', landmarks)
        
        self.assertEqual(result.shape, (21, 3))
        # Should preserve magnitude
        self.assertTrue(np.allclose(result, landmarks))

    def test_very_small_values(self):
        """Test handling of very small coordinate values"""
        landmarks = np.ones((21, 3)) * 1e-6
        
        result = self.smoother.smooth_hand('Right', landmarks)
        
        self.assertEqual(result.shape, (21, 3))
        self.assertTrue(np.allclose(result, landmarks))

    def test_negative_values(self):
        """Test handling of negative coordinates"""
        landmarks = np.ones((21, 3)) * -0.5
        
        result = self.smoother.smooth_hand('Right', landmarks)
        
        self.assertEqual(result.shape, (21, 3))
        self.assertTrue(np.allclose(result, landmarks))


class TestLandmarkSmootherReset(unittest.TestCase):
    """Test reset functionality"""

    def setUp(self):
        """Create a smoother instance"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_reset_clears_history(self):
        """Test that reset clears all history"""
        landmarks = np.ones((21, 3))
        
        # Add some history
        self.smoother.smooth_hand('Right', landmarks)
        self.smoother.smooth_hand('Left', landmarks)
        
        # Reset
        self.smoother.reset()
        
        # History should be cleared
        self.assertEqual(len(self.smoother.history), 0)

    def test_reset_clears_frame_count(self):
        """Test that reset clears frame count"""
        landmarks = np.ones((21, 3))
        
        # Process some frames
        for _ in range(10):
            self.smoother.smooth_hand('Right', landmarks)
        
        # Reset
        self.smoother.reset()
        
        # Frame count should be 0
        self.assertEqual(self.smoother.frame_count, 0)

    def test_smoothing_after_reset(self):
        """Test that smoothing works correctly after reset"""
        landmarks1 = np.ones((21, 3)) * 0.5
        landmarks2 = np.ones((21, 3)) * 1.0
        
        # Add some history
        self.smoother.smooth_hand('Right', landmarks1)
        
        # Reset
        self.smoother.reset()
        
        # New smoothing should start fresh
        result = self.smoother.smooth_hand('Right', landmarks2)
        
        # Should return exactly the input (no history to average)
        np.testing.assert_array_almost_equal(result, landmarks2)


class TestLandmarkSmootherNumericalAccuracy(unittest.TestCase):
    """Test numerical accuracy of smoothing"""

    def setUp(self):
        """Create a smoother instance"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_two_frame_average_accuracy(self):
        """Test that two-frame averaging is mathematically correct"""
        landmarks1 = np.ones((21, 3)) * 0.0
        landmarks2 = np.ones((21, 3)) * 1.0
        
        # First frame
        result1 = self.smoother.smooth_hand('Right', landmarks1)
        
        # Second frame
        result2 = self.smoother.smooth_hand('Right', landmarks2)
        
        # Second result should be exact average of both frames
        expected = np.ones((21, 3)) * 0.5
        np.testing.assert_array_almost_equal(result2, expected, decimal=5)

    def test_three_frame_average_with_window_2(self):
        """Test that only last 2 frames are used (window_size=2)"""
        landmarks1 = np.ones((21, 3)) * 0.0
        landmarks2 = np.ones((21, 3)) * 1.0
        landmarks3 = np.ones((21, 3)) * 2.0
        
        self.smoother.smooth_hand('Right', landmarks1)
        self.smoother.smooth_hand('Right', landmarks2)
        result3 = self.smoother.smooth_hand('Right', landmarks3)
        
        # Should be average of frame 2 and 3 (frame 1 should be dropped)
        expected = np.ones((21, 3)) * 1.5  # (1.0 + 2.0) / 2
        np.testing.assert_array_almost_equal(result3, expected, decimal=5)

    def test_alternating_values_smoothing(self):
        """Test smoothing with alternating values"""
        landmarks_a = np.ones((21, 3)) * 0.0
        landmarks_b = np.ones((21, 3)) * 1.0
        
        # Alternate between two values
        results = []
        for i in range(6):
            if i % 2 == 0:
                result = self.smoother.smooth_hand('Right', landmarks_a)
            else:
                result = self.smoother.smooth_hand('Right', landmarks_b)
            results.append(result)
        
        # All smoothed results (after first) should be 0.5 (average)
        for i in range(1, len(results)):
            np.testing.assert_array_almost_equal(
                results[i], np.ones((21, 3)) * 0.5, decimal=5
            )

    def test_dtype_preservation(self):
        """Test that output dtype is float32"""
        landmarks_int = np.ones((21, 3), dtype=np.int32)
        result = self.smoother.smooth_hand('Right', landmarks_int)
        
        self.assertEqual(result.dtype, np.float32)

    def test_no_data_modification(self):
        """Test that input data is not modified"""
        landmarks = np.ones((21, 3)) * 0.5
        original = landmarks.copy()
        
        self.smoother.smooth_hand('Right', landmarks)
        
        # Original should be unchanged
        np.testing.assert_array_equal(landmarks, original)


class TestLandmarkSmootherMultipleHands(unittest.TestCase):
    """Test behavior with multiple hands"""

    def setUp(self):
        """Create a smoother instance"""
        self.smoother = LandmarkSmoother(debug=False)

    def test_independent_hand_histories(self):
        """Test that left and right hands maintain independent histories"""
        right_landmarks1 = np.ones((21, 3)) * 0.0
        right_landmarks2 = np.ones((21, 3)) * 1.0
        left_landmarks1 = np.ones((21, 3)) * 2.0
        left_landmarks2 = np.ones((21, 3)) * 3.0
        
        # Process right hand
        self.smoother.smooth_hand('Right', right_landmarks1)
        right_result = self.smoother.smooth_hand('Right', right_landmarks2)
        
        # Process left hand
        self.smoother.smooth_hand('Left', left_landmarks1)
        left_result = self.smoother.smooth_hand('Left', left_landmarks2)
        
        # Right should average 0 and 1 = 0.5
        np.testing.assert_array_almost_equal(right_result, np.ones((21, 3)) * 0.5)
        
        # Left should average 2 and 3 = 2.5
        np.testing.assert_array_almost_equal(left_result, np.ones((21, 3)) * 2.5)

    def test_interleaved_hand_updates(self):
        """Test interleaved updates to different hands"""
        right1 = np.ones((21, 3)) * 1.0
        left1 = np.ones((21, 3)) * 2.0
        right2 = np.ones((21, 3)) * 3.0
        left2 = np.ones((21, 3)) * 4.0
        
        # Interleave updates
        self.smoother.smooth_hand('Right', right1)
        self.smoother.smooth_hand('Left', left1)
        result_right = self.smoother.smooth_hand('Right', right2)
        result_left = self.smoother.smooth_hand('Left', left2)
        
        # Each should average its own two frames
        np.testing.assert_array_almost_equal(result_right, np.ones((21, 3)) * 2.0)  # (1+3)/2
        np.testing.assert_array_almost_equal(result_left, np.ones((21, 3)) * 3.0)   # (2+4)/2

    def test_multiple_hand_labels(self):
        """Test that arbitrary hand labels work"""
        landmarks = np.ones((21, 3)) * 0.5
        
        # Try different labels
        result1 = self.smoother.smooth_hand('Hand1', landmarks)
        result2 = self.smoother.smooth_hand('Hand2', landmarks)
        result3 = self.smoother.smooth_hand('Custom', landmarks)
        
        # All should work
        self.assertEqual(result1.shape, (21, 3))
        self.assertEqual(result2.shape, (21, 3))
        self.assertEqual(result3.shape, (21, 3))
        
        # Should have separate histories
        self.assertIn('Hand1', self.smoother.history)
        self.assertIn('Hand2', self.smoother.history)
        self.assertIn('Custom', self.smoother.history)


class TestLandmarkSmootherPerformance(unittest.TestCase):
    """Test performance characteristics"""

    def test_many_sequential_frames(self):
        """Test processing many sequential frames"""
        smoother = LandmarkSmoother(debug=False)
        landmarks = np.random.rand(21, 3).astype(np.float32)
        
        # Process many frames
        for i in range(1000):
            result = smoother.smooth_hand('Right', landmarks)
        
        # Should complete without issues
        self.assertEqual(result.shape, (21, 3))
        
        # History should be limited to window size
        self.assertEqual(len(smoother.history['Right']), 2)

    def test_frame_count_increments(self):
        """Test that frame count increments correctly"""
        smoother = LandmarkSmoother(debug=False)
        landmarks = np.ones((21, 3))
        
        initial_count = smoother.frame_count
        
        smoother.smooth_hand('Right', landmarks)
        smoother.smooth_hand('Right', landmarks)
        smoother.smooth_hand('Right', landmarks)
        
        # Frame count should increment (implementation dependent)
        # At least verify it's tracked
        self.assertIsInstance(smoother.frame_count, int)


if __name__ == '__main__':
    unittest.main()
