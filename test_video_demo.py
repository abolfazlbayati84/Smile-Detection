"""Check multi-face annotation without modifying inference inputs."""

import unittest
from unittest.mock import patch

import numpy as np

from video_demo import annotate_frame


class AnnotationTests(unittest.TestCase):
    def test_no_faces(self):
        frame = np.zeros((120, 200, 3), np.uint8)
        with patch("video_demo.detect_faces", return_value=[]):
            canvas, results = annotate_frame(frame, None, {})
        self.assertEqual(results, [])
        self.assertTrue(np.all(frame == 0))
        self.assertTrue(np.any(canvas != frame))

    def test_multiple_faces_and_invalid_landmarks(self):
        frame = np.zeros((200, 300, 3), np.uint8)
        detections = [np.array([10, 70, 50, 60, .99]), np.array([120, 70, 60, 60, .98]),
                      np.array([-10, -5, 25, 30, .95])]
        def predict(selected, source, face):
            self.assertIs(source, frame)
            self.assertTrue(np.all(source == 0))
            if face[0] < 0:
                raise ValueError("Invalid eyes")
            probability = .8 if face[0] == 10 else .54
            return {"smile": probability >= .55, "smile_probability": probability, "threshold": .55}
        with patch("video_demo.detect_faces", return_value=detections), patch("video_demo.predict_face", side_effect=predict):
            canvas, results = annotate_frame(frame, None, {})
        self.assertEqual([r["smile"] for r in results], [True, False, None])
        self.assertTrue(np.all(frame == 0))
        self.assertEqual(canvas.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
