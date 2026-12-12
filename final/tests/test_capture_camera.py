import unittest
from unittest.mock import patch
import numpy as np
from tools.capture_dataset import read_frame,open_capture_camera


class Camera:
    def __init__(self,frames):
        self.frames=iter(frames)
        self.released=False
    def read(self): return next(self.frames,(False,None))
    def release(self): self.released=True
    def isOpened(self): return True
    def set(self,*args): return True


class CameraTests(unittest.TestCase):
    def test_initial_empty_frames_are_retried(self):
        frame=np.zeros((2,2,3),np.uint8)
        camera=Camera([(False,None),(True,None),(True,frame)])
        with patch('tools.capture_dataset.time.sleep'):
            self.assertIs(read_frame(camera),frame)

    def test_persistently_empty_camera_returns_none(self):
        with patch('tools.capture_dataset.time.sleep'):
            self.assertIsNone(read_frame(Camera([]),attempts=3))

    def test_failed_backend_is_released_before_fallback(self):
        first=Camera([]); frame=np.zeros((2,2,3),np.uint8); second=Camera([(True,frame)])
        with patch('tools.capture_dataset.open_camera',return_value=first), patch('tools.capture_dataset.cv2.VideoCapture',return_value=second), patch('tools.capture_dataset.time.sleep'):
            camera,actual=open_capture_camera(0)
        self.assertTrue(first.released)
        self.assertIs(camera,second)
        self.assertIs(actual,frame)


if __name__=='__main__': unittest.main()
