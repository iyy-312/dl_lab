import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from gesture_core import (PinchState, KeyGestureState, map_to_client, smooth_point,
                          physical_side, select_hands, DragPointer, PinchCalibration, HandRoleTracker)
from gesture_control import Output, brightness_hint, annotate
import numpy as np


class InteractionTests(unittest.TestCase):
    def test_pointer_reaches_all_edges_after_repeated_drags_and_reacquisition(self):
        p, rect = DragPointer(2), (100, 200, 1100, 800)
        p.update((.5, .5), rect, 0)
        now = 0
        for hand_start, hand_end in (((.5,.5),(.65,.6)), ((.4,.5),(.3,.4)), ((.55,.5),(.6,.6))):
            now += 1
            p.update(hand_start, rect, now, "down")
            p.update(hand_end, rect, now + .3)
            landing = p.update(hand_end, rect, now + .4, "up")
            self.assertEqual(p.update(hand_end, rect, now + .6), landing)
            self.assertEqual(p.update((.05,.5), rect, now + .8)[0], rect[0])
            self.assertEqual(p.update((.95,.5), rect, now + 1)[0], rect[2]-1)
            self.assertEqual(p.update((.5,.05), rect, now + 1.2)[1], rect[1])
            self.assertEqual(p.update((.5,.95), rect, now + 1.4)[1], rect[3]-1)
            now += 2
            p.update(None, rect, now)
            p.update((.4,.4), rect, now + .2)
            self.assertEqual(p.update((.05,.5), rect, now + .4)[0], rect[0])
            self.assertEqual(p.update((.95,.5), rect, now + .6)[0], rect[2]-1)

    def hand(self, x, y=.5):
        return [SimpleNamespace(x=x, y=y) for _ in range(21)]

    def categories(self, name, score=.95):
        return [SimpleNamespace(category_name=name, score=score)]

    def test_track_keeps_right_role_during_wrong_left_predictions(self):
        tracker = HandRoleTracker()
        for i in range(5):
            selected, labels = tracker.update([self.hand(.65)], [self.categories("Right")], i*.04)
        self.assertEqual(labels, ["Right"])
        for i in range(10):
            hand = self.hand(.65 + .002*i)
            selected, labels = tracker.update([hand], [self.categories("Left")], .2 + i*.04)
            self.assertIs(selected["Right"][0], hand)
            self.assertNotIn("Left", selected)
            self.assertEqual(labels, ["Right"])

    def test_two_hand_tracks_ignore_detection_order_and_label_flips(self):
        tracker = HandRoleTracker()
        for i in range(5):
            tracker.update([self.hand(.7),self.hand(.3)],
                           [self.categories("Right"),self.categories("Left")], i*.04)
        physical_left, physical_right = self.hand(.31), self.hand(.69)
        selected, labels = tracker.update([physical_left,physical_right],
                                          [self.categories("Right"),self.categories("Left")], .2)
        self.assertIs(selected["Right"][0], physical_right)
        self.assertIs(selected["Left"][0], physical_left)
        self.assertEqual(labels, ["Left","Right"])

    def test_tracker_does_not_reuse_stale_role_after_long_absence(self):
        tracker = HandRoleTracker()
        for i in range(5):
            tracker.update([self.hand(.6)], [self.categories("Right")], i*.04)
        tracker.update([], [], 1)
        selected, labels = tracker.update([self.hand(.6)], [self.categories("Left")], 1.1)
        self.assertEqual(selected, {})
        self.assertEqual(labels, [None])
        for i in range(1,5):
            selected, labels = tracker.update([self.hand(.6)], [self.categories("Left")], 1.1+i*.04)
        self.assertNotIn("Right",selected)
        self.assertIn("Left",selected)

    def test_ambiguous_hand_association_is_not_sent_to_either_role(self):
        tracker = HandRoleTracker()
        for i in range(5):
            tracker.update([self.hand(.48),self.hand(.52)],
                           [self.categories("Right"),self.categories("Left")], i*.04)
        selected, labels = tracker.update([self.hand(.5)], [self.categories("Left")], .2)
        self.assertEqual(selected, {})
        self.assertEqual(labels, [None])

    def test_overlay_uses_stable_role_even_if_model_label_flips(self):
        frame = np.zeros((480,640,3), np.uint8)
        result = SimpleNamespace(hand_landmarks=[self.hand(.6)],
                                 handedness=[self.categories("Left")])
        with patch("gesture_control.cv2.line") as draw:
            annotate(frame, result, stable_sides=["Right"])
            self.assertEqual(draw.call_args_list[0].args[3], (40,210,255))
        with patch("gesture_control.cv2.line") as draw:
            annotate(frame, result, stable_sides=[None])
            self.assertEqual(draw.call_args_list[0].args[3], (150,150,150))

    def test_brief_loose_pinch_is_detected(self):
        p = PinchState()
        self.open_pinch(p)
        self.assertIsNone(p.update(.32, .2))
        self.assertEqual(p.update(.32, .234), "down")
        self.assertIsNone(p.update(.7, .25))
        self.assertEqual(p.update(.7, .284), "up")

    def test_pinch_calibration_adapts_to_person_and_rejects_no_hand(self):
        c = PinchCalibration(0)
        for i in range(20):
            c.update(.95, 1 + i * .1)
            c.update(.45, 5 + i * .1)
        close, opened = c.update(None, 8.1)
        self.assertTrue(.45 < close < opened < .95)
        with self.assertRaises(ValueError):
            PinchCalibration(0).update(None, 8.1)
        ambiguous = PinchCalibration(0)
        for i in range(10):
            ambiguous.update(.5, 1 + i * .1)
            ambiguous.update(.48, 5 + i * .1)
        with self.assertRaises(ValueError):
            ambiguous.update(None, 8.1)

    def test_drag_gain_and_release_do_not_jump(self):
        rect = (0, 0, 1000, 1000)
        pointers = [DragPointer(1), DragPointer(2)]
        for p in pointers:
            start = p.update((.5, .5), rect, 0)
            self.assertEqual(p.update((.52, .5), rect, .1, "down"), start)
            p.update((.52, .5), rect, .13)
        slow, fast = [p.update((.56, .5), rect, .3) for p in pointers]
        self.assertGreater(fast[0] - start[0], 1.8 * (slow[0] - start[0]))
        p = pointers[1]
        self.assertEqual(p.update((.62, .5), rect, .4, "up"), fast)
        self.assertEqual(p.update((.62, .5), rect, .5), fast)
        p.update(None, rect, .6)
        self.assertEqual(p.update((.2, .5), rect, .9), fast)

    def test_lighting_warning_uses_white_clipping(self):
        self.assertIn("reduce exposure", brightness_hint(np.full((100, 100, 3), 255, np.uint8)))
        self.assertNotIn("reduce exposure", brightness_hint(np.full((100, 100, 3), 100, np.uint8)))

    def test_handedness_correction_routes_physical_right_to_mouse(self):
        physical_right, physical_left = object(), object()
        categories = [[SimpleNamespace(category_name="Left", score=.95)],
                      [SimpleNamespace(category_name="Right", score=.96)]]
        selected = select_hands([physical_right, physical_left], categories, swap=True)
        self.assertIs(selected["Right"][0], physical_right)
        self.assertIs(selected["Left"][0], physical_left)
        self.assertEqual(physical_side("Left", True), "Right")
        self.assertEqual(physical_side("Right", True), "Left")
        unchanged = select_hands([physical_right, physical_left], categories)
        self.assertIs(unchanged["Left"][0], physical_right)

    def open_pinch(self, p, start=0):
        p.update(0.7, start)
        p.update(0.7, start + .16)

    def test_pinch_holds_once_and_hysteresis_prevents_chatter(self):
        p = PinchState()
        self.open_pinch(p)
        self.assertIsNone(p.update(.1, .2))
        self.assertEqual(p.update(.1, .27), "down")
        for moment in (.3, .4, .5):
            self.assertIsNone(p.update(.33, moment))
            self.assertTrue(p.held)
        self.assertIsNone(p.update(.6, .6))
        self.assertEqual(p.update(.6, .67), "up")
        self.assertIsNone(p.update(.6, .8))

    def test_closed_hand_on_start_cannot_press(self):
        p = PinchState()
        for moment in (0, .2, .5, 1):
            self.assertIsNone(p.update(.1, moment))
        self.assertFalse(p.held)

    def test_hand_loss_releases_and_requires_reopening(self):
        p = PinchState()
        self.open_pinch(p)
        p.update(.1, .2)
        p.update(.1, .27)
        self.assertIsNone(p.update(None, .3))
        self.assertEqual(p.update(None, .5), "up")
        self.assertIsNone(p.update(.1, .6))
        self.assertIsNone(p.update(.1, .9))
        self.assertFalse(p.held)

    def test_brief_detection_loss_cancels_pending_press(self):
        p = PinchState()
        self.open_pinch(p)
        p.update(.1, .2)
        p.update(None, .23)
        self.assertIsNone(p.update(.1, .28))
        self.assertEqual(p.update(.1, .35), "down")

    def test_keys_require_neutral_and_do_not_repeat(self):
        k = KeyGestureState()
        k.update("ESC", 0)
        self.assertIsNone(k.update("ESC", 1))
        k.update("neutral", 1.1)
        k.update("neutral", 1.4)
        k.update("E", 1.5)
        self.assertEqual(k.update("E", 2), "E")
        self.assertIsNone(k.update("E", 3))
        k.update("ESC", 3.1)
        self.assertIsNone(k.update("ESC", 4))
        k.update("neutral", 4.1)
        k.update("neutral", 4.4)
        k.update("ESC", 4.5)
        self.assertEqual(k.update("ESC", 5), "ESC")

    def test_lost_key_hand_requires_new_neutral(self):
        k = KeyGestureState()
        k.update("neutral", 0)
        k.update("neutral", .3)
        k.update(None, .4)
        k.update("E", .5)
        self.assertIsNone(k.update("E", 1))

    def test_pointer_maps_inside_client_and_smoothing_uses_elapsed_time(self):
        rect = (100, 200, 1100, 700)
        self.assertEqual(map_to_client((-1, -1), rect), (100, 200))
        self.assertEqual(map_to_client((2, 2), rect), (1099, 699))
        once = smooth_point((0, 0), (1, 1), .1)
        twice = smooth_point(smooth_point((0, 0), (1, 1), .05), (1, 1), .05)
        self.assertAlmostEqual(once[0], twice[0])


class FakeAPI:
    focus = 1
    def GetForegroundWindow(self):
        return self.focus


class FakeProbe:
    def __init__(self):
        self.u = FakeAPI()
        self.target = 1
        self.mouse_held = False
        self.key_held = None
        self.events = []

    def ensure_target(self):
        if self.u.focus != self.target:
            raise InterruptedError("focus lost")

    def mouse(self, flags):
        self.events.append(("mouse", flags))

    def key(self, vk, up=False):
        self.events.append(("key", vk, up))

    def release(self):
        if self.mouse_held:
            self.mouse(4)
            self.mouse_held = False
        if self.key_held is not None:
            self.key(self.key_held, up=True)
            self.key_held = None


class OutputTests(unittest.TestCase):
    def test_brief_click_is_held_for_minimum_duration(self):
        with patch.object(Output, "watch", return_value=None):
            output = Output(self.probe)
        try:
            with patch("gesture_control.client_rect", return_value=(0, 0, 640, 480)):
                output.arm()
            with patch("gesture_control.time.monotonic", return_value=100):
                output.apply(None, "down", None)
            with patch("gesture_control.time.monotonic", return_value=100.02):
                output.apply(None, "up", None)
            self.assertTrue(self.probe.mouse_held)
            output.release_due(100.05)
            self.assertTrue(self.probe.mouse_held)
            output.release_due(100.10)
            self.assertFalse(self.probe.mouse_held)
            self.assertEqual(self.probe.events, [("mouse", 2), ("mouse", 4)])
        finally:
            output.close()

    def setUp(self):
        self.probe = FakeProbe()
        self.output = Output(self.probe)

    def tearDown(self):
        self.output.close()

    def arm(self):
        with patch("gesture_control.client_rect", return_value=(0, 0, 640, 480)):
            self.output.arm()

    def wait_until(self, predicate):
        deadline = time.monotonic() + .5
        while not predicate() and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertTrue(predicate())

    def test_disarmed_output_sends_nothing(self):
        self.output.apply(None, "down", "E")
        self.assertEqual(self.probe.events, [])
        self.assertIsNone(self.output.last_key)

    def test_focus_loss_releases_button_without_main_loop(self):
        self.arm()
        self.output.apply(None, "down", None)
        self.probe.u.focus = 2
        self.wait_until(lambda: not self.output.armed)
        self.assertFalse(self.probe.mouse_held)
        self.assertEqual(self.probe.events, [("mouse", 2), ("mouse", 4)])

    def test_stalled_main_loop_releases_button(self):
        self.arm()
        self.output.apply(None, "down", None)
        with self.output.lock:
            self.output.heartbeat = time.monotonic() - 1
        self.wait_until(lambda: not self.output.armed)
        self.assertFalse(self.probe.mouse_held)

    def test_keyboard_tap_is_released_by_watchdog(self):
        self.arm()
        self.output.apply(None, None, "E")
        self.wait_until(lambda: self.probe.key_held is None)
        self.assertEqual(self.probe.events, [("key", 0x45, False), ("key", 0x45, True)])
        self.assertEqual(self.output.last_key, "E")


if __name__ == "__main__":
    unittest.main()
