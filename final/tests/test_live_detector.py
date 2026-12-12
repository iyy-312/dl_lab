import unittest
from types import SimpleNamespace
from live_detector import match_gesture,click_status,fused_pinch_ratio
from gesture_core import PinchState,FistKeyGestureState


class MatchingTests(unittest.TestCase):
    def test_confident_wide_pinch_cannot_press_and_always_releases(self):
        match={'cls':0,'conf':.99}
        p=PinchState(close=.5,open=.7,preserve_ready_on_loss=True)
        def update(gap,now):return p.update(fused_pinch_ratio(gap,match,p.close,p.open,p.held),now)
        update(1.4,0);update(1.4,.2)
        self.assertTrue(p.ready)
        for now in (.3,.4,.5):self.assertIsNone(update(1.4,now))
        self.assertFalse(p.held)
        update(.1,.6);self.assertEqual(update(.1,.64),'down')
        self.assertIsNone(update(.6,.7)) # Hysteresis: still holding in between thresholds.
        update(1.4,.8);self.assertEqual(update(1.4,.84),'up')
        self.assertFalse(p.held)

    def test_geometry_cannot_press_without_model_and_survives_model_dropout_while_held(self):
        self.assertGreater(fused_pinch_ratio(.1,None,.5,.7,False),.5)
        self.assertGreater(fused_pinch_ratio(.1,{'cls':2},.5,.7,False),.5)
        self.assertEqual(fused_pinch_ratio(.1,None,.5,.7,True),.1)
        self.assertEqual(fused_pinch_ratio(.9,None,.5,.7,True),.9)
        self.assertIsNone(fused_pinch_ratio(None,{'cls':0},.5,.7,True))
    def test_mouse_keeps_unlock_across_idle_detection_gaps_and_repeated_clicks(self):
        p=PinchState(preserve_ready_on_loss=True)
        p.update(1,0);p.update(1,.2)
        p.update(None,.5)
        self.assertTrue(p.ready)
        p.update(0,.6);self.assertEqual(p.update(0,.64),'down')
        p.update(1,.7);self.assertEqual(p.update(1,.74),'up')
        p.update(0,.8);self.assertEqual(p.update(0,.84),'down')

    def test_mouse_loss_during_drag_releases_without_duplicate_press(self):
        p=PinchState(preserve_ready_on_loss=True)
        p.update(1,0);p.update(1,.2);p.update(0,.3);p.update(0,.34)
        self.assertEqual(p.update(None,.6),'up')
        self.assertTrue(p.ready);self.assertTrue(p.release_required)
        self.assertIsNone(p.update(0,.7));self.assertIsNone(p.update(0,.8))
        p.update(1,.9);p.update(1,.94)
        self.assertFalse(p.release_required)
        p.update(0,1);self.assertEqual(p.update(0,1.04),'down')

    def hold_key_pose(self,state,pose,start):
        return [event for dt in (0,.11,.22,.33,.44)
                if (event:=state.update(pose,start+dt)) is not None]

    def test_fist_unlocks_repeated_same_key_for_e_and_esc(self):
        for key in ('E','ESC'):
            with self.subTest(key=key):
                k=FistKeyGestureState()
                self.assertEqual(self.hold_key_pose(k,key,0),[])
                self.assertEqual(self.hold_key_pose(k,'neutral',.5),[])
                self.assertTrue(k.ready)
                self.assertEqual(self.hold_key_pose(k,key,1),[key])
                self.assertEqual(self.hold_key_pose(k,key,1.5),[])
                self.hold_key_pose(k,'neutral',2)
                self.assertEqual(self.hold_key_pose(k,key,2.5),[key])

    def test_switching_e_esc_also_requires_fist(self):
        k=FistKeyGestureState()
        self.hold_key_pose(k,'neutral',0)
        self.assertEqual(self.hold_key_pose(k,'E',.5),['E'])
        self.assertEqual(self.hold_key_pose(k,'ESC',1),[])
        self.assertEqual(self.hold_key_pose(k,'E',1.5),[])
        self.hold_key_pose(k,'neutral',2)
        self.assertEqual(self.hold_key_pose(k,'ESC',2.5),['ESC'])

    def test_other_pose_and_missing_hand_never_unlock_keys(self):
        k=FistKeyGestureState()
        self.hold_key_pose(k,'neutral',0)
        self.assertEqual(self.hold_key_pose(k,'E',.5),['E'])
        self.hold_key_pose(k,'other',1)
        k.update(None,1.5);k.update(None,2)
        self.assertEqual(self.hold_key_pose(k,'E',2.1),[])
        self.assertFalse(k.ready)

    def test_short_fist_and_long_unobserved_interval_do_not_unlock(self):
        k=FistKeyGestureState()
        k.update('neutral',0);k.update('neutral',.1)
        self.assertEqual(self.hold_key_pose(k,'E',.15),[])
        k.update('neutral',.7);k.update(None,1)
        k.update('neutral',1.1)
        self.assertFalse(k.ready)
        k.update('neutral',1.21);k.update('neutral',1.32)
        self.assertTrue(k.ready)

    def test_short_detection_gap_does_not_block_fist_or_duplicate_key(self):
        k=FistKeyGestureState()
        k.update('neutral',0);k.update(None,.1);k.update('neutral',.21)
        self.assertTrue(k.ready)
        self.assertEqual(self.hold_key_pose(k,'E',.3),['E'])
        k.update(None,.8)
        self.assertEqual(self.hold_key_pose(k,'E',.9),[])
        k.reset()
        self.assertFalse(k.ready)
        self.assertEqual(self.hold_key_pose(k,'ESC',1.5),[])
    def test_status_explains_why_geometry_alone_does_not_click(self):
        pinch={'cls':0,'conf':.9}
        self.assertIn('PAUSED',click_status(False,True,pinch,True,False))
        self.assertIn('NO MATCH',click_status(True,True,None,True,False))
        self.assertIn('UNLOCK',click_status(True,True,pinch,False,False))
        self.assertIn('WAIT',click_status(True,True,{'cls':2},True,False))
        self.assertIn('PINCH recognized',click_status(True,True,pinch,True,False))
    def hand(self):
        return [SimpleNamespace(x=.3 if i%2 else .6,y=.3 if i%2 else .6) for i in range(21)]
    def test_matches_by_geometry(self):
        target={'cls':0,'conf':.9,'xyxy':[.28,.28,.62,.62]}
        unrelated={'cls':3,'conf':.99,'xyxy':[.8,.8,.95,.95]}
        self.assertIs(match_gesture(self.hand(),[unrelated,target]),target)
    def test_ambiguous_and_missing_detections_abstain(self):
        b={'cls':0,'conf':.9,'xyxy':[.28,.28,.62,.62]}
        self.assertIsNone(match_gesture(self.hand(),[b,b]))
        self.assertIsNone(match_gesture(self.hand(),[]))
        self.assertIsNone(match_gesture(None,[b]))


if __name__=='__main__':unittest.main()
