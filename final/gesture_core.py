"""Input-independent interaction logic. No camera or desktop access."""
from dataclasses import dataclass
from itertools import product
import math


def physical_side(model_side, swap=False):
    """Apply the same user calibration to labels and control routing."""
    if model_side not in ("Left", "Right"):
        return None
    return ({"Left": "Right", "Right": "Left"}[model_side]
            if swap else model_side)


def select_hands(landmarks, handedness, swap=False):
    selected = {}
    for hand, sides in zip(landmarks, handedness):
        if not sides or sides[0].score < 0.7:
            continue
        side = physical_side(sides[0].category_name, swap)
        if side and (side not in selected or sides[0].score > selected[side][1]):
            selected[side] = (hand, sides[0].score)
    return selected


class HandRoleTracker:
    """Latch handedness after confirmation; match later frames by palm motion.

    Conflicting per-frame handedness never changes an established track's role.
    Ambiguous associations are withheld rather than routed to the wrong input.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = []
        self.swap = None

    def update(self, landmarks, handedness, now, swap=False):
        if self.swap is not None and swap != self.swap:
            self.reset()
        self.swap = swap
        self.tracks = [t for t in self.tracks if now - t["seen"] <= .65]
        observations = []
        for hand, categories in zip(landmarks, handedness):
            anchors = (0, 5, 9, 13, 17)
            center = tuple(sum(getattr(hand[i], axis) for i in anchors) / 5 for axis in ("x", "y"))
            side = physical_side(categories[0].category_name, swap) if categories else None
            score = categories[0].score if categories else 0
            observations.append((hand, center, side, score))
        # There are at most two hands: enumerate all one-to-one associations.
        choices = [None, *range(len(self.tracks))]
        assignments = []
        for assignment in product(choices, repeat=len(observations)):
            used = [v for v in assignment if v is not None]
            if len(used) != len(set(used)):
                continue
            cost, valid = 0.0, True
            for observation, index in zip(observations, assignment):
                if index is None:
                    continue
                track = self.tracks[index]
                dt = now - track["seen"]
                predicted = tuple(p + v * min(dt, .2) for p, v in zip(track["center"], track["velocity"]))
                distance = math.dist(observation[1], predicted)
                if distance > min(.25, .10 + .9 * dt):
                    valid = False
                    break
                cost += distance
            if valid:
                assignments.append((-len(used), cost, assignment))
        assignments.sort(key=lambda value: value[:2])
        best = assignments[0] if assignments else (0, 0, ())
        ambiguous = set()
        for alternative in assignments[1:]:
            if alternative[0] != best[0] or alternative[1] - best[1] >= .025:
                continue
            ambiguous.update(i for i, (a, b) in enumerate(zip(best[2], alternative[2])) if a != b)
        selected, labels = {}, [None] * len(observations)
        for i, ((hand, center, side, score), index) in enumerate(zip(observations, best[2])):
            if i in ambiguous:
                continue
            if index is None:
                track = {"center": center, "velocity": (0, 0), "seen": now,
                         "started": now, "votes": [], "side": None}
                self.tracks.append(track)
            else:
                track = self.tracks[index]
                dt = max(now - track["seen"], .001)
                velocity = tuple((b - a) / dt for a, b in zip(track["center"], center))
                track["velocity"] = tuple(.5 * a + .5 * b for a, b in zip(track["velocity"], velocity))
                track["center"], track["seen"] = center, now
            if track["side"] is None:
                if side and score >= .7:
                    track["votes"].append((side, score))
                    track["votes"] = track["votes"][-12:]
                votes = track["votes"]
                totals = {label: sum(s for name, s in votes if name == label) for label in ("Left", "Right")}
                winner = max(totals, key=totals.get)
                occupied = {t["side"] for t in self.tracks if t is not track}
                if (len(votes) >= 3 and now - track["started"] >= .12
                        and totals[winner] >= .8 * max(sum(totals.values()), .001)
                        and winner not in occupied):
                    track["side"] = winner
            if track["side"]:
                labels[i] = track["side"]
                selected[track["side"]] = (hand, score)
        return selected, labels


@dataclass
class PinchState:
    close: float = 0.35
    open: float = 0.55
    confirm: float = 0.025
    loss_timeout: float = 0.18
    held: bool = False
    ready: bool = False
    candidate: float | None = None
    open_since: float | None = None
    last_seen: float | None = None
    preserve_ready_on_loss: bool = False
    release_required: bool = False

    def reset(self):
        self.held = self.ready = False
        self.candidate = self.open_since = self.last_seen = None
        self.release_required = False

    def update(self, ratio, now):
        if ratio is None:
            if self.last_seen is not None and now - self.last_seen >= self.loss_timeout:
                was_held = self.held
                was_ready = self.ready
                self.reset()
                if self.preserve_ready_on_loss:
                    self.ready = was_ready
                    self.release_required = was_held
                return "up" if was_held else None
            self.candidate = self.open_since = None
            return None
        self.last_seen = now
        if self.release_required:
            if ratio >= self.open:
                if self.open_since is None: self.open_since = now
                if now-self.open_since >= self.confirm:
                    self.release_required=False
                    self.open_since=None
            else:
                self.open_since=None
            return None
        if not self.ready:
            if ratio >= self.open:
                if self.open_since is None:
                    self.open_since = now
                if now - self.open_since >= 0.15:
                    self.ready = True
            else:
                self.open_since = None
            return None
        transition = ratio >= self.open if self.held else ratio <= self.close
        if transition:
            if self.candidate is None:
                self.candidate = now
            if now - self.candidate >= self.confirm:
                self.held = not self.held
                self.candidate = None
                return "down" if self.held else "up"
        else:
            self.candidate = None
        return None


@dataclass
class KeyGestureState:
    ready: bool = False
    candidate: str | None = None
    since: float = 0

    def reset(self):
        self.ready = False
        self.candidate = None

    def update(self, gesture, now):
        if gesture is None:
            self.reset()
            return None
        if gesture != self.candidate:
            self.candidate, self.since = gesture, now
        if gesture == "neutral" and now - self.since >= 0.25:
            self.ready = True
        if self.ready and gesture in ("E", "ESC") and now - self.since >= 0.45:
            self.ready = False
            return gesture
        return None


@dataclass
class FistKeyGestureState:
    """A stable fist grants one key event; detection gaps never grant another."""
    candidate: str | None = None
    since: float = 0
    last_seen: float | None = None
    ready: bool = False
    unlock_confirm: float = .2
    confirm: float = .3
    gap_timeout: float = .25

    def reset(self):
        self.candidate=self.last_seen=None
        self.since=0
        self.ready=False

    def update(self,gesture,now):
        if gesture is None:
            if self.last_seen is not None and now-self.last_seen>self.gap_timeout:
                self.candidate=None
            return None
        if self.last_seen is not None and now-self.last_seen>self.gap_timeout:
            self.candidate=None
        self.last_seen=now
        if gesture!=self.candidate:
            self.candidate,self.since=gesture,now
        if gesture=='neutral' and now-self.since>=self.unlock_confirm:
            self.ready=True
        if gesture in ('E','ESC') and self.ready and now-self.since>=self.confirm:
            self.ready=False
            return gesture
        return None


def hand_features(points, width, height):
    """Return palm cursor, palm-normalized pinch, and a baseline key gesture."""
    p = [(v.x * width, v.y * height) for v in points]
    distance = lambda a, b: math.dist(p[a], p[b])
    palm_width = max(distance(5, 17), 1.0)
    ratio = distance(4, 8) / palm_width
    anchors = (0, 5, 9, 13, 17)
    cursor = (sum(points[i].x for i in anchors) / 5,
              sum(points[i].y for i in anchors) / 5)
    extended = [distance(tip, 0) > 1.12 * distance(pip, 0)
                for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    gesture = "E" if extended == [True, True, False, False] else (
        "ESC" if all(extended) else "neutral" if not any(extended) else "other")
    return cursor, ratio, gesture


def mouse_hand_hint(points, ratio, pinch):
    """Explain current observed input state; do not alter recognition thresholds."""
    if points is None or ratio is None:
        return "Mouse hand missing / pending - keep hand visible"
    if any(not .025 <= getattr(points[i], axis) <= .975
           for i in (0, 4, 5, 8, 17) for axis in ("x", "y")):
        return "HAND NEAR CAMERA EDGE - keep thumb/index inside frame"
    if not pinch.ready:
        return "UNLOCK: separate thumb/index briefly before clicking"
    if pinch.held:
        return "HOLDING - separate thumb/index to release"
    if ratio <= pinch.close:
        return "PINCH seen - confirming press"
    return "READY - bring thumb/index closer to click"


def smooth_point(previous, current, dt, tau=0.07):
    if previous is None:
        return current
    alpha = 1 - math.exp(-max(dt, 0.001) / tau)
    return tuple(a + alpha * (b - a) for a, b in zip(previous, current))


def map_to_client(point, rect, margin=0.15):
    left, top, right, bottom = rect
    def scale(v):
        return max(0, min(1, (v - margin) / (1 - 2 * margin)))
    return (round(left + scale(point[0]) * max(0, right - left - 1)),
            round(top + scale(point[1]) * max(0, bottom - top - 1)))


class DragPointer:
    """Adaptive smoothing and anchored drag; releasing cannot jump the cursor."""
    def __init__(self, gain=2.0, margin=.2):
        self.gain = gain
        self.margin = margin
        self.reset()

    def reset(self):
        self.position = self.filtered = self.previous = None
        self.last_time = None
        self.hover_hand = self.hover_origin = None
        self.drag_hand = self.drag_origin = None
        self.settle_until = 0

    def anchor_hover(self, hand):
        self.hover_hand, self.hover_origin = hand, self.position

    def map_hover(self, hand, rect):
        if self.hover_hand is None:
            return map_to_client(hand, rect, self.margin)
        result = []
        for value, anchor, origin, low, high in zip(hand, self.hover_hand, self.hover_origin,
                                                   rect[:2], (rect[2] - 1, rect[3] - 1)):
            value = max(0, min(1, (value - self.margin) / (1 - 2 * self.margin)))
            anchor = max(.001, min(.999, (anchor - self.margin) / (1 - 2 * self.margin)))
            origin = max(low, min(high, origin))
            if value <= anchor:
                result.append(low + (origin - low) * value / anchor)
            else:
                result.append(origin + (high - origin) * (value - anchor) / (1 - anchor))
        return tuple(result)

    def update(self, hand, rect, now, event=None):
        if hand is None:
            self.filtered = self.previous = None
            if event == "up":
                self.drag_hand = self.drag_origin = None
            return None
        dt = now - self.last_time if self.last_time is not None else 1 / 30
        reacquired = self.previous is None
        speed = math.dist(hand, self.previous) / max(dt, .001) if not reacquired else 0
        tau = max(.012, .065 / (1 + 12 * speed))
        self.filtered = smooth_point(self.filtered, hand, dt, tau)
        self.previous, self.last_time = hand, now
        absolute = map_to_client(self.filtered, rect, self.margin)
        if self.position is None:
            self.position = absolute
        elif reacquired:
            self.anchor_hover(self.filtered)
            if self.drag_hand is not None:
                self.drag_hand, self.drag_origin = hand, self.position
            else:
                self.settle_until = now + .07
        if event == "down":
            # Anchor to the cursor before pinching, not its displaced finger pose.
            self.filtered = hand
            self.drag_hand, self.drag_origin = hand, self.position
            self.settle_until = now + .045
        elif event == "up":
            self.drag_hand = self.drag_origin = None
            self.filtered = hand
            self.anchor_hover(hand)
            self.settle_until = now + .07
        elif now < self.settle_until:
            self.filtered = hand
            if self.drag_hand is not None:
                self.drag_hand, self.drag_origin = hand, self.position
            else:
                self.anchor_hover(hand)
        elif self.drag_hand is not None:
            scale = ((rect[2] - rect[0] - 1) / (1 - 2 * self.margin),
                     (rect[3] - rect[1] - 1) / (1 - 2 * self.margin))
            self.position = tuple(origin + (value - anchor) * size * self.gain
                                  for origin, value, anchor, size in
                                  zip(self.drag_origin, self.filtered, self.drag_hand, scale))
        else:
            self.position = self.map_hover(self.filtered, rect)
        self.position = (max(rect[0], min(rect[2] - 1, self.position[0])),
                         max(rect[1], min(rect[3] - 1, self.position[1])))
        return tuple(round(v) for v in self.position)


class PinchCalibration:
    """Two four-second phases; discard first second to let the pose settle."""
    def __init__(self, now):
        self.started = now
        self.samples = [[], []]
        self.done = False

    def instruction(self, now):
        elapsed = now - self.started
        phase = 0 if elapsed < 4 else 1
        return f"CALIBRATE: {'OPEN thumb/index' if phase == 0 else 'PINCH thumb/index'} {max(0, math.ceil((phase + 1) * 4 - elapsed))}s"

    def update(self, ratio, now):
        if self.done:
            return None
        elapsed = now - self.started
        if elapsed < 8:
            phase = 0 if elapsed < 4 else 1
            if elapsed - phase * 4 >= 1 and ratio is not None and math.isfinite(ratio):
                self.samples[phase].append(ratio)
            return None
        self.done = True
        if any(len(values) < 8 for values in self.samples):
            raise ValueError("Too few hand samples. Improve light and keep the mouse hand visible.")
        opened = sorted(self.samples[0])[int((len(self.samples[0]) - 1) * .25)]
        closed = sorted(self.samples[1])[int((len(self.samples[1]) - 1) * .75)]
        gap = opened - closed
        if gap < .15:
            raise ValueError("Open/pinch poses overlap. Show the two poses clearly and retry.")
        close, release = closed + .25 * gap, closed + .60 * gap
        if not .05 <= close < release <= 2:
            raise ValueError("Calibration values out of range; check hand orientation and light.")
        return close, release
