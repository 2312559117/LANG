"""Local contrast matching for thin, reflective objects with a moving background."""
from __future__ import annotations

import cv2
import numpy as np

AUTO_REVISION = "guard-auto-v2"


def detail_scale(gray, box):
    """Budget motion pixels per selected region as well as per frame."""
    return min(1., 1920. / max(gray.shape), 240. / max(box[2:]))


def prefer_detail(gray, box, shape):
    """Classify once per seed, never from a possibly drifting live template.

    Thin structures have sparse, locally coherent edges in multiple directions.
    Avoid replacing the scale-aware solver on dense textures, blank areas,
    repeated parallel lines and largely clipped selections. Analyse only the
    centre crop at the detail solver's working resolution.
    """
    scale = detail_scale(gray, box)
    size = box[2:] * scale
    extent = max(48, round(max(gray.shape) * scale * .0375))
    side = min(extent, round(min(size)))
    if side < 20 or max(size) > 5 * min(size):
        return False
    if shape != "rectangle":
        side = min(side, round(min(size) * .70))
        if side < 16:
            return False
    center = tuple(box[:2] + box[2:] / 2)
    native = round(side / scale)
    crop = cv2.getRectSubPix(gray, (native, native), center)
    if native != side:
        crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    if np.mean((crop < 22) | (crop > 235)) > .50:
        return False
    dx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, scale=.25)
    dy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, scale=.25)
    magnitude = cv2.magnitude(dx, dy)
    strong = magnitude > max(8., float(np.percentile(magnitude, 92)) / 3)
    if not .07 <= strong.mean() <= .46:
        return False
    # Local structure tensor anisotropy separates fine edges from noise.
    xx, yy, xy = (cv2.blur(a, (5, 5)) for a in (dx*dx, dy*dy, dx*dy))
    coherence = cv2.magnitude(xx - yy, 2 * xy) / (xx + yy + 1.)
    weights = magnitude[strong]
    strip = max(size) >= 2 * min(size)
    if np.average(coherence[strong], weights=weights) < (.78 if strip else .85):
        return False
    # Ignore polarity. Two adjacent bins span 40 degrees, including wrap.
    angles = cv2.phase(dx, dy)[strong] % np.pi
    bins = np.histogram(angles, 9, (0, np.pi), weights=weights)[0]
    concentration = np.max(bins + np.roll(bins, 1)) / weights.sum()
    return bool(concentration < (.78 if strip else .66))


def _contrast(tile):
    # Fine, sharp edges survive changes in illumination and defocused scenery.
    # A noise floor keeps featureless skies from becoming strong matches.
    gray = tile.astype(np.float32)
    high = gray - cv2.GaussianBlur(gray, (0, 0), 2.2)
    energy = cv2.GaussianBlur(np.abs(high), (0, 0), 3.)
    return np.clip(high / (energy + 5.), -3.9, 3.9)


def _encode(patch):
    # Same bounded, pickle-free uint8 snapshot contract as the motion guard.
    return np.rint(128. + 32. * patch).astype(np.uint8)


def _decode(patch):
    return (patch.astype(np.float32) - 128.) / 32.


def _peak(field, template, mask):
    if mask is None:
        scores = cv2.matchTemplate(field, template, cv2.TM_CCOEFF_NORMED)
    else:
        scores = cv2.matchTemplate(field, template, cv2.TM_CCORR_NORMED, mask=mask)
        scores[~np.isfinite(scores) | (scores > 1.001)] = -1.
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    h, w = scores.shape
    if score < .36 or x == 0 or y == 0 or x == w - 1 or y == h - 1:
        return None
    # Reject ambiguous repetitions. Neighbouring samples on one peak do not
    # count as a competitor. Fit its location at sub-pixel resolution.
    delta = np.zeros(2)
    for axis, line, j in ((0, scores[y], x), (1, scores[:, x], y)):
        a, b, c = map(float, line[j-1:j+2])
        if 2*b-a-c > 1e-5:
            delta[axis] = .5 * (c-a) / (2*b-a-c)
    radius = max(3, min(template.shape) // 9)
    scores[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = -1.
    margin = score - cv2.minMaxLoc(scores)[1]
    return np.array([x, y]) + delta - np.array([w-1, h-1]) * .5, score, margin


def _similarity(a, b, mask):
    if mask is not None:
        a, b = a[mask != 0], b[mask != 0]
    power = cv2.norm(a) * cv2.norm(b)
    return float(np.sum(a*b) / power) if power > 1e-6 else 0.


class DetailMotion:
    """Track a selected centre at fixed footprint, with independently checked updates."""

    def __init__(self, tracker):
        box = tracker._motion_box
        w, h = np.rint(box[2:]).astype(int)
        if min(w, h) < 8:
            raise ValueError("细节选区过窄，请扩大一点并包含清晰的交点或转角")
        self.size = (int(w), int(h))
        self.mask = None
        if tracker.reference._shape_masked:
            mask = cv2.resize(tracker.reference.mask, self.size, interpolation=cv2.INTER_NEAREST)
            self.mask = cv2.erode(mask, np.ones((5, 5), np.uint8), borderValue=0)
            if cv2.countNonZero(self.mask) < 20:
                raise ValueError("有效细节区域太小，请扩大选区")
        center = box[:2] + box[2:] / 2
        # A large selection may contain much more moving scenery than metal.
        # Focus on the junction if it has a usable corner. Keep thin strips,
        # polygons and hollow centres without a corner at their full footprint.
        extent = max(48, round(max(tracker._motion_previous.shape) * .0375))
        if min(w, h) > extent and not tracker.reference.polygon:
            core = cv2.getRectSubPix(tracker._motion_previous, (extent, extent), tuple(center))
            corner = cv2.goodFeaturesToTrack(core, 1, .04, 3)
            if corner is not None and cv2.meanStdDev(_contrast(core))[1][0, 0] >= .18:
                if self.mask is not None:
                    x, y = (w-extent)//2, (h-extent)//2
                    self.mask = self.mask[y:y+extent, x:x+extent].copy()
                self.size = (extent, extent)
        patch = self._field(tracker._motion_previous, center, 12)[12:-12, 12:-12]
        if cv2.meanStdDev(patch, mask=self.mask)[1][0, 0] < .10:
            raise ValueError("选区内没有清晰细节，请框选车标交点或字牌转角")
        tracker._motion_points = None
        tracker._motion_reference = _encode(patch)
        tracker._motion_adaptive = tracker._motion_reference.copy()
        self.history = tracker._motion_reference.copy()
        self.stable = self.cooldown = 0
        self.coherent = self.conflict = False

    def _field(self, image, prediction, radius):
        w, h = self.size
        tile = cv2.getRectSubPix(image, (w+2*radius, h+2*radius), tuple(prediction))
        return _contrast(tile)

    def _reject(self, tracker):
        tracker.quality_rejections += 1
        self.stable = 0
        return tracker._motion_box.copy(), None, 0., "held"

    def _correct_center(self, tracker, field, delta):
        # The outside contour changes with perspective. An unambiguous seed
        # match at a junction can remove slow bias, but cannot start a new track.
        w, h = self.size
        tw, th = (int(np.clip(round(side * .5), 8, 26)) for side in (w, h))
        if self.mask is not None:
            x, y = (w-tw)//2, (h-th)//2
            if not self.mask[y:y+th+1, x:x+tw+1].all():
                return delta
        target = cv2.getRectSubPix(_decode(tracker._motion_reference), (tw, th),
                                   ((w-1)*.5, (h-1)*.5))
        if cv2.meanStdDev(target)[1][0, 0] < .12:
            return delta
        half = max(6, round(.10 * min(w, h)))
        around = cv2.getRectSubPix(field, (tw+half*2, th+half*2),
                                   tuple(delta + (np.array(field.shape[::-1])-1)*.5))
        peak = _peak(around, target, None)
        if peak and peak[1] >= .52 and peak[2] >= .115 and np.linalg.norm(peak[0]) < 3.5:
            return delta + peak[0] * .45
        return delta

    def step(self, tracker, image):
        self.coherent = self.conflict = False
        box = tracker._motion_box
        center = box[:2] + box[2:] * .5
        gap = tracker.missing > 0
        # Velocity only positions the search window. It cannot supply a result.
        radius = int(np.clip(.32 * max(self.size), 24, 64))
        if gap:
            radius = min(112, 2 * radius)
        displacement = tracker.velocity * tracker._motion_scale
        prediction = center + np.clip(displacement * min(3, tracker.missing + 1),
                                      -radius, radius)
        prediction = np.clip(prediction, 0., np.asarray(image.shape[::-1]) - 1.)
        field = self._field(image, prediction, radius)
        ref = _decode(tracker._motion_adaptive)
        hit = _peak(field, ref, self.mask)
        if gap:
            original = _peak(field, _decode(tracker._motion_reference), self.mask)
            if original is not None and (hit is None or original[1] > hit[1]):
                hit = original
        if hit is None:
            return self._reject(tracker)
        delta, score, margin = hit
        if not gap:
            delta = self._correct_center(tracker, field, delta)
        xy = prediction + delta
        proposed = np.r_[xy - box[2:] / 2, box[2:]]
        if (np.any(proposed[:2] < 0) or np.any(proposed[:2]+box[2:] > image.shape[::-1])
                or margin < (.10 if gap else .055) or (gap and score < .72)):
            return self._reject(tracker)

        patch = cv2.getRectSubPix(field, self.size, tuple(delta + (np.array(field.shape[::-1])-1)*.5))
        previous = _decode(self.history)
        adjacent = _similarity(previous, patch, self.mask)
        if not gap and (adjacent < .36 or (score < .5 and adjacent < .58)):
            return self._reject(tracker)
        # Keep the original immutable. Only verified, unambiguous observations
        # may update the rolling template. Never learn while missing.
        self.history = _encode(patch)
        self.coherent = bool(not gap and score >= .48 and adjacent >= .69 and margin >= .15)
        self.stable = self.stable + 1 if self.coherent else 0
        if not gap and score >= .44 and adjacent >= .52 and margin >= .10:
            tracker._motion_adaptive = _encode(cv2.addWeighted(ref, .875, patch, .125, 0.))
            tracker.adaptation_updates += 1
        confidence = score if gap else .5 * (score + adjacent)
        return proposed, None, float(np.clip(confidence, 0., 1.)), "reacquired" if gap else "tracked"
