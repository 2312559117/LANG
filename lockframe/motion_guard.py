"""Identity-aware ordinary tracking. All coordinates are on the analysis image."""
from __future__ import annotations

import cv2
import numpy as np

from .reference_tracking import mstp_v2_crop, mstp_v2_features

REVISION = "guard-v1"


def _center(box):
    return box[:2] + .5 * box[2:]


def _inner(image):
    h, w = image.shape
    y, x = int(.32 * h), int(.32 * w)
    if min(h, w) < 24:
        y, x = h // 5, w // 5
    return image[y:h-y, x:w-x]


def _sample(image, box, shape):
    patch = mstp_v2_crop(image, box)
    if patch.shape != shape:
        patch = cv2.resize(patch, shape[::-1], interpolation=cv2.INTER_LINEAR)
    return patch


def _ncc(a, b):
    if min(cv2.meanStdDev(a)[1][0, 0], cv2.meanStdDev(b)[1][0, 0]) < 2:
        return -1.
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def _features(image, box):
    # Give low contrast subjects their own detection threshold. Strong corners
    # on the surrounding road or grille must not crowd them out.
    # Detection is local. Keep the filter neighbourhood at the mask boundary.
    x, y = np.maximum(0, np.floor(box[:2]).astype(int) - 6)
    right, bottom = np.ceil(box[:2] + box[2:]).astype(int) + 6
    offset = np.array([x, y], dtype=np.float32)
    box = box.copy()
    box[:2] -= offset
    image = image[y:bottom, x:right]
    core = np.r_[box[:2] + box[2:] * .27, box[2:] * .46]
    center = mstp_v2_features(image, core, max_corners=52)
    all_points = mstp_v2_features(image, box, max_corners=92)
    if center is None:
        return None if all_points is None else all_points + offset
    if all_points is None:
        return center + offset
    outside = np.max(np.abs((all_points[:, 0] - _center(box)) / box[2:]), axis=1) > .24
    return np.concatenate((center, all_points[outside])) + offset


def _correspondences(before, image, points, box):
    if points is None or len(points) < 3:
        return None
    win = int(np.clip(round(min(box[2:]) * .14), 11, 21)) | 1
    opts = dict(winSize=(win, win), maxLevel=3, criteria=(3, 30, .01))
    new, ok, _ = cv2.calcOpticalFlowPyrLK(before, image, points, None, **opts)
    if new is None or ok is None:
        return None
    back, valid, _ = cv2.calcOpticalFlowPyrLK(image, before, new, None, **opts)
    if back is None or valid is None:
        return None
    passed = ((ok.ravel() != 0) & (valid.ravel() != 0)
              & (np.linalg.norm(back - points, axis=2).ravel() < 1.5)
              & np.isfinite(new[:, 0]).all(axis=1))
    center = np.max(np.abs((points[:, 0] - _center(box)) / box[2:]), axis=1) <= .24
    return points[:, 0], new[:, 0], passed, center


def _fit(data, mask, box):
    src, dst, valid, _ = data
    keep = valid & mask
    if keep.sum() < 3:
        return None
    a, b = src[keep], dst[keep]
    matrix, inliers = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=1.6, maxIters=300, confidence=.99)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None
    ok = inliers.ravel() != 0
    n = int(ok.sum())
    if n < 3:
        return None
    coverage = np.ptp(a[ok], axis=0) / box[2:]
    fraction = n / int(mask.sum())
    scale = float(np.linalg.norm(matrix[:, 0]))
    center = matrix[:, :2] @ _center(box) + matrix[:, 2]
    if n < 6 or min(coverage) < .13 or fraction < .55 or not .85 < scale < 1.16:
        center = _center(box) + np.median((b-a)[ok], axis=0)
        scale = 1.
    if abs(scale - 1.) < .002:
        scale = 1.
    size = box[2:] * scale
    return np.r_[center - .5 * size, size], fraction, n


def _inside(box, image, base):
    return (np.isfinite(box).all() and min(box[2:]) >= min(6, min(base))
            and np.all(box[:2] >= 0) and np.all(box[:2]+box[2:] <= image.shape[::-1])
            and np.all(box[2:] >= base * .35) and np.all(box[2:] <= base * 3.5))


class MotionGuard:
    """Keep the original crop, a recent verified crop and an older trusted view."""
    def __init__(self, tracker):
        tracker._motion_points = _features(tracker._motion_previous, tracker._motion_box)
        self.history = tracker._motion_reference.copy()
        self.stable = 0
        self.conflict = False
        self.coherent = False
        self.cooldown = 0

    def _measure(self, tracker, image, box, previous):
        seed = tracker._motion_reference
        patch = _sample(image, box, seed.shape)
        center = _inner(patch)
        refs = (seed, tracker._motion_adaptive, self.history)
        center_scores = [_ncc(center, _inner(ref)) for ref in refs]
        whole_scores = [_ncc(patch, ref) for ref in refs]
        if previous is not None:
            adjacent = _ncc(center, _inner(previous))
            whole = _ncc(patch, previous)
        else:
            adjacent = whole = -1.
        textured = cv2.meanStdDev(_inner(seed))[1][0, 0] >= 3.
        if not textured:
            center_scores = whole_scores
            adjacent = whole
        # Avoid letting a static surround outvote a small moving target.
        return patch, center_scores[0], max(center_scores), max(whole_scores), adjacent, whole

    def _search(self, tracker, image, prediction, *, gap, fixed=False):
        """Find a unique competing position near a measurement, never extrapolate."""
        seed = tracker._motion_reference
        center = _center(prediction)
        if gap:
            shift = tracker.velocity * tracker._motion_scale * min(3, tracker.missing + 1)
            center += np.clip(shift, -prediction[2:] * .65, prediction[2:] * .65)
        extent = np.clip(prediction[2:] * (.85 if gap else .25), 7, 100 if gap else 38)
        candidates = []
        seen = set()
        references = (seed,) if fixed else (seed, tracker._motion_adaptive, self.history)
        for ref in references:
            token = ref.tobytes()
            if token in seen:
                continue
            seen.add(token)
            tile = _inner(ref)
            if min(tile.shape) < 8 or cv2.meanStdDev(tile)[1][0, 0] < 3.:
                tile = ref
            if cv2.meanStdDev(tile)[1][0, 0] < 2.:
                continue
            for scale in ((1., .92, 1.08, .8, 1.2) if gap else (1., .96, 1.04)):
                size = prediction[2:] * scale
                tw, th = np.maximum(6, np.rint(size * np.array(tile.shape[::-1]) / seed.shape[::-1])).astype(int)
                left, top = np.maximum(0, np.floor(center - extent - [tw/2, th/2])).astype(int)
                right, bottom = np.minimum(image.shape[::-1], np.ceil(center + extent + [tw/2, th/2])).astype(int)
                if right-left < tw or bottom-top < th:
                    continue
                template = cv2.resize(tile, (tw, th))
                if cv2.meanStdDev(template)[1][0, 0] < 2.:
                    continue
                scores = cv2.matchTemplate(image[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED)
                for _ in range(2):
                    _, score, _, (px, py) = cv2.minMaxLoc(scores)
                    if score < .50:
                        break
                    # Recover sub-pixel peak coordinates when the peak is interior.
                    delta = np.zeros(2)
                    for dim, line, pos in ((0,scores[py],px),(1,scores[:,px],py)):
                        if 0 < pos < len(line)-1:
                            a, b, c = map(float, line[pos-1:pos+2])
                            if 2*b-a-c > 1e-5:
                                delta[dim] = .5 * (c-a) / (2*b-a-c)
                    xy = np.array([left+px+(tw-1)/2, top+py+(th-1)/2]) + delta
                    proposal = np.r_[xy - size/2, size]
                    if _inside(proposal, image, tracker._motion_base_size):
                        candidates.append((score, proposal))
                    radius = max(3, min(tw, th)//5)
                    scores[max(0,py-radius):py+radius+1,max(0,px-radius):px+radius+1] = -1.
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        best, box = candidates[0]
        if best < (.68 if gap else .58):
            return None
        for score, other in candidates[1:]:
            if best - score >= .065:
                break
            if np.linalg.norm((_center(box)-_center(other)) / box[2:]) > .20:
                return None
        return box

    def step(self, tracker, image):
        box = tracker._motion_box
        base = tracker._motion_base_size
        self.conflict = False
        self.coherent = False
        choices = []
        previous = None
        if not tracker.missing:
            previous = _sample(tracker._motion_previous, box, tracker._motion_reference.shape)
            data = _correspondences(tracker._motion_previous, image, tracker._motion_points, box)
            if data is not None:
                for mask in (data[3], ~data[3]):
                    fit = _fit(data, mask, box)
                    if fit is None:
                        continue
                    candidate, fraction, count = fit
                    if not _inside(candidate, image, base):
                        continue
                    evidence = self._measure(tracker, image, candidate, previous)
                    _, _, identity, whole, adjacent, _ = evidence
                    score = .52*identity + .28*adjacent + .10*whole + .10*fraction
                    choices.append((score, candidate, fraction, count, evidence))
        choices.sort(key=lambda item: item[0], reverse=True)
        gap = not choices
        if choices:
            _, proposal, fraction, count, evidence = choices[0]
            if len(choices) == 2:
                disagreement = np.linalg.norm(_center(proposal) - _center(choices[1][1]))
                self.conflict = disagreement > max(1.5, .035*min(box[2:])) and evidence[2] < .65
        else:
            proposal, fraction, count, evidence = box, 0., 0, None
        # Sub-pixel LK errors can accumulate despite an excellent inlier ratio.
        # Re-align to a unique seed match before updating the learned templates.
        if choices and not self.conflict and tracker.age % 4 == 0 and evidence[1] < .91:
            found = self._search(tracker, image, proposal, gap=False, fixed=True)
            if found is not None:
                seen = self._measure(tracker, image, found, previous)
                if seen[1] > max(.65, evidence[1] + .035) and seen[3] >= evidence[3] - .10:
                    proposal = proposal + (found - proposal) * .4
                    evidence = self._measure(tracker, image, proposal, previous)
        recovered = False
        if gap or evidence[2] < .68 or self.conflict:
            found = self._search(tracker, image, proposal, gap=gap)
            if found is not None:
                measured = self._measure(tracker, image, found, previous)
                if (measured[2] >= (.66 if gap else .57)
                        and (gap or measured[2] > evidence[2] + .09)):
                    proposal, evidence = found, measured
                    self.conflict = False
                    recovered = True

        if evidence is not None:
            patch, initial, identity, whole, adjacent, all_adjacent = evidence
            consistent = count >= 5 and fraction >= .5 and adjacent >= .63
            uncertain = identity < .32 and whole < .38
            # Coherent flow on a static surround can keep a wrong centre
            # looking stable across adjacent frames even after identity fades.
            self.conflict |= identity < .30 and whole >= .45
            # A gap needs an independently measured, unambiguous appearance.
            # A strong outer fit alone must never validate a missing target.
            accepted = ((recovered and identity >= .57)
                        or (not gap and ((identity >= .46 and adjacent >= .28)
                            or (consistent and (whole >= .28 or all_adjacent >= .68))
                            or (identity >= .34 and whole >= .52 and all_adjacent >= .48))))
            if uncertain and not consistent:
                accepted = False
        else:
            accepted = False
        if not accepted:
            self.stable = 0
            self.cooldown = 4
            self.conflict = False
            tracker.quality_rejections += 1
            return box.copy(), None, 0., "held"

        self.cooldown = max(0, self.cooldown - 1)
        if recovered:
            self.cooldown = 4
        if self.conflict or self.cooldown or initial < .48 or identity < .72 or fraction < .65:
            self.stable = 0
        else:
            self.stable += 1
        if self.stable >= 5 and tracker.age % 10 == 0:
            if tracker.adaptation_updates % 3 == 0:
                self.history = tracker._motion_adaptive.copy()
            tracker._motion_adaptive = patch.copy()
            tracker.adaptation_updates += 1
        # Independent adjacent motion evidence can explain a gradual change
        # of viewpoint. Keep the raw appearance confidence for review/export.
        self.coherent = bool(not recovered and not self.conflict and count >= 5
                             and fraction >= .8 and identity >= .45
                             and adjacent >= .90 and all_adjacent >= .90)
        confidence = np.clip(.56*identity + .22*max(adjacent, 0.) + .22*fraction, 0., 1.)
        if recovered:
            confidence = min(.95, identity)
        if self.conflict:
            confidence = min(.58, confidence)
        points = _features(image, proposal)
        return proposal, points, float(confidence), "reacquired" if recovered else "tracked"
