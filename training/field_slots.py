"""Fixed 3v3 field-space slot tracker (pure Python, stdlib only).

FRC is always 3 red + 3 blue. Tengen currently runs ByteTrack, which tracks an *unknown* number of
boxes and then tries to merge the fragments back together with appearance/alliance memory. This layer
does the opposite, the way Team 2102's Parallax does it: track exactly **6 slots on the field** and
never let the count drift.

Each slot is a point on the field with a constant-velocity guess. Every frame, each alliance's up-to-
three detections are matched to that alliance's three slots by lowest total distance (brute-forced
over the few permutations). A matched slot updates; an unmatched slot **coasts** -- it keeps gliding
on its last velocity and waits -- so a robot that crosses another or ducks behind the hub keeps its
identity instead of spawning a new track. An occluded slot coasts far longer and is never handed to a
new detection, so a robot popping out of a blind spot rejoins its own slot.

Coordinates are field feet (the frame the heat map and strategy layer already use). Detections with no
field position are ignored here; the image-space tracker still covers those. This is an add-on in
front of / beside ByteTrack, not a replacement for its boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import permutations

ALLIANCES = ("blue", "red")

#: Base association gate: a detection farther than this (feet) from a slot's predicted spot can't be
#: that slot. Robots are ~3 ft and move a few ft between frames at 5 Hz.
GATE_FT = 4.0
#: The gate widens by this * GATE_FT for each consecutive miss (a coasting slot is less certain),
#: capped at GATE_WIDEN_MAX * GATE_FT.
GATE_WIDEN_PER_MISS = 0.5
GATE_WIDEN_MAX = 4.0
#: How long a slot may coast. In the open a robot is briefly hidden; occluded (lost behind a robot or
#: structure) it may be gone much longer. Seconds, converted to misses by the frame rate.
OPEN_COAST_S = 1.5
OCCLUDED_COAST_S = 18.0
#: A slot is "occluded" (eligible for the long coast, and frozen from reseeding) once it has missed
#: this long -- i.e. it didn't just blink, it actually went somewhere we can't see.
OCCLUDED_AFTER_S = 1.0
#: New velocity is blended in rather than trusted whole, to smooth homography jitter.
VELOCITY_BLEND = 0.5


@dataclass
class Slot:
    alliance: str
    index: int                        # 0..2 within the alliance; slot_id is f"{alliance}{index}"
    x: float | None = None            # current estimate (predicted each frame, snapped on a match)
    y: float | None = None
    vx: float = 0.0
    vy: float = 0.0
    mx: float | None = None           # position at the last match (the velocity anchor)
    my: float | None = None
    mt: float | None = None           # time of the last match
    misses: int = 0                   # consecutive frames without a matched detection
    seen: bool = False

    @property
    def slot_id(self) -> str:
        return f"{self.alliance}{self.index}"

    @property
    def active(self) -> bool:
        return self.seen and self.x is not None


@dataclass
class Detection:
    x: float
    y: float
    alliance: str                     # "red" or "blue" -- this layer needs the colour to pick the trio
    conf: float = 1.0


@dataclass
class FieldSlotTracker:
    gate_ft: float = GATE_FT
    open_coast_s: float = OPEN_COAST_S
    occluded_coast_s: float = OCCLUDED_COAST_S
    occluded_after_s: float = OCCLUDED_AFTER_S
    fps: float = 5.0                  # track rate, used to turn the second-budgets into miss counts
    slots: dict[str, list[Slot]] = field(init=False)
    _last_t: float | None = field(init=False, default=None)
    #: After each update(), {input detection index: slot_id} for the detections that landed in a slot.
    last_assignment: dict[int, str] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.slots = {a: [Slot(a, i) for i in range(3)] for a in ALLIANCES}

    def _max_coast(self, slot: Slot) -> int:
        budget = self.occluded_coast_s if self._occluded(slot) else self.open_coast_s
        return int(round(budget * self.fps))

    def _occluded(self, slot: Slot) -> bool:
        return slot.misses >= self.occluded_after_s * self.fps

    def _gate(self, slot: Slot) -> float:
        return self.gate_ft * (1.0 + min(GATE_WIDEN_PER_MISS * slot.misses, GATE_WIDEN_MAX))

    def update(self, detections: list[Detection], t: float) -> dict[str, tuple[float, float]]:
        """Advance one frame. Returns {slot_id: (x, y)} for every slot with a current position."""
        frame_dt = (t - self._last_t) if self._last_t is not None else 1.0 / self.fps
        self._last_t = t
        self.last_assignment = {}
        for alliance in ALLIANCES:
            slots = self.slots[alliance]
            for slot in slots:            # constant-velocity propagation by THIS frame's dt
                if slot.active:
                    slot.x += slot.vx * frame_dt
                    slot.y += slot.vy * frame_dt
            indexed = [(gi, d) for gi, d in enumerate(detections) if d.alliance == alliance]
            local = [d for _, d in indexed]
            matched = self._assign(slots, local)
            seeded = self._apply(slots, local, matched, t)
            for local_i, slot_index in {**matched, **seeded}.items():
                self.last_assignment[indexed[local_i][0]] = slots[slot_index].slot_id
        return {s.slot_id: (round(s.x, 2), round(s.y, 2))
                for a in ALLIANCES for s in self.slots[a] if s.active}

    def _assign(self, slots: list[Slot], dets: list[Detection]) -> dict[int, int]:
        """Lowest-total-distance matching of detections to active slots, under each slot's gate.
        Returns {det_index: slot_index}. At most 3 of each, so the injective assignments are few."""
        active = [s for s in slots if s.active]
        if not dets or not active:
            return {}
        best_cost, best = math.inf, {}
        for slot_perm in permutations(active, len(dets)):
            cost, ok = 0.0, True
            for det, slot in zip(dets, slot_perm):
                distance = math.hypot(det.x - slot.x, det.y - slot.y)
                if distance > self._gate(slot):
                    ok = False
                    break
                cost += distance
            if ok and cost < best_cost:
                best_cost = cost
                best = {di: slot.index for di, slot in zip(range(len(dets)), slot_perm)}
        return best

    def _apply(self, slots: list[Slot], dets: list[Detection], matched: dict[int, int],
               t: float) -> dict[int, int]:
        """Correct matched slots, seed free slots with the leftovers, coast the rest. Returns
        {det_index: slot_index} for the detections that SEEDED a slot (matched ones are in `matched`)."""
        for det_index, slot_index in matched.items():
            self._correct(slots[slot_index], dets[det_index], t)
        # Unmatched detections seed a free slot -- but never an occluded one (that robot is simply
        # out of sight, not a new robot), which stops a reappearing robot stealing a fresh identity.
        free = [s for s in slots if not s.active]
        matched_dets = set(matched)
        seeded: dict[int, int] = {}
        for det_index, det in enumerate(dets):
            if det_index not in matched_dets and free:
                slot = free.pop(0)
                self._seed(slot, det, t)
                seeded[det_index] = slot.index
        # Unmatched active slots coast; drop the position only past the budget, keeping the slot id.
        matched_slots = set(matched.values())
        for slot in slots:
            if slot.active and slot.index not in matched_slots:
                slot.misses += 1
                if slot.misses > self._max_coast(slot):
                    slot.x = slot.y = None
                    slot.vx = slot.vy = 0.0
        return seeded

    def _seed(self, slot: Slot, det: Detection, t: float) -> None:
        slot.x, slot.y = det.x, det.y
        slot.mx, slot.my, slot.mt = det.x, det.y, t
        slot.vx = slot.vy = 0.0
        slot.misses = 0
        slot.seen = True

    def _correct(self, slot: Slot, det: Detection, t: float) -> None:
        if slot.x is None:                              # re-acquiring a lost-but-reserved slot id
            self._seed(slot, det, t)
            return
        if slot.mt is not None and t > slot.mt:         # velocity from the actual displacement
            step = t - slot.mt
            slot.vx = VELOCITY_BLEND * (det.x - slot.mx) / step + (1 - VELOCITY_BLEND) * slot.vx
            slot.vy = VELOCITY_BLEND * (det.y - slot.my) / step + (1 - VELOCITY_BLEND) * slot.vy
        slot.x, slot.y = det.x, det.y
        slot.mx, slot.my, slot.mt = det.x, det.y, t
        slot.misses = 0
