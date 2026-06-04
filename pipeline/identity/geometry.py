"""
Production-grade geometry primitives for Store Intelligence identity tracking.

This module is intentionally dependency-light and does not require shapely,
opencv, numpy, or model-specific objects. It provides deterministic primitives
used by the production identity layer:

- bounding boxes and centroids
- IoU and overlap calculations
- point-in-polygon checks
- line-crossing detection
- trajectory direction estimation
- movement/stability scoring
- duplicate/near-duplicate track geometry helpers

Design goals:
    1. Never count a person merely because motion exists.
    2. Support line-crossing based ENTRY / EXIT decisions.
    3. Support zone membership for dwell and heatmap analytics.
    4. Support group-safe counting by separating nearby but distinct tracks.
    5. Support cross-camera handoff scoring without biometric assumptions.
    6. Keep every decision explainable and auditable.

This file does not perform detection or tracking by itself. It is a foundational
utility module used by:
    - track_lifecycle.py
    - session_registry.py
    - event_builder.py
    - staff_classifier.py
    - quality_gate.py
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import hypot
from statistics import mean
from typing import Iterable, Sequence


EPSILON = 1e-9


class LineCrossingDirection(str, Enum):
    """Direction classification for a point trajectory crossing a line."""

    NONE = "NONE"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    TOUCHING = "TOUCHING"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True, slots=True)
class Point:
    """2D point in image/layout coordinates."""

    x: float
    y: float

    def distance_to(self, other: Point) -> float:
        """Euclidean distance to another point."""
        return hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class Size:
    """Width/height container."""

    width: float
    height: float

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """
    Axis-aligned bounding box.

    Coordinates are expected as:
        x1, y1 = top-left
        x2, y2 = bottom-right

    The constructor does not reorder coordinates automatically because silent
    correction can hide upstream detector bugs. Use `normalized()` when input
    may be unordered.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    def normalized(self) -> BoundingBox:
        """Return a bbox with ordered coordinates."""
        return BoundingBox(
            x1=min(self.x1, self.x2),
            y1=min(self.y1, self.y2),
            x2=max(self.x1, self.x2),
            y2=max(self.y1, self.y2),
        )

    @property
    def width(self) -> float:
        box = self.normalized()
        return max(0.0, box.x2 - box.x1)

    @property
    def height(self) -> float:
        box = self.normalized()
        return max(0.0, box.y2 - box.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> Point:
        box = self.normalized()
        return Point((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)

    @property
    def bottom_center(self) -> Point:
        """
        Bottom-center point.

        For retail floor-plan mapping, bottom-center is often more stable than
        bbox centroid because it approximates where the person's feet touch the
        floor.
        """
        box = self.normalized()
        return Point((box.x1 + box.x2) / 2.0, box.y2)

    @property
    def size(self) -> Size:
        return Size(self.width, self.height)

    def expand(self, ratio: float) -> BoundingBox:
        """
        Expand bbox by ratio around center.

        ratio=0.1 expands by 10% width and 10% height total.
        """
        if ratio < 0:
            raise ValueError("ratio must be >= 0")

        box = self.normalized()
        cx, cy = box.centroid.x, box.centroid.y
        half_w = box.width * (1.0 + ratio) / 2.0
        half_h = box.height * (1.0 + ratio) / 2.0

        return BoundingBox(
            x1=cx - half_w,
            y1=cy - half_h,
            x2=cx + half_w,
            y2=cy + half_h,
        )

    def clamp(self, frame_width: float, frame_height: float) -> BoundingBox:
        """Clamp bbox to frame bounds."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive")

        box = self.normalized()
        return BoundingBox(
            x1=max(0.0, min(frame_width, box.x1)),
            y1=max(0.0, min(frame_height, box.y1)),
            x2=max(0.0, min(frame_width, box.x2)),
            y2=max(0.0, min(frame_height, box.y2)),
        )

    def intersects(self, other: BoundingBox) -> bool:
        """Return True if bboxes have positive-area intersection."""
        a = self.normalized()
        b = other.normalized()

        return not (
            a.x2 <= b.x1
            or a.x1 >= b.x2
            or a.y2 <= b.y1
            or a.y1 >= b.y2
        )

    def intersection_area(self, other: BoundingBox) -> float:
        """Area of intersection between this bbox and another."""
        a = self.normalized()
        b = other.normalized()

        x_left = max(a.x1, b.x1)
        y_top = max(a.y1, b.y1)
        x_right = min(a.x2, b.x2)
        y_bottom = min(a.y2, b.y2)

        if x_right <= x_left or y_bottom <= y_top:
            return 0.0

        return (x_right - x_left) * (y_bottom - y_top)

    def union_area(self, other: BoundingBox) -> float:
        """Area of union between this bbox and another."""
        return self.area + other.area - self.intersection_area(other)

    def iou(self, other: BoundingBox) -> float:
        """Intersection-over-union."""
        union = self.union_area(other)
        if union <= EPSILON:
            return 0.0
        return self.intersection_area(other) / union

    def containment_ratio(self, other: BoundingBox) -> float:
        """
        Ratio of this bbox area contained by another bbox.

        Returns:
            intersection(self, other) / area(self)
        """
        if self.area <= EPSILON:
            return 0.0
        return self.intersection_area(other) / self.area

    def aspect_ratio(self) -> float:
        """width / height. Returns 0 for invalid height."""
        if self.height <= EPSILON:
            return 0.0
        return self.width / self.height

    def is_reasonable_person_box(
        self,
        *,
        min_area: float,
        max_area: float | None = None,
        min_height: float = 8.0,
        min_width: float = 4.0,
        min_aspect_ratio: float = 0.15,
        max_aspect_ratio: float = 2.5,
    ) -> bool:
        """
        Production guard against obvious non-person boxes.

        This does not prove a bbox is a person. It only rejects clearly bad
        candidates before tracker/event logic uses them.
        """
        area = self.area
        if area < min_area:
            return False
        if max_area is not None and area > max_area:
            return False
        if self.height < min_height or self.width < min_width:
            return False

        ratio = self.aspect_ratio()
        if ratio < min_aspect_ratio or ratio > max_aspect_ratio:
            return False

        return True


@dataclass(frozen=True, slots=True)
class LineSegment:
    """
    Directed line segment from p1 to p2.

    Direction matters. The sign of a point relative to this directed line is
    used to infer crossing direction.
    """

    p1: Point
    p2: Point

    @property
    def length(self) -> float:
        return self.p1.distance_to(self.p2)

    def is_degenerate(self) -> bool:
        return self.length <= EPSILON

    def side(self, point: Point) -> float:
        """
        Signed side of point relative to directed line.

        Positive/negative side depends on p1 -> p2 direction.
        """
        return (
            (self.p2.x - self.p1.x) * (point.y - self.p1.y)
            - (self.p2.y - self.p1.y) * (point.x - self.p1.x)
        )

    def distance_to_point(self, point: Point) -> float:
        """Shortest distance from point to this finite segment."""
        if self.is_degenerate():
            return point.distance_to(self.p1)

        vx = self.p2.x - self.p1.x
        vy = self.p2.y - self.p1.y
        wx = point.x - self.p1.x
        wy = point.y - self.p1.y

        segment_len_sq = vx * vx + vy * vy
        t = max(0.0, min(1.0, (wx * vx + wy * vy) / segment_len_sq))

        projection = Point(self.p1.x + t * vx, self.p1.y + t * vy)
        return point.distance_to(projection)


@dataclass(frozen=True, slots=True)
class Polygon:
    """Simple polygon represented by ordered vertices."""

    vertices: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("Polygon requires at least 3 vertices")

    @property
    def bbox(self) -> BoundingBox:
        xs = [p.x for p in self.vertices]
        ys = [p.y for p in self.vertices]
        return BoundingBox(min(xs), min(ys), max(xs), max(ys))

    @property
    def area(self) -> float:
        """Polygon area using shoelace formula."""
        acc = 0.0
        n = len(self.vertices)

        for i in range(n):
            j = (i + 1) % n
            acc += self.vertices[i].x * self.vertices[j].y
            acc -= self.vertices[j].x * self.vertices[i].y

        return abs(acc) / 2.0

    def contains_point(self, point: Point, *, include_boundary: bool = True) -> bool:
        """
        Ray-casting point-in-polygon.

        include_boundary=True treats points on polygon edge as inside.
        """
        if include_boundary and self.point_on_boundary(point):
            return True

        inside = False
        n = len(self.vertices)
        x, y = point.x, point.y

        for i in range(n):
            j = (i - 1) % n
            pi = self.vertices[i]
            pj = self.vertices[j]

            intersects = ((pi.y > y) != (pj.y > y)) and (
                x < (pj.x - pi.x) * (y - pi.y) / ((pj.y - pi.y) + EPSILON) + pi.x
            )
            if intersects:
                inside = not inside

        return inside

    def point_on_boundary(self, point: Point, tolerance: float = 1e-6) -> bool:
        """Return True if point lies on polygon boundary."""
        n = len(self.vertices)
        for i in range(n):
            line = LineSegment(self.vertices[i], self.vertices[(i + 1) % n])
            if line.distance_to_point(point) <= tolerance:
                return True
        return False


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    """A timestamped point for track movement analysis."""

    frame_index: int
    timestamp_seconds: float
    point: Point
    bbox: BoundingBox | None = None
    confidence: float | None = None


def crossing_direction(
    line: LineSegment,
    previous: Point,
    current: Point,
    *,
    side_tolerance: float = 1e-6,
    min_motion_distance: float = 1.0,
) -> LineCrossingDirection:
    """
    Determine whether movement from previous -> current crosses a directed line.

    Returns:
        FORWARD  : side changed from negative to positive
        BACKWARD : side changed from positive to negative
        TOUCHING : one point is on/near line but clear crossing not proven
        NONE     : no crossing
        AMBIGUOUS: degenerate line or insufficient motion
    """
    if line.is_degenerate():
        return LineCrossingDirection.AMBIGUOUS

    if previous.distance_to(current) < min_motion_distance:
        return LineCrossingDirection.NONE

    previous_side = line.side(previous)
    current_side = line.side(current)

    previous_near = abs(previous_side) <= side_tolerance
    current_near = abs(current_side) <= side_tolerance

    if previous_near and current_near:
        return LineCrossingDirection.TOUCHING

    if previous_near or current_near:
        return LineCrossingDirection.TOUCHING

    if previous_side < 0 < current_side:
        return LineCrossingDirection.FORWARD

    if previous_side > 0 > current_side:
        return LineCrossingDirection.BACKWARD

    return LineCrossingDirection.NONE


def crossed_line(
    line: LineSegment,
    trajectory: Sequence[TrajectoryPoint],
    *,
    side_tolerance: float = 1e-6,
    min_motion_distance: float = 1.0,
) -> LineCrossingDirection:
    """
    Determine crossing direction over a trajectory.

    Uses the most recent adjacent pair that has a clear crossing. If only
    touching is observed, returns TOUCHING. If no crossing, returns NONE.
    """
    if len(trajectory) < 2:
        return LineCrossingDirection.NONE

    saw_touching = False

    for previous, current in zip(trajectory[:-1], trajectory[1:]):
        direction = crossing_direction(
            line,
            previous.point,
            current.point,
            side_tolerance=side_tolerance,
            min_motion_distance=min_motion_distance,
        )

        if direction in {
            LineCrossingDirection.FORWARD,
            LineCrossingDirection.BACKWARD,
        }:
            return direction

        if direction == LineCrossingDirection.TOUCHING:
            saw_touching = True

    return LineCrossingDirection.TOUCHING if saw_touching else LineCrossingDirection.NONE


def average_point(points: Sequence[Point]) -> Point:
    """Average of points."""
    if not points:
        raise ValueError("points cannot be empty")

    return Point(
        x=mean(p.x for p in points),
        y=mean(p.y for p in points),
    )


def trajectory_distance(trajectory: Sequence[TrajectoryPoint]) -> float:
    """Total travelled distance across a trajectory."""
    if len(trajectory) < 2:
        return 0.0

    return sum(
        current.point.distance_to(previous.point)
        for previous, current in zip(trajectory[:-1], trajectory[1:])
    )


def displacement(trajectory: Sequence[TrajectoryPoint]) -> float:
    """Distance between first and last trajectory points."""
    if len(trajectory) < 2:
        return 0.0
    return trajectory[0].point.distance_to(trajectory[-1].point)


def movement_straightness(trajectory: Sequence[TrajectoryPoint]) -> float:
    """
    Straightness ratio = displacement / travelled distance.

    Values:
        1.0 => straight path
        near 0 => jitter/stationary/noisy movement
    """
    travelled = trajectory_distance(trajectory)
    if travelled <= EPSILON:
        return 0.0
    return displacement(trajectory) / travelled


def average_confidence(trajectory: Sequence[TrajectoryPoint]) -> float:
    """Average non-null detection confidence."""
    values = [p.confidence for p in trajectory if p.confidence is not None]
    if not values:
        return 0.0
    return float(mean(values))


def is_stable_trajectory(
    trajectory: Sequence[TrajectoryPoint],
    *,
    min_points: int,
    min_total_distance: float = 0.0,
    min_average_confidence: float = 0.0,
    max_frame_gap: int | None = None,
) -> bool:
    """
    Validate trajectory stability before event emission.

    This is one of the key protections against counting motion noise as people.
    """
    if len(trajectory) < min_points:
        return False

    if trajectory_distance(trajectory) < min_total_distance:
        return False

    if average_confidence(trajectory) < min_average_confidence:
        return False

    if max_frame_gap is not None:
        for previous, current in zip(trajectory[:-1], trajectory[1:]):
            if current.frame_index - previous.frame_index > max_frame_gap:
                return False

    return True


def centroid_distance(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Distance between bbox centroids."""
    return box_a.centroid.distance_to(box_b.centroid)


def bottom_center_distance(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Distance between bbox bottom-centers."""
    return box_a.bottom_center.distance_to(box_b.bottom_center)


def boxes_are_near_duplicates(
    box_a: BoundingBox,
    box_b: BoundingBox,
    *,
    iou_threshold: float = 0.7,
    centroid_distance_threshold: float = 12.0,
) -> bool:
    """
    Detect likely duplicate person detections.

    Used to suppress duplicate tracks from detector jitter. This must be
    conservative; two close people in a group should not be collapsed unless
    overlap is high enough.
    """
    if box_a.iou(box_b) >= iou_threshold:
        return True

    if centroid_distance(box_a, box_b) <= centroid_distance_threshold:
        smaller_area = min(box_a.area, box_b.area)
        if smaller_area > EPSILON:
            overlap_ratio = box_a.intersection_area(box_b) / smaller_area
            return overlap_ratio >= 0.85

    return False


def non_max_suppression(
    boxes: Sequence[BoundingBox],
    scores: Sequence[float],
    *,
    iou_threshold: float = 0.6,
) -> list[int]:
    """
    Return indices kept after non-maximum suppression.

    This is intentionally simple and deterministic. It is suitable for
    post-processing detections before track updates.
    """
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")

    order = sorted(range(len(boxes)), key=lambda idx: scores[idx], reverse=True)
    keep: list[int] = []

    while order:
        current = order.pop(0)
        keep.append(current)

        remaining: list[int] = []
        for idx in order:
            if boxes[current].iou(boxes[idx]) <= iou_threshold:
                remaining.append(idx)

        order = remaining

    return keep


def points_from_raw(raw_points: Iterable[Sequence[float]]) -> tuple[Point, ...]:
    """
    Convert raw [[x, y], ...] coordinates to Point tuple.
    """
    points: list[Point] = []

    for raw in raw_points:
        if len(raw) != 2:
            raise ValueError(f"Expected point with 2 values, got {raw}")
        points.append(Point(float(raw[0]), float(raw[1])))

    return tuple(points)


def bbox_from_xywh(x: float, y: float, width: float, height: float) -> BoundingBox:
    """Create bbox from x,y,width,height."""
    return BoundingBox(x, y, x + width, y + height).normalized()


def bbox_from_raw(raw: Sequence[float]) -> BoundingBox:
    """
    Create bbox from raw sequence [x1, y1, x2, y2].
    """
    if len(raw) != 4:
        raise ValueError(f"Expected bbox with 4 values, got {raw}")

    return BoundingBox(
        float(raw[0]),
        float(raw[1]),
        float(raw[2]),
        float(raw[3]),
    ).normalized()
