"""
Enterprise tests for production identity geometry primitives.

AI PROMPT USED:
Create production-grade pytest coverage for the Store Intelligence identity
geometry layer. Tests must protect against incorrect visitor counting, unsafe
line-crossing decisions, duplicate detection merging errors, polygon mistakes,
trajectory instability, and group-collapse risks.
"""

from __future__ import annotations

import math

import pytest

from pipeline.identity.geometry import (
    BoundingBox,
    LineCrossingDirection,
    LineSegment,
    Point,
    Polygon,
    TrajectoryPoint,
    average_confidence,
    average_point,
    bbox_from_raw,
    bbox_from_xywh,
    bottom_center_distance,
    boxes_are_near_duplicates,
    centroid_distance,
    crossed_line,
    crossing_direction,
    displacement,
    is_stable_trajectory,
    movement_straightness,
    non_max_suppression,
    points_from_raw,
    trajectory_distance,
)


def test_point_distance_and_tuple_are_deterministic() -> None:
    p1 = Point(0, 0)
    p2 = Point(3, 4)

    assert p1.distance_to(p2) == pytest.approx(5.0)
    assert p2.as_tuple() == (3, 4)


def test_bounding_box_normalization_dimensions_area_and_points() -> None:
    box = BoundingBox(20, 30, 10, 5).normalized()

    assert box.x1 == 10
    assert box.y1 == 5
    assert box.x2 == 20
    assert box.y2 == 30
    assert box.width == 10
    assert box.height == 25
    assert box.area == 250
    assert box.centroid == Point(15, 17.5)
    assert box.bottom_center == Point(15, 30)


def test_bounding_box_expand_and_clamp() -> None:
    box = BoundingBox(10, 10, 30, 30)
    expanded = box.expand(0.5)
    clamped = expanded.clamp(35, 35)

    assert expanded.width == pytest.approx(30)
    assert expanded.height == pytest.approx(30)
    assert clamped.x1 >= 0
    assert clamped.y1 >= 0
    assert clamped.x2 <= 35
    assert clamped.y2 <= 35


def test_bounding_box_rejects_negative_expand_ratio() -> None:
    with pytest.raises(ValueError):
        BoundingBox(0, 0, 10, 10).expand(-0.1)


def test_iou_intersection_union_and_containment() -> None:
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(5, 5, 15, 15)

    assert a.intersection_area(b) == 25
    assert a.union_area(b) == 175
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.containment_ratio(b) == pytest.approx(0.25)


def test_non_overlapping_boxes_have_zero_iou() -> None:
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(20, 20, 30, 30)

    assert not a.intersects(b)
    assert a.intersection_area(b) == 0
    assert a.iou(b) == 0


def test_person_box_sanity_checks() -> None:
    valid = BoundingBox(10, 10, 40, 100)
    tiny = BoundingBox(10, 10, 11, 11)
    too_wide = BoundingBox(0, 0, 100, 10)

    assert valid.is_reasonable_person_box(min_area=100)
    assert not tiny.is_reasonable_person_box(min_area=100)
    assert not too_wide.is_reasonable_person_box(min_area=100, max_aspect_ratio=2.5)


def test_line_segment_side_and_distance() -> None:
    line = LineSegment(Point(0, 0), Point(10, 0))

    assert line.length == pytest.approx(10)
    assert line.side(Point(5, 5)) > 0
    assert line.side(Point(5, -5)) < 0
    assert line.distance_to_point(Point(5, 4)) == pytest.approx(4)


def test_degenerate_line_distance_is_point_distance() -> None:
    line = LineSegment(Point(2, 2), Point(2, 2))

    assert line.is_degenerate()
    assert line.distance_to_point(Point(5, 6)) == pytest.approx(5)


def test_crossing_direction_forward_backward_none_touching_and_ambiguous() -> None:
    line = LineSegment(Point(0, 0), Point(10, 0))

    assert crossing_direction(line, Point(5, -5), Point(5, 5)) == LineCrossingDirection.FORWARD
    assert crossing_direction(line, Point(5, 5), Point(5, -5)) == LineCrossingDirection.BACKWARD
    assert crossing_direction(line, Point(1, 5), Point(9, 5)) == LineCrossingDirection.NONE
    assert crossing_direction(line, Point(5, 0), Point(5, 5)) == LineCrossingDirection.TOUCHING
    assert crossing_direction(LineSegment(Point(1, 1), Point(1, 1)), Point(0, 0), Point(2, 2)) == LineCrossingDirection.AMBIGUOUS


def test_crossed_line_uses_clear_crossing_over_touching() -> None:
    line = LineSegment(Point(0, 0), Point(10, 0))
    trajectory = [
        TrajectoryPoint(1, 0.0, Point(5, -3)),
        TrajectoryPoint(2, 0.1, Point(5, -1)),
        TrajectoryPoint(3, 0.2, Point(5, 3)),
    ]

    assert crossed_line(line, trajectory) == LineCrossingDirection.FORWARD


def test_crossed_line_returns_none_for_short_trajectory() -> None:
    line = LineSegment(Point(0, 0), Point(10, 0))
    assert crossed_line(line, [TrajectoryPoint(1, 0.0, Point(1, 1))]) == LineCrossingDirection.NONE


def test_polygon_contains_inside_outside_and_boundary() -> None:
    polygon = Polygon((Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)))

    assert polygon.area == pytest.approx(100)
    assert polygon.contains_point(Point(5, 5))
    assert not polygon.contains_point(Point(15, 5))
    assert polygon.contains_point(Point(0, 5), include_boundary=True)
    assert polygon.point_on_boundary(Point(0, 5))


def test_polygon_rejects_less_than_three_vertices() -> None:
    with pytest.raises(ValueError):
        Polygon((Point(0, 0), Point(1, 1)))


def test_trajectory_metrics_and_stability() -> None:
    trajectory = [
        TrajectoryPoint(1, 0.0, Point(0, 0), confidence=0.9),
        TrajectoryPoint(2, 0.1, Point(3, 4), confidence=0.8),
        TrajectoryPoint(3, 0.2, Point(6, 8), confidence=0.7),
    ]

    assert trajectory_distance(trajectory) == pytest.approx(10)
    assert displacement(trajectory) == pytest.approx(10)
    assert movement_straightness(trajectory) == pytest.approx(1)
    assert average_confidence(trajectory) == pytest.approx(0.8)
    assert is_stable_trajectory(
        trajectory,
        min_points=3,
        min_total_distance=5,
        min_average_confidence=0.7,
        max_frame_gap=2,
    )


def test_unstable_trajectory_rejected_for_low_confidence_large_gap_and_low_motion() -> None:
    low_conf = [
        TrajectoryPoint(1, 0.0, Point(0, 0), confidence=0.1),
        TrajectoryPoint(2, 0.1, Point(1, 1), confidence=0.2),
        TrajectoryPoint(3, 0.2, Point(2, 2), confidence=0.3),
    ]
    large_gap = [
        TrajectoryPoint(1, 0.0, Point(0, 0), confidence=0.9),
        TrajectoryPoint(10, 0.1, Point(10, 0), confidence=0.9),
        TrajectoryPoint(20, 0.2, Point(20, 0), confidence=0.9),
    ]
    no_motion = [
        TrajectoryPoint(1, 0.0, Point(0, 0), confidence=0.9),
        TrajectoryPoint(2, 0.1, Point(0.1, 0.1), confidence=0.9),
        TrajectoryPoint(3, 0.2, Point(0.2, 0.2), confidence=0.9),
    ]

    assert not is_stable_trajectory(low_conf, min_points=3, min_average_confidence=0.7)
    assert not is_stable_trajectory(large_gap, min_points=3, max_frame_gap=5)
    assert not is_stable_trajectory(no_motion, min_points=3, min_total_distance=10)


def test_centroid_and_bottom_center_distance() -> None:
    a = BoundingBox(0, 0, 10, 20)
    b = BoundingBox(10, 0, 20, 20)

    assert centroid_distance(a, b) == pytest.approx(10)
    assert bottom_center_distance(a, b) == pytest.approx(10)


def test_near_duplicate_boxes_conservative_for_groups() -> None:
    same = BoundingBox(0, 0, 20, 40)
    overlapping = BoundingBox(1, 1, 21, 41)
    distinct_group_member = BoundingBox(30, 0, 50, 40)

    assert boxes_are_near_duplicates(same, overlapping)
    assert not boxes_are_near_duplicates(same, distinct_group_member)


def test_non_max_suppression_keeps_high_score_and_distinct_group_members() -> None:
    boxes = [
        BoundingBox(0, 0, 20, 40),
        BoundingBox(1, 1, 21, 41),
        BoundingBox(35, 0, 55, 40),
    ]
    scores = [0.8, 0.95, 0.7]

    keep = non_max_suppression(boxes, scores, iou_threshold=0.6)

    assert 1 in keep  # higher score duplicate kept
    assert 2 in keep  # distinct group member preserved
    assert 0 not in keep


def test_raw_conversion_helpers() -> None:
    points = points_from_raw([[0, 1], [2, 3]])
    box_xywh = bbox_from_xywh(1, 2, 3, 4)
    box_raw = bbox_from_raw([5, 6, 7, 8])

    assert points == (Point(0.0, 1.0), Point(2.0, 3.0))
    assert box_xywh == BoundingBox(1, 2, 4, 6)
    assert box_raw == BoundingBox(5, 6, 7, 8)


def test_raw_conversion_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        points_from_raw([[1, 2, 3]])
    with pytest.raises(ValueError):
        bbox_from_raw([1, 2, 3])


def test_average_point_rejects_empty_sequence() -> None:
    with pytest.raises(ValueError):
        average_point([])


def test_average_point_returns_mean_coordinates() -> None:
    assert average_point([Point(0, 0), Point(2, 4)]) == Point(1, 2)


def test_movement_straightness_zero_for_no_motion() -> None:
    trajectory = [
        TrajectoryPoint(1, 0.0, Point(1, 1)),
        TrajectoryPoint(2, 0.1, Point(1, 1)),
    ]
    assert movement_straightness(trajectory) == 0


def test_tiny_invalid_bbox_has_zero_safe_aspect_ratio() -> None:
    box = BoundingBox(1, 1, 1, 1)
    assert box.area == 0
    assert box.aspect_ratio() == 0
    assert box.iou(box) == 0


def test_polygon_bbox_covers_all_vertices() -> None:
    polygon = Polygon((Point(5, 2), Point(10, 8), Point(1, 9), Point(0, 3)))
    bbox = polygon.bbox

    assert bbox.x1 == 0
    assert bbox.y1 == 2
    assert bbox.x2 == 10
    assert bbox.y2 == 9


def test_line_crossing_requires_min_motion_distance() -> None:
    line = LineSegment(Point(0, 0), Point(10, 0))
    assert crossing_direction(line, Point(5, -0.1), Point(5, 0.1), min_motion_distance=10) == LineCrossingDirection.NONE


def test_geometry_math_has_no_nan_for_valid_inputs() -> None:
    box = BoundingBox(0, 0, 10, 20)
    polygon = Polygon((Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)))

    values = [
        box.area,
        box.aspect_ratio(),
        polygon.area,
        LineSegment(Point(0, 0), Point(10, 0)).length,
    ]

    assert all(not math.isnan(value) for value in values)
