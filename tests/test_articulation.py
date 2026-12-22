import unittest
from types import SimpleNamespace

import numpy as np

from palmvector.geometry.articulation import (
    calculate_angle,
    extract,
    image_points,
)


class GeometryTests(unittest.TestCase):
    def test_angles(self):
        for end, expected in [((2, 0), 180), ((1, 2), 90), ((0, 0), 0)]:
            self.assertAlmostEqual(calculate_angle((0, 0), (1, 0), end), expected)
        self.assertAlmostEqual(calculate_angle((1, 0, 0), (0, 0, 0), (0, 0, 1)), 90)
        self.assertIsNone(calculate_angle((0, 0), (0, 0), (1, 0)))
        self.assertIsNone(calculate_angle(None, (0, 0), (1, 0)))

    def test_hand_geometry(self):
        # Synthetic open palm with four parallel straight fingers.
        p = [(0, -1), (-1.2, -.5), (-1.5, 0), (-2, .2), (-2.5, .4)]
        for x in [-1, 0, .6, 1]:
            p.extend((x, y) for y in [0, .6, 1, 1.3])
        p = np.asarray(p)
        f = extract(p)
        self.assertIsNotNone(f)

        np.testing.assert_allclose(
            f.pip,
            [180, 180, 180, 180],
            atol=1e-5,
        )
        self.assertAlmostEqual(f.thumb_index_gap, np.linalg.norm(p[4]-p[8])/2)
        for coords in [p*3 + 4, p*[-1, 1], np.column_stack([p, np.zeros(21)])]:
            self.assertTrue(np.allclose(extract(coords).pip, f.pip))
            self.assertAlmostEqual(extract(coords).spread, f.spread)
        for target, source in [(17, 5), (3, 2), (7, 6), (9, 0)]:
            bad = p.copy()
            bad[target] = bad[source]
            self.assertIsNone(extract(bad))

    def test_projection(self):
        p = [SimpleNamespace(x=.5, y=.25, z=-.1)]
        self.assertEqual(image_points(p, 640, 480), [(320, 120)])
        self.assertEqual(image_points(p, 640, 480, True), [(320, 120, -64)])

    def test_invalid(self):
        for data in [None, [], [[1]], np.zeros((21, 3)), np.full((21, 2), np.nan),
                     np.arange(42).reshape(21, 2)]:
            self.assertIsNone(extract(data))

    def test_articulation_structure(self):
        p = [(0, -1), (-1.2, -.5), (-1.5, 0), (-2, .2), (-2.5, .4)]
        for x in [-1, 0, .6, 1]:
            p.extend((x, y) for y in [0, .6, 1, 1.3])

        features = extract(np.asarray(p))
        articulation = features.articulation

        self.assertIsNotNone(articulation)
        self.assertEqual(len(articulation.finger_base), 4)
        self.assertEqual(len(articulation.pip), 4)
        self.assertEqual(len(articulation.dip), 4)

        values = (
            *articulation.finger_base,
            *articulation.pip,
            *articulation.dip,
            articulation.thumb_mcp,
            articulation.thumb_ip,
        )
        self.assertTrue(all(np.isfinite(v) for v in values))
        self.assertTrue(all(0 <= v <= 180 for v in values))

    def test_finger_flexion(self):
        def landmarks(extended):
            points = [(0, -1), (-1.6, -.5), (-1.4, -.2), (-1, 0), (-.4, .3)]
            for x, straight in zip([-1, 0, .6, 1], extended):
                points.extend([(x, 0), (x, .6)])
                if straight:
                    points.extend([(x, 1), (x, 1.3)])
                else:
                    points.extend([(x+.3, .6), (x+.3, .3)])
            return np.asarray(points)

        open_hand = extract(landmarks([1, 1, 1, 1])).articulation
        fist = extract(landmarks([0, 0, 0, 0])).articulation

        self.assertEqual(open_hand.finger_base, fist.finger_base)
        self.assertNotEqual(open_hand.pip, fist.pip)
        self.assertNotEqual(open_hand.dip, fist.dip)

    def test_finger_orientation(self):
        def landmarks(angles):
            points = [(0,-1),(-1.2,-.5),(-1.5,0),(-2,.2),(-2.5,.4)]
            for x, angle in zip([-1,0,.6,1], angles):
                origin = np.array([x,0.0])
                theta = np.radians(angle)
                direction = np.array([-np.sin(theta), np.cos(theta)])
                for length in [0,.6,1,1.3]:
                    points.append(tuple(origin + direction * length))
            return np.asarray(points)

        parallel = extract(landmarks([0, 0, 0, 0])).articulation
        outward = extract(landmarks([-20, -7, 7, 20])).articulation

        self.assertNotEqual(parallel.finger_base, outward.finger_base)
        self.assertTrue(np.allclose(parallel.pip, outward.pip))
        self.assertTrue(np.allclose(parallel.dip, outward.dip))

    def test_thumb_articulation(self):
        p = np.asarray([
            (0, -1), (-1.2, -.5), (-1.5, 0), (-2, .2), (-2.5, .4)
        ] + [
            (x, y)
            for x in [-1, 0, .6, 1]
            for y in [0, .6, 1, 1.3]
        ], dtype=float)

        baseline = extract(p).articulation

        changed_mcp = p.copy()
        changed_mcp[1] = (-.5, -.8)
        mcp_result = extract(changed_mcp).articulation

        changed_ip = p.copy()
        changed_ip[4] = (-2.0, .8)
        ip_result = extract(changed_ip).articulation

        self.assertNotAlmostEqual(baseline.thumb_mcp, mcp_result.thumb_mcp)
        self.assertNotAlmostEqual(baseline.thumb_ip, ip_result.thumb_ip)

    def test_articulation_2d_3d_consistency(self):
        p = np.asarray([
            (0, -1), (-1.2, -.5), (-1.5, 0), (-2, .2), (-2.5, .4)
        ] + [
            (x, y)
            for x in [-1, 0, .6, 1]
            for y in [0, .6, 1, 1.3]
        ], dtype=float)

        two_d = extract(p).articulation
        three_d = extract(np.column_stack([p, np.zeros(21)])).articulation

        self.assertTrue(np.allclose(two_d.finger_base, three_d.finger_base))
        self.assertTrue(np.allclose(two_d.pip, three_d.pip))
        self.assertTrue(np.allclose(two_d.dip, three_d.dip))
        self.assertAlmostEqual(two_d.thumb_mcp, three_d.thumb_mcp)
        self.assertAlmostEqual(two_d.thumb_ip, three_d.thumb_ip)


if __name__ == "__main__":
    unittest.main()