# Experiment 11 — Controlled thumb rotation

A right-hand thumbs-up clip was replayed twice with fresh detector instances.
The second pass rotated each frame 180 degrees without interpolation.
Measurements use the same frame indices across both passes, the current detector
settings and a five-pixel minimum projected thumb length. A separate control
rotates the original world landmarks directly to isolate the geometry calculation.

- Original usable 150/150. Exclusions {}
- Rotated usable 150/150. Exclusions {}
- Matched usable frames 150/150.
- Expected up-to-down Y signs in 150/150 pairs (100.0%).
- Mean screen Y changed from -0.9472 to 0.9473.
- Mean direction reversal error ||original + rotated|| = 0.00140 (ideal 0).
- Exact landmark rotation control across all 31 features within absolute tolerance 1e-5: True.
- Finger direction components, mean absolute change after re-detection: 0.00457.
- Compactness, mean absolute change after re-detection: 0.00276.
- Joint and thumb angles (degrees), mean absolute change after re-detection: 0.34136.
- Distances (palm widths), mean absolute change after re-detection: 0.01357.

One recording tests sensitivity to image rotation. It cannot establish
classification accuracy, generalization or performance on physical thumbs-down gestures.
