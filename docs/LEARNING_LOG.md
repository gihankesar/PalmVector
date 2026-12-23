# PalmVector — Engineering Learning Log

## 2026-12-21 | Project initialization

### Objective

Develop a real-time hand gesture recognition system
using computer vision and supervised machine learning
for accessible communication.

### Engineering decisions

- Adopt a modular Python architecture.
- Separate landmark detection from gesture classification.
- Use geometric feature engineering alongside normalized
  landmark representations.
- Evaluate recognition using unseen samples.
- Maintain an independent virtual environment.

### Mathematical concepts for revision

- [ ] Vector normalization
- [ ] Dot product and scalar projection
- [ ] Cross product
- [ ] Gram-Schmidt orthogonalization
- [ ] Orthonormal coordinate systems
- [ ] Change-of-basis matrices
- [ ] Rotation and scale invariance
- [ ] Angular measurements using atan2

### Machine learning concepts for revision

- [ ] Supervised classification
- [ ] Feature engineering
- [ ] Feature standardization
- [ ] Training, validation and testing
- [ ] Overfitting and generalization
- [ ] Classification performance metrics

## 2026-12-22 | Geometry and rotational robustness

### Completed

- Integrated individual joint articulation measurements.
- Integrated palm-local coordinate transformation.
- Passed 17 automated geometry tests.
- Implemented lossless webcam recording.
- Implemented deterministic input replay.
- Implemented detection threshold evaluation.
- Implemented controlled image rotation experiments.

### Experimental setup

- Two original webcam recordings
- 299 unique frames
- Detection thresholds: 0.3, 0.4, 0.5
- Software rotations: 0, 90, 180, 270 degrees
- Total inference attempts across rotation experiments: 3588

### Results at detection threshold 0.4

| Metric | Upright recording | Sideways recording |
|---|---:|---:|
| Mean RMS movement (px) | 0.639 | 1.823 |
| Mean index PIP SD (degrees) | 0.868 | 2.243 |
| Detection coverage | 100% | 100% |
| Tracking losses | 0 | 0 |

### Findings

The sideways recording exhibited consistently greater
landmark movement and joint-angle variation across all
software rotations.

Software rotation alone did not reproduce the increased
instability observed during physical hand rotation.

The experiment suggests that original recording conditions
contribute substantially to the observed instability.

### Limitations

- Only two original recordings were evaluated.
- Physical hand movement was not independently measured.
- Mean image brightness differed between recordings.
- Software rotation also changes background orientation.
- Consecutive video frames are statistically dependent.

### Engineering decisions

- Retain detection confidence at 0.4 provisionally.
- Defer temporal smoothing pending further evaluation.
- Continue anatomical feature engineering.

### Viva revision

- [ ] Root mean square displacement
- [ ] Standard deviation
- [ ] Experimental control variables
- [ ] Rotational invariance
- [ ] Detection versus tracking
- [ ] Median and percentile latency
- [ ] Statistical independence

## 2026-12-23 | Anatomical Feature Engineering

### Implemented

- Palm-relative finger elevation
- Lateral deviation
- Finger compactness
- Handedness normalization
- Normalized proximal finger direction vectors
- 31-dimensional anatomical feature representation

### Design decision

The initial 27-dimensional representation used elevation
and lateral angles.

The ML representation was revised to 31 dimensions using
unit direction vectors to avoid angular wraparound and
undefined lateral angles near perpendicular orientations.

The original angular measurements remain available for
experimental analysis and interpretation.

### Automated validation

- 30 automated tests passed.
- 299 recorded frames evaluated.
- 299 valid anatomical feature vectors.
- Zero invalid geometry results.
- Zero handedness mismatches.
- Feature schema: anatomical31-v1.

### Limitations

Validation currently covers two right-hand open-palm
recordings. Additional gestures, physical left-hand
samples and independent participants remain to be tested.

### Viva revision

- [ ] Unit vector normalization
- [ ] Angular wraparound
- [ ] Geometric singularities
- [ ] Finger compactness using chord-to-path ratio
- [ ] Handedness normalization
- [ ] Feature dimensionality reduction
- [ ] Feature engineering versus raw coordinates