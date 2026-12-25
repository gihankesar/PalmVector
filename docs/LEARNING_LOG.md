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

## December 24, 2026 — Handedness, detection and gesture direction

- Reflecting the left hand's local Z direction reduced the mean cross-hand angle gap from 22.94° to 7.58° for the first open-palm pair, 27.57° to 9.99° for the repeat and 151.26° to 13.03° for the fist pair. These are descriptive results from one participant.
- Two open-palm recordings were initially labelled as fists. Exclude them from training until their metadata is corrected. Future collection should include a pose preview and an accept or retake option.
- A 12-setting sweep used 450 unique frames across three clips. All settings detected every open-palm frame and produced zero detections on the no-hand clip. With presence and tracking set to 0.5, reducing detection confidence from 0.4 to 0.2 moved the first fist detection from 981 to 861 ms into the clip and increased coverage from 121 to 124 of 150 frames. Validate 0.2 on new clips before selecting a final setting.
- For the right-hand thumb clips, mean screen Y was −0.947 for up and +0.831 for down. The middle finger's mean compactness also differed (0.306 vs 0.785). A classifier could learn grip differences instead of direction.
- Compare a seven-shape classifier with a separate thumb direction decision against a single eight-class model using 33 features. Keep sideways or unreliable thumb directions unassigned. No classifier accuracy claim yet.
- Vocabulary: Open Palm, Fist, Point, V Sign, Four Fingers, Thumbs Up, Thumbs Down and OK Sign. Plan customizable communication messages.
- Next: guided collection with separate fields for gesture, hand, participant, trial and lighting. Keep related frames together during evaluation.

Viva topics: selective rotation invariance, shortcut learning, initial acquisition versus tracking, and paired experiments.

## 2026-12-25 | Guided dataset collection and separability

### Engineering contributions

- Implemented guided gesture collection.
- Added participant, session and trial identification.
- Implemented acceptance, retake and skip functionality.
- Developed acquisition-aware recording.
- Added minimum sample quality requirements.
- Implemented automated gesture separability analysis.

### Pilot dataset

- Participant: P001
- Session: S04
- Hand: Right
- Lighting: Normal
- Accepted trials: 8
- Usable frames: 346
- Excluded acquisition frames: 22
- Excluded retakes: 1

### Experimental results

All 28 gesture pairs were compared using the central
90 percent ranges of 31 anatomical features.

Thumbs Up and Thumbs Down exhibited the lowest
anatomical feature separation, with only 6 of 31
features having non-overlapping central ranges.

In the previous experiment, the same gesture pair
showed separation in 24 of 31 features.

This variability highlights the risk of learning
incidental posture differences.

Camera-relative thumb direction produced the expected
vertical sign in all 85 accepted thumb frames.

### Architecture decision

Investigate a hierarchical recognition architecture
using seven anatomical shape classes and a separate
orientation decision for extended-thumb gestures.

Retain a 33-dimensional classifier as an experimental
comparison.

### Limitations

The pilot contains one accepted trial per gesture
from one participant. Classification accuracy and
generalization have not yet been established.

### Viva revision

- [ ] Gesture separability
- [ ] Percentile distributions
- [ ] Shortcut learning
- [ ] Selection bias
- [ ] Class imbalance
- [ ] Data leakage
- [ ] Hierarchical classification
- [ ] Selective rotation invariance