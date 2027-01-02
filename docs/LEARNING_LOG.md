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

## 2026-12-26 | Structured dataset engineering

### Engineering contributions

- Implemented deterministic dataset preparation.
- Added trial-level quality validation.
- Implemented balanced frame selection.
- Preserved participant, session and trial identifiers.
- Added duplicate and incomplete trial detection.
- Separated anatomical shape and gesture labels.

### Dataset summary

| Property | Value |
|---|---:|
| Participant | P001 |
| Session | S05 |
| Gesture classes | 8 |
| Anatomical shape classes | 7 |
| Hands | 2 |
| Rounds per hand | 2 |
| Accepted trials | 32 |
| Selected frames per trial | 10 |
| Total selected frames | 320 |
| Missing thumb projections | 0 |
| Longest acquisition | 495 ms |

### Engineering decisions

Select ten evenly distributed valid frames from each
accepted trial to reduce unequal weighting caused by
different frame rates.

Preserve trial identifiers so that correlated frames
remain together during machine learning evaluation.

Retain the original 31 anatomical features alongside
two screen-relative thumb direction components.

### Limitations

The dataset contains a single participant under normal
lighting. Consecutive frames remain statistically
dependent.

### Viva revision

- [ ] Deterministic sampling
- [ ] Temporal correlation
- [ ] Dataset balancing
- [ ] Group-aware evaluation
- [ ] Data leakage prevention


## 2026-12-27 | Machine learning and hybrid classification

### Objective

Investigate whether anatomical hand configuration
and camera-relative orientation should be classified
jointly or through separate decision stages.

### Implemented architectures

| Architecture | Representation | Classifier |
|---|---|---|
| A | 31 anatomical features | Logistic Regression |
| B | 33 combined features | Logistic Regression |
| C | 31 anatomical features and orientation rule | Hybrid |

### Experimental protocol

- Participant P001
- Training session S05
- Validation session S06
- Both physical hands
- Normal lighting
- 32 training trials
- 32 validation trials
- 640 selected frames across both sessions
- One median feature vector per trial
- Standardization fitted exclusively on training data

### Baseline classification

| Metric | 31D | 33D |
|---|---:|---:|
| Correct validation trials | 32/32 | 32/32 |
| Accuracy | 100% | 100% |
| Macro-F1 | 1.000 | 1.000 |

### Acquisition investigation

The longest acquisition in S06 was 2140 ms.

Inspection identified 59 handedness mismatches and
6 missing detections before successful acquisition.

The result was consistent with presenting the
unexpected hand during collection.

Acquisition frames were excluded from classification.

### Controlled orientation experiment

Synthetic screen-plane rotations were applied to the
thumb direction components while preserving anatomical
features.

The experiment evaluated rotations from 0 to 360
degrees in five-degree increments, with additional
exact horizontal direction probes.

The 31-dimensional representation produced unchanged
predictions throughout the synthetic rotation sweep.

The 33-dimensional representation responded to
orientation changes but continued assigning gesture
labels to horizontal thumb configurations.

### Hybrid architecture

The anatomical classifier uses seven shape classes.

Thumbs Up and Thumbs Down are merged into a single
Extended Thumb shape during training.

A separate geometric decision resolves thumb direction
using screen-relative components tx and ty.

- Thumbs Up when ty < -abs(tx)
- Thumbs Down when ty > abs(tx)
- Unknown otherwise

The provisional angular acceptance boundary is
45 degrees from the vertical axis.

Class-balanced logistic regression compensates for
the increased number of Extended Thumb examples.

### Architecture comparison

| Experiment | 31D | 33D | Hybrid |
|---|---:|---:|---:|
| Recorded validation | 32/32 | 32/32 | 32/32 |
| Synthetic 180-degree reversal | 0/8 | 8/8 | 8/8 |
| Horizontal right rejection | 0/8 | 0/8 | 8/8 |
| Horizontal left rejection | 0/8 | 0/8 | 8/8 |

Hybrid recorded shape accuracy was 32/32.

No recorded validation gestures were rejected by
the hybrid classifier.

### Engineering decision

Adopt hybrid classification as the provisional primary
architecture.

Retain both logistic regression baselines for future
comparative evaluation.

The hybrid architecture separates anatomical recognition
from gesture-specific orientation requirements.

### Automated validation

- 53 automated tests passed.
- Classification comparison completed.
- Probability rotation curves generated.
- Trial-level predictions exported for analysis.

### Limitations

- Evaluation contains one participant.
- Validation contains only four trials per gesture.
- Synthetic rotations preserve anatomical measurements.
- Physical orientation robustness remains unverified.
- Horizontal rejection is explicitly implemented
  only in the hybrid architecture.
- General unknown gesture rejection remains unresolved.
- Validation results informed architecture selection.
- An independent final test dataset is required.
- Real-time classification remains to be evaluated.

### Next objectives

- Physical orientation validation
- Cross-participant evaluation
- Real-time hybrid inference
- Temporal prediction stabilization
- General unknown gesture rejection

### Viva revision

- [ ] Logistic regression
- [ ] Multiclass softmax probabilities
- [ ] Feature standardization
- [ ] Confusion matrices
- [ ] Precision, recall and macro-F1
- [ ] Decision boundaries
- [ ] Class weighting
- [ ] Shortcut learning
- [ ] Rotation invariance versus sensitivity
- [ ] Hybrid machine learning architectures
- [ ] Open-set recognition
- [ ] Validation versus independent testing

## 2026-12-28 | Real-time hybrid gesture recognition

### Engineering contributions

- Integrated live webcam inference.
- Implemented real-time anatomical feature extraction.
- Integrated the hybrid gesture classifier.
- Added shape probability visualization.
- Implemented a dedicated high-contrast information panel.
- Added frame-level prediction logging.
- Implemented guided physical orientation evaluation.
- Developed geometry failure diagnostics.

### Physical validation

Two guided experiments were conducted using both
hands and three thumb orientations per hand.

| Metric | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Evaluated frames | 350 | 362 |
| Correct frames | 309 | 361 |
| Frame-level correctness | 88.29% | 99.72% |
| Geometry failures | 41 | 0 |

### Failure investigation

The first experiment produced 41 invalid geometry
frames during the right-hand sideways gesture.

All 75 usable sideways frames across both hands
were correctly rejected.

The geometry failure was not reproduced during
the second experiment. Its underlying cause
remains unresolved.

The second experiment produced one unexpected
Unknown prediction during the left-hand thumbs-down
gesture.

The anatomical classifier recognized Extended Thumb
with a probability of 98.12 percent. The geometric
orientation rule classified the direction as sideways.

### Runtime performance

| Component | Run 1 median | Run 2 median |
|---|---:|---:|
| Camera capture | 2.43 ms | 2.56 ms |
| Landmark detection | 14.59 ms | 15.04 ms |
| Features and classification | 1.80 ms | 2.03 ms |
| Capture through prediction | 19.00 ms | 19.95 ms |
| Pipeline P95 | 36.47 ms | 37.78 ms |

### Engineering decisions

- Retain existing geometry validation thresholds.
- Retain the provisional 45-degree orientation rule.
- Preserve Unknown and Unavailable as distinct states.
- Retain raw prediction logging for comparison.
- Investigate temporal stabilization next.

### Limitations

- One participant under controlled conditions.
- Only three physical thumb orientations evaluated.
- Consecutive frames are statistically dependent.
- Physical orientation was instructed without
  independent angular measurement.
- Geometry failures require further investigation.
- General unknown gesture rejection remains incomplete.
- Display rendering latency is excluded from the
  reported capture-through-prediction measurement.

### Automated validation

62 automated tests passed.

### Viva revision

- [ ] Real-time inference pipelines
- [ ] Median and percentile latency
- [ ] Classification confidence
- [ ] Confidence calibration
- [ ] Geometric decision boundaries
- [ ] Temporal prediction stability
- [ ] False acceptance and false rejection
- [ ] Landmark estimation uncertainty
## 2026-12-29 | Temporal stability and continuous transitions

P001 performed eight gestures with both hands using the S05-trained hybrid.
The static run contained 16 holds and 938 frames. Raw and EMA100 matched
every frame. Vote5 matched 96.2% and Hold120 matched 92.2%, including
startup waits in the denominator. No method missed a hold. Gaps of 346 ms
and 283 ms during fists triggered resets. Their cause remains unknown.

### Continuous evaluation

Each hand followed the same nine cues, giving 16 transitions in total.
The onset metric uses the first frame of a correct run lasting at least
150 ms. Cue times include reaction and movement. Paired delays compare
each method with raw on the same transition.

| Method | Median paired delay (ms) | Other pose frames | No label frames | Late changes |
|---|---:|---:|---:|---:|
| Raw | 0 | 41 | 32 | 6 |
| Vote5 | 64.5 | 28 | 53 | 0 |
| EMA100 | 61 | 40 | 32 | 0 |
| Hold120 | 128.5 | 23 | 63 | 0 |

All methods reached all targets. Neither continuous run had a gap above
200 ms. Other poses exclude the previous and target labels. No label
includes Pending, Unknown and Unavailable. Late changes count switches
after 1.2 seconds. Intermediate poses can be genuine hand movements.

### Decision and limitations

Use Vote5 provisionally for the preview. Require three matching labels
among the last five frames. Clear history on Unknown, Unavailable,
hand changes, non-increasing timestamps or gaps above 200 ms.
Preserve raw labels in logs and guided evaluation. Keep communication
activation separate. Repeat with different cue orders and participants
before generalizing. Measure stale labels during transitions next.

### Viva revision

- [ ] Majority voting and exponential decay
- [ ] Latency versus stability
- [ ] Paired comparisons and correlated frames

## 2026-12-30 | Gesture-to-speech communication

### Engineering contributions

- Implemented configurable gesture-to-message mapping.
- Integrated offline Windows SAPI5 speech synthesis.
- Implemented background speech processing.
- Added deliberate message confirmation.
- Implemented duplicate message prevention.
- Added speech enable and disable controls.
- Added message release diagnostics.

### Communication architecture

The recognition pipeline consists of:

1. Webcam capture
2. MediaPipe landmark detection
3. Anatomical feature extraction
4. Hybrid gesture classification
5. Vote5 temporal stabilization
6. Deliberate activation
7. Text and offline speech output

### Confirmation duration experiment

Previously recorded static gesture predictions were
replayed using three confirmation durations.

| Duration | Correct | Wrong | Missed |
|---|---:|---:|---:|
| 400 ms | 16 | 0 | 0 |
| 600 ms | 16 | 0 | 0 |
| 800 ms | 16 | 0 | 0 |

All configurations successfully activated the
intended messages during independent static holds.

### Engineering decisions

- Retain 600 ms confirmation provisionally.
- Require 400 ms of continuous hand absence to rearm.
- Require agreement between raw and stabilized labels.
- Reset confirmation after tracking interruptions.
- Separate speech processing from webcam inference.
- Store customizable messages in JSON.
- Keep speech optional and offline.

### Automated validation

87 tests passed in 2.98 seconds.

Offline speech synthesis was successfully tested
on the development machine.

### Limitations

- Speech integration currently targets Windows.
- Available voices depend on installed system voices.
- Confirmation replay evaluated independent holds.
- Extended accidental activation testing is pending.
- Speech latency has not been quantitatively measured.
- Cross-participant communication testing is pending.

### Viva revision

- [ ] Finite state machines
- [ ] Event-driven programming
- [ ] Background processing
- [ ] Threads versus subprocesses
- [ ] Blocking versus non-blocking operations
- [ ] Debouncing and duplicate prevention
- [ ] JSON configuration
- [ ] Offline speech synthesis

## 2027-01-01 | Desktop application integration

### Engineering contributions

- Developed a CustomTkinter desktop application.
- Integrated the real-time hybrid recognition pipeline.
- Integrated Vote5 temporal stabilization.
- Implemented asynchronous camera processing.
- Added camera start and stop controls.
- Integrated offline speech controls.
- Added editable and persistent gesture phrases.
- Implemented temporary communication history.
- Added a Windows application launcher.

### Interface validation

Physical testing confirmed successful operation of
the desktop interface and communication workflow.

An observed live processing rate of 27 FPS was
recorded during demonstration testing.

### Architecture decisions

- Separate camera processing from the GUI thread.
- Retain only the latest preview frame.
- Preserve confirmed communication events independently.
- Store customized phrases separately from defaults.
- Keep communication history in memory.
- Initialize camera and speech in the disabled state.

### Automated validation

92 automated tests passed in 4.17 seconds.

### Limitations

- Recognition model currently trained on one participant.
- Cross-participant generalization remains unverified.
- Environmental robustness requires controlled testing.
- Minor interface scaling improvements remain possible.

### Engineering decision

Freeze nonessential interface development until
the remaining proposal requirements are satisfied.

### Viva revision

- [ ] Multithreading
- [ ] Producer-consumer architecture
- [ ] Thread-safe queues
- [ ] Event-driven programming
- [ ] Separation of concerns
- [ ] Application state management

## 2027-01-02 | Cross-participant validation

### Objective

Evaluate whether the existing gesture recognition
model generalizes to a previously unseen participant
without retraining.

### Experimental protocol

- Training participant P001
- Training session S05
- Evaluation participant P002
- Evaluation session S01
- Eight predefined gestures
- Both physical hands
- Two repetitions per gesture per hand
- Normal lighting
- Unchanged hybrid classification architecture

### Dataset collection

| Metric | Result |
|---|---:|
| Total attempts | 39 |
| Accepted trials | 32 |
| Retakes | 7 |
| Skipped trials | 0 |
| Acceptance rate | 82.05% |
| Usable frames in accepted trials | 1920 |
| Selected feature rows | 320 |

Retakes were requested due to observed participant
movement and difficulty maintaining instructed poses.
Individual retake causes were not independently verified.

### Recognition results

| Metric | Result |
|---|---:|
| Right-hand accuracy | 16/16 |
| Left-hand accuracy | 16/16 |
| Overall accepted-trial accuracy | 100% |
| Macro F1-score | 1.000 |
| Unknown predictions | 0 |
| Misclassifications | 0 |

All eight gesture classes achieved four correct
predictions from four accepted evaluation trials.

### Findings

The P001-trained classifier successfully recognized
all accepted P002 gesture trials without retraining.

The results provide preliminary evidence of
cross-participant generalization under controlled
recording conditions.

### Limitations

- Only one previously unseen participant.
- Four accepted trials per gesture.
- Evaluation uses median feature vectors.
- Retakes may introduce selection bias.
- Collection includes quality screening.
- Environmental conditions remain limited.
- Continuous cross-participant performance
  has not yet been established.

### Engineering decisions

- Preserve the original P001-only baseline.
- Retain P002 as a development participant.
- Reserve additional participants for independent
  final evaluation.
- Investigate environmental robustness next.

### Automated validation

97 automated tests passed.

### Viva revision

- [ ] Cross-participant generalization
- [ ] Selection bias
- [ ] Confusion matrices
- [ ] Macro F1-score
- [ ] Independent evaluation
- [ ] Inter-participant variability