# P003 cross-participant error analysis

The P001 S05 hybrid baseline classified 26 of 32 accepted P003 S01
holds correctly under normal lighting (81.25%, macro F1 0.767).
It classified all four fists as thumbs up and both left-hand four-finger
holds as open palms. Right-hand accuracy was 14/16 and left-hand accuracy
was 12/16. P002 had 32/32 correct, giving 58/64 across two development
participants. These results describe accepted holds only.

Each table entry is the mean of four trial medians, pooling both hands.

| Measure | P001 fist | P001 up | P003 fist | P003 up |
| --- | ---: | ---: | ---: | ---: |
| Thumb IP angle (degrees) | 109.723 | 165.151 | 163.436 | 167.442 |
| Thumb direction (degrees) | 42.270 | 93.223 | 63.452 | 64.964 |
| Thumb to index gap (palm widths) | 0.441 | 1.606 | 0.720 | 1.820 |

P003's four-finger minus open-palm mean thumb-to-index gap was
-0.132 palm widths, compared with +0.288 for P001. Inspect individual
holds before attributing a left-hand error to a pooled difference.
Finger proportions, gesture execution and landmark estimation are possible
explanations. These features do not directly measure finger lengths.

Run `python -m scripts.explain_thumb_errors` from the project root.
For shape errors, the script decomposes the predicted minus intended
shape score into standardized feature contributions and an intercept.
Positive values favor the predicted shape. The extended-thumb class
includes both up and down examples. Screen direction is resolved separately.
The contributions describe the classifier's calculation, not physical causes.
Keep generated reports local. Reserve new participants for final testing.
