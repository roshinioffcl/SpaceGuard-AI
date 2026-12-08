# SpaceGuard AI — P-1 Detection Research

## Objective

Develop and evaluate a spacecraft telemetry anomaly-detection pipeline using NASA SMAP/MSL telemetry, beginning with channel P-1.

## Dataset

- Channel: P-1
- Spacecraft: SMAP
- Training observations: 2,872
- Test observations: 8,505
- Features: 25
- Window size: 30
- Validation split: chronological 80/20
- Anomaly intervals:
  - 2149–2349
  - 4536–4844
  - 3539–3779

Label intervals were treated as inclusive for evaluation. Their endpoint convention has not been independently verified.

## Implemented models and detection

1. LSTM next-step telemetry prediction.
2. Prediction-error-based anomaly detection.
3. Feature-wise statistical signal analysis.
4. Validation-based threshold calibration.
5. Normalized mean-change and standard-deviation-change scoring.
6. Dominant-feature and contributing-feature analysis.
7. Anomaly event grouping and metadata generation.

## P-1 baseline metrics

- Precision: 24.03%
- Recall: 25.43%
- F1 score: 24.71%
- Detected observations: 795
- Detected events: 56
- Events overlapping NASA annotations: 11
- Events outside annotated intervals: 45
- All three annotated intervals contained at least one detection.

Events outside annotated intervals cannot automatically be classified as false positives because annotations may be incomplete.

## Feature investigations

### Feature 0

Continuous telemetry behaviour differed between labelled and unmatched events. Larger statistical changes did not consistently correspond to labelled anomalies.

### Feature 6

Binary activation rates were similar across labelled and unmatched observations. Short-term activation changes frequently contributed to detections.

### Feature 21

Sparse binary activation patterns also appeared in both labelled and unmatched detections. Aggregate activation statistics did not provide reliable separation.

### Combined feature analysis

The combined investigation showed differences in mean telemetry behaviour and binary activation changes, but no reliable separation between the two event categories.

These findings are descriptive and do not establish physical causes.

## Current limitations

- P-1 only; broad multi-channel generalisation remains under evaluation.
- Point-level F1 is still low.
- Unmatched detections may include genuine unannotated anomalies.
- NASA annotation endpoint conventions have not been independently verified.
- Binary and continuous features may require different treatment.
- No production-readiness claim is made.

## Baseline decision

Freeze the current P-1 statistical detection pipeline as an experimental baseline.

Do not tune thresholds against the P-1 test labels. Use validation telemetry for calibration and reserve test labels for evaluation.

## Next development milestone

Begin FastAPI backend development:

1. Create the backend application structure.
2. Implement a health-check endpoint.
3. Implement telemetry upload and validation.
4. Integrate the existing detection pipeline.
5. Return anomaly scores, alerts and event metadata through REST APIs.
