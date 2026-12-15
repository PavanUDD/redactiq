# Failure analysis

## Observed

1. The independent baseline missed six of twelve exposed small-face frames in the injected test. Flow continuity recovered those six. Both methods found all seven injected events, so the demonstrated gain is frame coverage, not event discovery.
2. On unmodified YuNet-generated masks, temporal verification still missed one of nineteen geometrically exposed face-frames. The same-detector baseline found only one. This exposes correlated detector errors: checking a model with itself provides limited independence.
3. The temporal queue's padded windows cover 8.683 seconds versus 8.433 seconds for the baseline. Better coverage costs additional attention. No timed user study was conducted, and no percentage of labor savings is justified.
4. Zero false flagged predictions were observed on this fixture. The test is too small and homogeneous to estimate a reliable production false-positive rate. Multiple moving subjects are copies of the same portrait, not different identities.
5. The occlusion, blur, dark and scripted interruption cases remained detectable at the selected settings. Those scenario names do not imply a severe stress limit was reached. The observed temporal gain came from the small-face case.

## Known limits of the implemented method

- A face never detected cannot start a track. Occlusion or loss longer than four frames terminates the bridge. Faces beyond the image boundaries, profile poses and dense crossings are not evaluated comprehensively.
- Optical flow can drift to an occluder or background; it only tracks translation in this implementation. Greedy association can swap IDs in crowds.
- A large changed-pixel fraction does not establish irreversible or sufficient masking. Weak blur, altered colors and incorrect alignment may falsely appear covered. Completely black frames do not mean all other privacy channels were handled.
- Only interior regions are checked. Exposure around mask edges can be missed. No segmentation, OCR, license-plate model, audio/transcript inspection, or metadata analysis is implemented.
- Pair metadata and background agreement checks catch gross mismatch, not every one-frame offset. Constant frame rate and matching source timestamps are input preconditions; variable-rate/edited pairs need an explicit alignment stage before use.
- Synthetic injection ground truth is geometrically specified, independent of model detections. The separate detector-error experiment uses a geometric pixel-change proxy and is not independently human labeled.
- One source identity provides no evidence about demographic fairness or real bodycam distribution. No held-out set, confidence intervals over independent recordings, calibrated risk probabilities, or production compliance validation exists.
- All runtime numbers are single-run observations, not a controlled multi-machine speed comparison. Detector work is shared by the baseline and temporal analysis, so do not claim a speed advantage of one method from this run.

The correct output is **potential exposure requiring review**, never “safe to release.”
