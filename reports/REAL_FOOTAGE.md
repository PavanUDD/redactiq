# Real-footage demonstration

The primary experience uses the first 12 seconds of **Ketut Subiyanto's office-meeting video, Pexels 4630106**, featuring four moving participants. The source is resized to 960×540 at 12 fps and muted. This is licensed stock footage, not a customer privacy incident. The participants do not endorse RedactIQ or CaseGuard.

Source: https://www.pexels.com/video/video-of-people-having-an-office-meeting-4630106/
License: https://www.pexels.com/license/ (verified December 15, 2026).

The Pexels License permits use and modification in an application. Do not sell the unaltered footage, imply endorsement, portray the people offensively, or redistribute it as stock media. The source included here is solely a reproducibility asset for this application; third-party media is not covered by the code's MIT license.

## Construction and actual findings

Conservative, manually keyframed head masks supplement genuine detector/tracker masks. Three short regions are deliberately restored from the original: foreground profile (frames 12–19), center-right face (30–35), center-left head turn (51–54). Original pixels are otherwise unmodified beyond resizing, frame sampling and encoding. The verifier receives only the two videos; it does not receive fault labels, mask keyframes, or expected detections.

| Metric | Frame-independent | Temporal verification |
| --- | ---: | ---: |
| Injected exposed region-frames found | 6 / 18 | 14 / 18 |
| Injected region-frames missed | 12 | 4 |
| Injected events with at least one hit | 1 / 3 | 3 / 3 |
| Predictions outside injected regions | 0 | 0 |
| Suggested review windows | 1.300 s | 3.566 s |

The baseline requires a fresh detection on every original frame. Natural head turns cause missed detections. Validated optical flow carries established regions through at most four missed frames. The eight additional flagged region-frames are real optical-flow observations, not fabricated boxes or artificially suppressed detector results. Four frames in the longer profile exposure remain missed after the tracking limit. Enlarged crops show actual decoded pixels at the selected finding and one frame before it.

## Evaluation limits

These intervals were selected after inspecting detector behavior. The demonstration deliberately highlights the mechanism and has selection bias. Fault rectangles are hand-checked geometric regions, not exhaustive face segmentation or a human recognizability judgment. Match IoU is greater than 0.25. All-face privacy recall and precision are unknown. Zero predictions outside the labeled injections does not establish a real-world false-positive rate. Head masking is conservative, not evaluated for utility or production quality.

Only the separate synthetic benchmark has independently specified face rectangles. Both experiments are small diagnostics. Neither proves that unflagged footage can safely be released, or measures human review time saved. Fixed defaults and the Python pipeline are unchanged.

## Reproduce

The paired MP4 files, full frame observations, source asset, labels and model are included. No download is needed to reanalyze:

```powershell
python pipeline.py web/dist/real/original.mp4 web/dist/real/redacted.mp4 --output reports/reproduced_real.json
python scripts/make_real_demo.py
python -m unittest discover -s tests -v
node --test tests/frontend.test.cjs
```

The second command regenerates masks, injections, analysis, metrics and crops; it requires an already installed FFmpeg. To regenerate the resized original from the licensed source:

```powershell
ffmpeg -y -i assets/office-meeting-pexels-4630106.mp4 -t 12 -vf "scale=960:540,fps=12" -an -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart web/dist/real/original.mp4
```

Exact timing varies by machine and system load. `real_evaluation.json` records the measured run, input hashes, configuration, model hash, runtime and hardware. The browser runs interactive review over these precomputed results; it does not perform live inference.
