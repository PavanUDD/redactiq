# RedactIQ — Intelligent Video Privacy Review

A working CPU computer-vision prototype that compares original and redacted video, flags potentially uncovered faces, and prioritizes human review. Independent engineering work for Pavan Devara; no affiliation with CaseGuard and no privacy-compliance certification.

## Primary demonstration: realistic footage

The application opens on a 12-second licensed office meeting with four moving people. Three deliberately injected mask failures make the review problem visible. Enlarged before/original/processed crops show the exact selected exposure; genuine detection and optical-flow overlays remain synchronized to the videos.

The unchanged verifier found **14 of 18 injected exposed region-frames**, compared with **6 of 18** for independent-frame detection. It flagged **3 of 3 events** versus **1 of 3**, with **four region-frames still missed** and **zero predictions outside the labeled injection regions**. The latter is not a general false-positive rate. Fault timing was selected after inspecting the detector, and all-face privacy accuracy is unknown. See [real-footage method, licensing and reproduction](reports/REAL_FOOTAGE.md) and [actual results](reports/real_evaluation.json).

The public static application performs **no live inference** and has no working upload interface. It plays genuine precomputed CPU results, entirely in the visitor's browser. Review notes stay in that browser. The optional local Python service remains in the source for engineering investigation. No server on the developer's laptop is needed for GitHub Pages.

The original synthetic experiment is preserved in the demonstration selector and Engineering evidence tab; its independent geometric labels make it the controlled benchmark. Do not combine its numbers with the selected real-footage example.

## Open the application — no installation

Open **`web/dist/index.html` in Edge or Chrome**. Everything needed for the preloaded demo is included locally: MP4 videos, actual analysis, timeline, frame navigation, reviewer decisions, and JSON exports. It makes no external inference calls. Alternatively, from this directory:

```powershell
python -m http.server 8766 --bind 127.0.0.1 --directory web/dist
```

Open http://127.0.0.1:8766. This is a local URL, not a public share link. The static demo uses genuine **precomputed** CPU results and does not analyze uploaded videos. Browser storage holds reviewer decisions only.

## What works

- Synchronized original/processed H.264 video playback and individual frame navigation.
- Face-box overlays, an interactive risk timeline, and a priority-sorted review queue.
- Review status, notes, filtering, browser-local persistence, and exportable QA JSON.
- Baseline versus temporal results, challenge-level error analysis, hardware and runtime evidence.
- Optional real CPU processing of a user's aligned MP4 pair through the Python CLI or loopback-only API.

## Actual controlled evaluation

The bundled fixture is **288 frames, 24 seconds, eight scenarios, one public-domain NASA portrait**, with seven deliberately injected failure events. No custom training, held-out test set, representative demographic sampling, or generalization claim is made.

| Metric | Independent frames | Temporal continuity |
| --- | ---: | ---: |
| Exposed face-frames found | 31 / 37 | 37 / 37 |
| Exposed face-frame recall | 83.78% | 100% |
| Injected events with at least one hit | 7 / 7 | 7 / 7 |
| False flagged predictions | 0 | 0 |
| Union of suggested review windows | 8.433 s | 8.683 s |

The improvement is **six additional exposed face-frames in the small-face scenario**. It is not an improvement in event recall: both methods found all seven injected events. The temporal method actually proposes slightly more review time than the baseline. Its windows cover 36.18% of clip duration, but this is **not measured labor saved** and does not establish that the remaining footage can safely be skipped.

In a separate experiment with **unmodified detector-generated redactions on the same synthetic footage**, the baseline found 1 of 19 geometrically exposed face-frames and temporal verification found 18 of 19. One was still missed. Ground truth for that experiment uses the manually specified source face rectangle and a pixel-change rule; it is not an independent human privacy adjudication. See [failure analysis](reports/FAILURE_ANALYSIS.md).

Actual runtime, hardware, model hash and configuration are in [evaluation.json](reports/evaluation.json), and displayed in the application. One run is reported; results will vary with load and hardware. The first measured run processed 288 frames in 9.418 seconds (30.58 fps) using two CPU inference threads on a Windows laptop with 15.69 GiB RAM. Subsequent reproduction records may have different timing; the bundled JSON is authoritative.

## Reproduce analysis

The current session used existing Python packages through a new project-local `.venv` with system-site access. It did not change the existing environment or install any packages. For a clean machine, the following **optional** setup downloads Python packages into a new virtual environment; review and authorize that installation yourself before running it:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\evaluate.py
.\.venv\Scripts\python.exe scripts\bundle_demo.py
```

The small model and source portrait are already included. `scripts/fetch_assets.py` is only needed to recover a missing asset and explicitly downloads from the documented sources. Rebuilding fixture videos with `scripts/make_demo.py` additionally requires an existing FFmpeg with an H.264 encoder. It is **not** required to open the demo, analyze existing pairs, or run the tests. No installer is provided or run for FFmpeg.

CLI analysis:

```powershell
.\.venv\Scripts\python.exe pipeline.py original.mp4 redacted.mp4 --output report.json
```

Optional local upload interface:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765 and choose **Analyze a local pair**. MP4 files must have the same dimensions, frame rate and frame count. Limit: 40 MB per file, 1,800 frames, 1920 pixels per side. Use constant-frame-rate inputs and matching source timestamps. The tool rejects gross differences; it cannot reliably discover every subtle temporal misalignment. It supports one analysis at a time. No recall estimate is shown for user uploads because no labeled ground truth exists.

Originals stay in `runtime/<random-id>/`. Use **Delete local analysis and files** when finished. Failed analysis removes media; finished jobs expire after an hour and are removed on the next API request. Restart also removes prior UUID-named runtime directories. Shutdown alone does not immediately delete files. Runtime is ignored and excluded from every package/public deployment. The service is a development prototype, not a hardened multi-user internet service.

## Architecture

`Aligned pair → sequential decoding → YuNet on original → IoU + sparse optical flow → changed-pixel comparison → event grouping → review queue + report`

- **Detector:** pretrained YuNet 2023mar, OpenCV DNN, confidence threshold 0.8, two CPU threads. No face recognition or cross-video identity association.
- **Baseline:** independent detector boxes on each original frame, checked against the processed frame.
- **Improvement:** greedy box association plus Lucas–Kanade sparse optical flow. Forward/backward error under 1.5 pixels, at least four surviving features, maximum four bridged frames; large scene changes reset tracks. Motion-only tracking can drift.
- **Coverage signal:** crop to 65% of the candidate's width and height; measure the fraction of pixels whose maximum channel difference exceeds 22. Fractions below 0.28 are flagged. These are fixed engineering heuristics, not calibrated privacy probabilities or a test of blur strength.
- **Priority:** detector/track signal multiplied by unchanged fraction. It orders inspection and is not a calibrated estimate of harm. Reduced score on flow-only evidence can rank hard cases lower; tune only with separate validation data.
- **Events:** group nearby flagged frames within track; pad review windows by 0.4 seconds; union overlapping windows for workload measurement. Single-frame events are retained.
- **Memory:** video pixels are streamed one frame pair at a time. JSON observations grow with duration; the 1,800-frame limit bounds the local prototype. This is not a long-video scalability benchmark.
- **UI:** dependency-free HTML/CSS/JavaScript. Static publication serves only approved sample data. Optional FastAPI uses one CPU worker with validation and explicit cleanup.

## Why paired footage?

The original preserves evidence for detection; the processed copy reveals whether corresponding pixels changed. Detection on the redacted video alone can fail because successful masking removed the features the detector relies on. Pair comparison is stronger for this coverage question, but is sensitive to alignment, encoding changes, lighting adjustments and weak blur. It cannot certify anonymization.

## Evidence-based business case

Records and privacy reviewers need to inspect transient omissions without losing the surrounding context. This prototype demonstrates a way to surface those moments with inspectable evidence. The proposed benefit is more focused review; no customer savings or measured human-time reduction is claimed.

CaseGuard already documents [manual correction after automated BWC processing](https://caseguard.com/help-center/manual/remove-id-info-bwc/) (June 28, 2024), [video confidence reports](https://caseguard.com/help-center/manual/check-ai-confidence-scores/) (November 19, 2024), and [improved grouping/navigation](https://caseguard.com/articles/caseguard-10-0/) (December 1, 2026). These are verified public capabilities, not internal architecture disclosures. The [current computer-vision role](https://job-boards.greenhouse.io/caseguard/jobs/5120675008) makes detection, tracking, optimization and evaluation relevant. Our hypothesis is that temporal evidence can improve residual-coverage triage; the controlled comparison tests a narrow part of that hypothesis. It does not establish a missing CaseGuard feature.

## Publish the static app

Publish **the contents of `web/dist`**, or upload the included static ZIP to a static host. No build command, environment variables, backend, API keys, or model server are required. All assets use relative paths; `index.html` is the entry point. Do not publish the Python `runtime` directory. Hosting account authentication may be required by your chosen provider. The public demo must remain labeled precomputed.

The included GitHub Actions workflow publishes only `web/dist` to GitHub Pages. It uses GitHub's hosted runner, not this laptop. `scripts/prepare_release.py` creates the explicit publication allowlist, disables local API discovery in the public copy, writes SHA-256 file inventory, and builds source/static ZIPs. Only that prepared `publish` checkout is intended for the public repository. Raw runtime uploads, environments, transient screenshots, source credentials and unrelated files are excluded.

## Source map

| File | Purpose |
| --- | --- |
| `pipeline.py` | Detector, tracking, pair comparison, grouping, profiling, CLI |
| `app.py` | Optional local API, bounded upload, worker and cleanup |
| `scripts/make_demo.py` | Deterministic video and independent geometric annotations |
| `scripts/evaluate.py` | Baseline comparison and detector-generated-error experiment |
| `scripts/bundle_demo.py` | Static/browser-file data bundle |
| `tests/test_pipeline.py` | 12 automated checks, including real upload-to-delete workflow |
| `web/dist/` | Complete static application with sample media |
| `reports/` | Ground truth, evaluation, failure analysis, interview notes |

See [third-party licenses](THIRD_PARTY.md) and [interview preparation](reports/INTERVIEW.md). No personal media or camera was accessed.
