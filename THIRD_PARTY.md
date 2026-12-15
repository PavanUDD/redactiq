# Asset and dependency provenance

## YuNet

- Model: `face_detection_yunet_2023mar.onnx`, redistributed locally as `models/yunet.onnx`.
- Download: https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- Upstream directory: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- License: MIT; verbatim notice included in `models/LICENSE-YUNET`.
- SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
- No training or fine-tuning was performed. Source URL uses the upstream main branch; the bundled hash fixes the actual artifact used. A future recovery download must be checked against this hash.

## Sample image and derived media

- NASA photograph of astronaut Eileen Collins, distributed as scikit-image's `astronaut.png`.
- Source: https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png
- Provenance and public-domain statement: https://scikit-image.org/docs/0.21.x/api/skimage.data.html#skimage.data.astronaut
- Only a face crop is used in the generated videos, with deterministic translations, blur, low-light scaling, occlusion, and mask removal.
- NASA/the depicted person did not endorse this application. Public availability of other media is not permission to reuse it. These files are not customer footage.
- Original image hash is recorded in `reports/ground_truth.json`.

## Dependencies

The distributed source uses OpenCV (Apache-2.0), NumPy (BSD-3-Clause), FastAPI (MIT), Uvicorn (BSD-3-Clause), python-multipart (Apache-2.0), and HTTPX (BSD-3-Clause). Python packages are not vendored in the ZIP; package installations include their own notices and transitive licenses. FFmpeg is an optional external fixture-generation tool; its executable is not distributed. H.264 sample playback uses the browser's existing codec support. The browser UI has no downloaded fonts, analytics, third-party scripts, or JavaScript packages.
# Primary real-footage demonstration

Ketut Subiyanto, “Video Of People Having An Office Meeting,” Pexels video 4630106 (June 12, 2020).
Source: https://www.pexels.com/video/video-of-people-having-an-office-meeting-4630106/
License: https://www.pexels.com/license/ (verified December 15, 2026).
The Pexels License allows application use and editing; it prohibits implying endorsement, offensive depictions, sale of unaltered copies and redistribution as stock media. The people depicted do not endorse this application. These are staged stock participants, not subjects of a real privacy incident. The code's MIT license does not relicense this footage. A 12-second resized, muted excerpt and modified redacted copy are used; the small source clip is included only for reproducibility. See `reports/REAL_FOOTAGE.md` for exact modifications and evaluation limitations.

