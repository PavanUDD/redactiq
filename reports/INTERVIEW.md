# Explain the implemented system

1. **Why run detection on the original?** Redaction intentionally removes detector features. Compare candidate regions with the corresponding processed pixels instead of interpreting detector silence as safety.
2. **What exactly improved?** Six additional exposed small-face frames were found, 31/37 to 37/37, on the same controlled footage. Both methods hit all seven events. This is not a production recall claim.
3. **How does optical flow help?** Lucas–Kanade estimates motion using local image gradients. Forward/backward tracking rejects inconsistent features; median displacement moves a recent face box through at most four detector misses.
4. **How can tracking fail?** Camera cuts, low texture, occluders, crossing subjects, scale/rotation changes and long gaps can break the motion assumption. The implementation bounds persistence and resets on large scene changes; it does not solve those problems generally.
5. **Is detector confidence a probability of privacy exposure?** No. Neither the detector score nor the priority heuristic is calibrated for that interpretation. The UI calls them signals and priorities.
6. **What is the evaluation unit?** An exposed object-frame matched at IoU > 0.25. Event recall requires at least one correct flag in an injected interval. These metrics answer different questions.
7. **How is review workload measured?** Union duration of padded alert windows. It avoids double-counting overlap, but is only a proxy for attention, not human time saved.
8. **Why no large model training?** The product question is temporal verification on limited hardware. A small pretrained model isolates that question. Training experience is not claimed.
9. **What would make the evidence stronger?** Consent-cleared diverse videos, independent annotations, held-out recordings, a detector with different failure modes, precision/recall curves at equal review budgets, and timed reviewer studies.
10. **What production work is missing?** Robust timestamp alignment, secure multi-user job lifecycle, representative validation, tamper-resistant audit logs, calibration, stronger error recovery and privacy policy integration.

## Hands-on walkthrough

- In `pipeline.py`, explain `coverage_signal`, then predict how changing its threshold affects false positives and misses.
- In `TemporalTracker.update`, locate each condition that rejects propagation. Remove none during a demonstration; instead explain a counterexample each condition prevents.
- In `scripts/evaluate.py`, explain why injected event recall can be perfect while frame recall is lower.
- In the browser, find the small-face event, step through frames, toggle overlays, record a decision and export the report.
- Debugging exercise: make one copy two frames shorter. Explain why the pair must be rejected rather than silently compared by frame index.

Truthful positioning: “I built and evaluated a CPU-based video redaction review prototype using a pretrained face detector, short-term optical flow, paired-frame comparison, and an inspectable review interface.” Do not describe this as professional model-training, C++, or production deployment experience.
