# MMD Narration Script (Warm Theme)

Audience: Practitioners. Tone: concise, explanatory. Target length: ~60s.
Assume points are CLIP embeddings projected and normalized.

## 0:00–0:06 — Intro
Maximum Mean Discrepancy—MMD—measures how far two distributions are, using similarities between pairs of points instead of raw distances.

## 0:06–0:12 — Data
We start with two datasets: real in blue and synthetic in yellow. We normalize the points so orientation carries the signal.

## 0:12–0:22 — Embedding panels
Think of each point as a CLIP embedding projected into this 2D space. The left panel shows only real, the right only synthetic, and the center overlays both.

## 0:22–0:24 — Step label
Next, pairwise distances and kernel expectations.

## 0:24–0:29.5 — Real–real chords and bars
Left: within the real set, longer chords mean farther points; RBF kernel weights dim rapidly with distance.

## 0:29.5–0:34.5 — Synthetic–synthetic chords and bars
Right: within synthetic, the same story—nearby pairs stay bright; distant pairs fade.

## 0:34.5–0:39.5 — Cross set chords and bars
Center: across real and synthetic, similarity highlights cross-set alignment and down-weights mismatches.

## 0:39.5–0:44 — Expectation labels
Averaging these weights gives three expectations: E[k(x,x′)], E[k(x,y)], and E[k(y,y′)].

## 0:44–0:51 — Final formula and range
MMD squared is E[k(x,x′)] + E[k(y,y′)] minus twice E[k(x,y)]. With an RBF kernel, values range from near 0 up toward 2.

## 0:51–0:55 — Sigma note
We set σ using the median-distance heuristic for these embeddings. Smaller σ emphasizes local differences; larger σ smooths them away.

## 0:55–1:00 — Takeaway
Low MMD² means the synthetic distribution matches the real one under this CLIP embedding. High MMD² signals a detectable distribution shift.

---

Recording notes
- Pace: ~130–150 wpm; short sentences; clear articulation on symbols (say “M M D squared”, “E of k of x comma x prime”).
- Room tone: capture 2–3 seconds of silence for noise profiling if needed.
- Safety: allow ~0.2s pre-roll and post-roll per segment; trim to times in the SRT.
- Option: record as 11 segments, then assemble per the SRT timing.
