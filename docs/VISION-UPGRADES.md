# Vision upgrades: who each robot is, and what it scored

Ideas taken from Team 2102's Parallax write-up (implemented independently here -- Parallax is
AGPL-3.0 and none of its code is used), plus the pieces to wire them into Tengen's pipeline.
Everything is in `ingest/vision/` and runs on CPU with numpy + OpenCV.

| Module | What it does | Status |
|---|---|---|
| `hindsight.py` | Re-identifies robots after the match in ≤4 s windows: anchors from decisive bumper reads, then continuity, elimination (two of an alliance named → the third), appearance; one robot per team per moment; splits a track where its identity changes. Also `IdentityLock` (lock after 3 agreeing reads, unlock after 2 contradicting). | **On by default** in `attribute_tracks` |
| `deinterlace.py` | Detects interlace combing and re-weaves the two fields (or line-doubles) before bumper reading. Progressive crops pass untouched. | On by default |
| `reid.py` | Appearance embeddings: a classical descriptor today, an ONNX slot for a learned one (`training/train_reid.py`), and `export_crops` to build its training set from attributed matches. | Classical on, **gated** (see below) |
| `roster_reader.py` | Asks Claude to pick the team from the match roster (schema-constrained, cannot answer a team not in the match), only for windows hindsight left unnamed, capped and cached. | Opt-in: `--llm-escalate N` |
| `multicam.py` | Fuses field-coordinate detections from several cameras, drops a camera that was bumped, finds split-screen panel seams. | Library, tested; no multi-camera footage yet |
| `ingest/fuel.py` | Per-robot points: the scoreboard's score rises shared among that alliance's launches (`strategy/scoring_attribution.py`). | `python -m ingest.fuel --run <dir>` |
| `collection/hard_examples.py` | New `off_field` reason: robot boxes the homography puts outside the field are hard negatives for retraining. | On when the season config has field size |

## What was measured on real footage

**Attribution, 2026tuis_qm29** (same cached reads for both methods, TBA roster):

| | per-track voting (old) | hindsight (new) |
|---|---|---|
| Teams named | 2 of 6 | 4 of 6 |
| Robot-time named (by track span)* | 25% | 29% |
| Same team on two robots at once | 0 | 0 |

\* Seconds covered by named tracks, first box to last. The CLI's own "18% of robot time named"
line counts window-seconds with direct evidence, a stricter measure with no old-method equivalent.
The end-to-end CLI run (reading the video itself) reproduced the cached result: 4 of 67 tracks.

They agree on every box both name except 8, where the old method had merged a red-bumpered
robot into a blue team's track (every bumper read in that stretch says red); hindsight split it
out and named it from the red roster. One match is not a benchmark -- run more before trusting
the percentages.

**Appearance self-check.** On that match the classical descriptor cannot tell robots apart:
same-team and other-team similarity are both ~0.94, and leave-one-track-out on the bumper-read
anchors got 0 of 1 right. So hindsight now runs that check on every match and **only uses
appearance when it names ≥5 anchors at ≥90% precision**. The classical embedder will rarely pass;
a trained ONNX embedder is what makes appearance useful. Training needs a GPU:

    # 1. crops: call ingest.vision.reid.export_crops(video, attributed_tracks, Path("data/reid-crops"), match_id, fps)
    #    for each attributed run (no CLI wrapper yet)
    python training/train_reid.py --data data/reid-crops --out data/reid-v1.onnx
    python -m ingest.attribute_tracks ... --reid-model data/reid-v1.onnx

**Per-robot fuel, 2026cur_qm10** (Curie): 346 of 427 scoreboard samples legible; the series
ends at 465–430 against the official 479–441 (~3% low, likely end-of-match points posted after
the clip's last legible frame). There is no ground truth for the per-robot split itself.

## Not done / not verified

* No learned ReID model exists yet (needs torch + GPU + crops).
* The Claude reader has only been tested with a fake client: it needs `pip install anthropic`
  and credentials (`ant auth login` or `ANTHROPIC_API_KEY`), and it costs money per read.
* Multi-camera fusion has not seen real multi-camera footage.
* De-interlacing is tested on synthetic combs; its gain on our broadcasts is unmeasured.
