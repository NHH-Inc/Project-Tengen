# Third-party notices

Tengen's own code and documentation are licensed under the terms in [LICENSE](LICENSE). It is
built on the open-source projects below, which keep their own licenses. This is the team's
reading of those licenses, not legal advice.

## Ultralytics YOLO (AGPL-3.0): the robot detector

The current detector, robot-v3, is a YOLO11 model trained and run with
[Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under
**AGPL-3.0** (or a paid Ultralytics Enterprise License). What that means here:

- **This repository** does not contain Ultralytics code. It is installed from PyPI.
- **The trained weights** (`robot-v*.pt`) start from Ultralytics' pretrained YOLO11 weights, and
  Ultralytics treats models built that way as covered by AGPL-3.0. Treat Tengen's weights as
  AGPL-3.0.
- **The Windows app** bundles Ultralytics, so the app as distributed is covered by AGPL-3.0 as a
  whole. Anyone who receives it is entitled to its complete source, which is this public
  repository at the matching commit. Keep the repository public, or that obligation has to be
  met another way.
- **To avoid AGPL-3.0 entirely**, use the RF-DETR path (`training/train_rfdetr.py`, Apache-2.0)
  or buy an Ultralytics Enterprise License.

## Bundled in the Windows app

| Component | License | Note |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | see above |
| [PySide6 / Qt](https://doc.qt.io/qtforpython-6/) | LGPL-3.0 | The app is a one-folder build, so the Qt libraries are separate files that can be replaced. |
| [PyTorch](https://github.com/pytorch/pytorch), torchvision | BSD-3-Clause | |
| [PyAV](https://github.com/PyAV-Org/PyAV) | BSD-3-Clause | Its wheels include FFmpeg libraries under LGPL-2.1 or later. |
| [OpenCV](https://github.com/opencv/opencv) | Apache-2.0 | |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | BSD-3-Clause | |
| [lap](https://github.com/gatagat/lap) | BSD-2-Clause | |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Unlicense | |

## Used elsewhere

| Component | License | Where |
|---|---|---|
| [RF-DETR](https://github.com/roboflow/rf-detr) | Apache-2.0 | optional detector training path |
| [nlohmann/json](https://github.com/nlohmann/json) | MIT | C++ analyzer (`analysis/`) |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU | brand and status images |
| [FastAPI](https://github.com/fastapi/fastapi), [SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy) | MIT | ingest service and hosted API |
| [React](https://github.com/facebook/react), [Vite](https://github.com/vitejs/vite) | MIT | web app |

## Data and assets

- **FRC field AprilTag layouts** come from WPILib (BSD-3-Clause); see
  [contracts/fields/2026-apriltags.ATTRIBUTION.md](contracts/fields/2026-apriltags.ATTRIBUTION.md).
- **Third-party emoji** in `brand/emoji/third-party/` are credited in its
  [ATTRIBUTION.md](brand/emoji/third-party/ATTRIBUTION.md).
- **Match data** comes from [The Blue Alliance](https://www.thebluealliance.com) and
  [Statbotics](https://www.statbotics.io) under their terms of use; match video belongs to its
  publishers and is not redistributed here.
- **Training datasets** keep their own licenses and attribution requirements.

FIRST®, FRC® and REBUILT™ are trademarks of FIRST.
