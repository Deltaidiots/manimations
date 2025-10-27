# Manimations

Reusable Manim scenes collected by concept. Each animation lives inside the
`manimations/animations` package so you can keep multiple visual explanations in
one repository.

## Project layout

```
manimations/
├── animations/
│   ├── __init__.py
│   └── mmd.py             # Maximum Mean Discrepancy scene (SOLID example)
├── __init__.py
├── media/                 # Render output (ignored by git)
├── main.py                # Backward-compatible re-export for the MMD scene
├── pyproject.toml
└── README.md
```

Add future concepts by dropping new modules (for example,
`manimations/animations/fourier.py`) that define their own `Scene` subclasses.

## Installation

This project is configured for the [uv](https://docs.astral.sh/uv/) package manager. Once you have Python 3.11+ available, install uv (skip if you already have it):

```bash
pip install uv
```

Then pull the dependencies into a local virtual environment (placed at `.venv/`) and optionally verify Manim is reachable from the managed environment:

```bash
uv sync
uv run python -c "import manim; print(manim.__version__)"
```

You can run any other tooling through uv as well, for example `uv run manim -pql manimations/animations/mmd.py MMDVisualization`.

## Narration + video workflow

Generate narration, convert to MP3, render the animation at 1080p60, and mux the audio with the final video:

```bash
# 1) Update narration timings and produce narration/mmd_narration.wav
uv run python generate_narration.py

# 2) (Optional) Produce an MP3 for sharing alongside the WAV
ffmpeg -y -i narration/mmd_narration.wav -codec:a libmp3lame narration/mmd_narration.mp3

# 3) Render the animation at high quality (writes to media/videos/warm_theme/1080p60)
uv run manim -qh warm_theme.py WarmMMDVisualization

# 4) Combine the rendered video with narration audio
ffmpeg -y \
  -i media/videos/warm_theme/1080p60/WarmMMDVisualization.mp4 \
  -i narration/mmd_narration.wav \
  -c:v copy -c:a aac -b:a 192k -shortest \
  media/videos/warm_theme/1080p60/WarmMMDVisualization_with_audio.mp4
```

The combined file lives in `media/videos/warm_theme/1080p60/` alongside the original silent render.

## Rendering

Run Manim against any module in `manimations/animations`:

```bash
manim -pql manimations/animations/mmd.py MMDVisualization
```

The legacy command still works for the original animation:

```bash
manim -pql main.py MMDVisualization
```

Rendered media is stored beneath `media/` and ignored from version control.

## Theme overrides

The SOLID MMD scene accepts a theme override dictionary so you can swap colors,
spacing, or typography without touching the animation code. Two ready-to-edit
templates live under `configs/`: `configs/mmd_theme_warm.json` and
`configs/mmd_theme_warm.yaml`.

```json
{
  "text_styles": {
    "intro_title": {
      "font_size": 40,
      "color": "#FFB347"
    },
    "step_label": {
      "color": "#2EB4A4"
    }
  },
  "bars": {
    "fill_opacity": 0.9,
    "width": 0.2
  },
  "spacing": {
    "expectation_buff": 0.55
  }
}
```

YAML files use the same schema:

```yaml
text_styles:
  intro_title:
    font_size: 40
    color: "#FFB347"
  step_label:
    color: "#2EB4A4"
bars:
  fill_opacity: 0.9
  width: 0.2
spacing:
  expectation_buff: 0.55
```

To render with one of these themes, subclass the scene and load the file using
`AnimationTheme.from_file`:

```python
from manimations.animations.mmd import AnimationTheme, MMDVisualization


class WarmMMDVisualization(MMDVisualization):
    def __init__(self, **kwargs):
        theme = AnimationTheme.from_file("configs/mmd_theme_warm.json")
        super().__init__(theme=theme, **kwargs)
```

Drop the subclass into a local script (for example `warm_theme.py`) and render
with `manim -pql warm_theme.py WarmMMDVisualization`. The loader also accepts
`.yaml`/`.yml` files (requires `pyyaml`).
