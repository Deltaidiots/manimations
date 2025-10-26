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
