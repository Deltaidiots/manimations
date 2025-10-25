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
