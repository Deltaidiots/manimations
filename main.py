"""Legacy entry point kept for backward compatibility.

Re-exporting the MMD scene from the structured package lets commands such as
`manim -pql main.py MMDVisualization` continue to work while new animations
live under `manimations.animations`.
"""

from manimations.animations.mmd import *  # noqa: F401,F403

