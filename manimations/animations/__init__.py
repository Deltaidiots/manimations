"""Ready-to-render Manim scenes grouped by conceptual topic."""

from . import mmd

MMDVisualization = mmd.MMDVisualization
SOLIDMMDVisualization = mmd.SOLIDMMDVisualization

__all__ = [
	"mmd",
	"MMDVisualization",
	"SOLIDMMDVisualization",
]
