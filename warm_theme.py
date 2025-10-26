from manimations.animations.mmd import AnimationTheme, MMDVisualization


class WarmMMDVisualization(MMDVisualization):
    def __init__(self, **kwargs):
        theme = AnimationTheme.from_file("configs/mmd_theme_warm.json")
        super().__init__(theme=theme, **kwargs)
