"""SOLID-inspired Maximum Mean Discrepancy visualization with themed configuration."""

import json
from dataclasses import dataclass, field, replace, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, cast

import numpy as np
from manim import (
    Arrow,
    BLUE,
    BOLD,
    Circle,
    Create,
    Dot,
    DOWN,
    FadeIn,
    FadeOut,
    GREEN,
    GRAY,
    GrowArrow,
    LaggedStart,
    LEFT,
    Line,
    ORIGIN,
    RED,
    Rectangle,
    RIGHT,
    Scene,
    Text,
    Transform,
    UP,
    VGroup,
    VMobject,
    WHITE,
    Write,
    YELLOW,
)
from manim.utils.color import interpolate_color


def _replace_nested(obj: Any, updates: Optional[Dict[str, Any]]) -> Any:
    """Recursively replace dataclass fields with provided overrides."""

    if not updates:
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        current = {field_.name: getattr(obj, field_.name) for field_ in fields(obj)}
        for key, value in updates.items():
            if key in current:
                current[key] = _replace_nested(current[key], value)
        return replace(obj, **current)
    return updates


@dataclass(frozen=True)
class TextStyle:
    font_size: int
    color: Any
    weight: Optional[str] = None


@dataclass(frozen=True)
class BarsSettings:
    width: float = 0.18
    spacing: float = 0.06
    max_height: float = 1.0
    min_height: float = 0.05
    fill_opacity: float = 0.7
    distance_run_time: float = 1.2
    kernel_run_time: float = 1.5


@dataclass(frozen=True)
class BaselineSettings:
    min_offset: float = 0.72
    radius_scale: float = 0.78
    half_length: float = 0.9
    stroke_width: float = 2.0
    stroke_opacity: float = 0.6


@dataclass(frozen=True)
class ChordStyle:
    base_width: float = 2.0
    width_gain: float = 6.0
    base_opacity: float = 0.25
    opacity_gain: float = 0.6
    color_mix_ratio: float = 0.35


@dataclass(frozen=True)
class SpacingSettings:
    intro_subtitle_buff: float = 0.5
    subtitle_formula_buff: float = 0.7
    panel_label_buff: float = 0.5
    sublabel_buff: float = 0.2
    distance_label_buff: float = 0.2
    kernel_label_buff: float = 0.2
    expectation_buff: float = 0.45
    calc_line_spacing: float = 0.2


@dataclass(frozen=True)
class CalculationSettings:
    body_style_key: str = "calc_body"
    result_style_key: str = "calc_result"
    line_spacing: float = 0.2
    vertical_offset: float = 3.0
    run_time: float = 0.8


@dataclass(frozen=True)
class AnimationPacing:
    intro: float = 1.0
    step_transition: float = 1.0
    data: float = 1.0
    embedding: float = 1.0
    panel_sequence: float = 1.0
    panel_metrics: float = 1.0
    calc: float = 1.0
    finale: float = 1.0

    def scale(self, key: str, base: float) -> float:
        factor = getattr(self, key, 1.0)
        return base * max(factor, 0.0)


@dataclass(frozen=True)
class NarrationTimings:
    intro_hold: float = 8.0
    data_hold: float = 6.7
    embedding_hold: float = 5.8
    step3_intro_hold: float = 2.8
    panel_micro_pause: float = 0.45
    panel_distance_pause: float = 0.5
    real_panel_hold: float = 3.6
    synth_panel_hold: float = 3.0
    cross_panel_hold: float = 3.3
    expectations_hold: float = 8.5
    final_calc_hold: float = 14.5
    sigma_hold: float = 9.0
    takeaway_hold: float = 11.0
    between_steps: float = 0.4
    panel_transition_gap: float = 0.35


@dataclass(frozen=True)
class EmbeddingLayout:
    panel_horizontal_shift: float = 4.0
    panel_vertical_shift: float = 0.8
    circle_radius: float = 1.25
    origin_radius: float = 0.06
    circle_stroke_width: float = 2.0
    axis_extension: float = 0.3
    scale_factor: float = 0.92


@dataclass(frozen=True)
class DataSettings:
    real_count: int = 4
    synthetic_count: int = 4
    point_radius: float = 0.05


def _default_text_styles() -> Dict[str, TextStyle]:
    """Default typography palette for the animation."""

    return {
        "intro_title": TextStyle(font_size=36, color=YELLOW, weight=BOLD),
        "intro_subtitle": TextStyle(font_size=22, color=GRAY),
        "intro_formula": TextStyle(font_size=20, color=BLUE),
        "step_label": TextStyle(font_size=24, color=YELLOW),
        "data_label": TextStyle(font_size=20, color=WHITE),
        "panel_heading": TextStyle(font_size=20, color=WHITE, weight=BOLD),
        "panel_sublabel": TextStyle(font_size=14, color=WHITE),
        "distance_label": TextStyle(font_size=14, color=WHITE),
        "kernel_label": TextStyle(font_size=14, color=WHITE),
        "expectation": TextStyle(font_size=16, color=WHITE),
        "calc_body": TextStyle(font_size=16, color=WHITE),
        "calc_result": TextStyle(font_size=18, color=WHITE, weight=BOLD),
        "calc_note": TextStyle(font_size=14, color=GRAY),
    }


@dataclass(frozen=True)
class AnimationTheme:
    text_styles: Dict[str, TextStyle] = field(default_factory=_default_text_styles)
    embedding: EmbeddingLayout = EmbeddingLayout()
    bars: BarsSettings = BarsSettings()
    baseline: BaselineSettings = BaselineSettings()
    spacing: SpacingSettings = SpacingSettings()
    chords: ChordStyle = ChordStyle()
    calculation: CalculationSettings = CalculationSettings()
    data: DataSettings = DataSettings()
    pacing: AnimationPacing = AnimationPacing()
    timings: NarrationTimings = NarrationTimings()

    @classmethod
    def default(cls) -> "AnimationTheme":
        return cls()

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]] = None) -> "AnimationTheme":
        theme = cls.default()
        return theme.with_overrides(data or {})

    @classmethod
    def from_file(cls, path: Optional[str]) -> "AnimationTheme":
        if path is None:
            return cls.default()

        config_path = Path(path)
        suffix = config_path.suffix.lower()
        raw_text = config_path.read_text()

        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
            except ImportError as exc:  # pragma: no cover - import guarded
                raise RuntimeError(
                    "Reading YAML themes requires PyYAML. Install it or use JSON instead."
                ) from exc
            data = cast(Dict[str, Any], yaml.safe_load(raw_text) or {})
        else:
            data = cast(Dict[str, Any], json.loads(raw_text or "{}"))

        if not isinstance(data, dict):
            raise TypeError(f"Theme file '{config_path}' must define a mapping at the top level.")

        return cls.from_dict(data)

    def get_text_style(self, key: str) -> TextStyle:
        try:
            return self.text_styles[key]
        except KeyError as exc:
            raise KeyError(f"Unknown text style '{key}'") from exc

    def style_kwargs(self, key: str, **overrides: Any) -> Dict[str, Any]:
        style = self.get_text_style(key)
        params: Dict[str, Any] = {
            "font_size": style.font_size,
            "color": style.color,
        }
        if style.weight:
            params["weight"] = style.weight
        params.update(overrides)
        return params

    def with_overrides(self, overrides: Dict[str, Any]) -> "AnimationTheme":
        if not overrides:
            return self

        updated_styles = self.text_styles
        styles_override = overrides.get("text_styles")
        if styles_override:
            updated_styles = dict(self.text_styles)
            for key, style_updates in styles_override.items():
                if key in updated_styles:
                    updated_styles[key] = replace(updated_styles[key], **style_updates)
                else:
                    updated_styles[key] = TextStyle(**style_updates)

        kwargs: Dict[str, Any] = {"text_styles": updated_styles}
        for field_name in (
            "embedding",
            "bars",
            "baseline",
            "spacing",
            "chords",
            "calculation",
            "data",
            "pacing",
            "timings",
        ):
            if field_name in overrides:
                kwargs[field_name] = _replace_nested(getattr(self, field_name), overrides[field_name])

        residual = {k: v for k, v in overrides.items() if k not in kwargs}
        theme = replace(self, **kwargs)
        if residual:
            theme = replace(theme, **residual)
        return theme

    def scaled_time(self, key: str, base: float) -> float:
        return self.pacing.scale(key, base)


class BaseStep:
    """Shared helper utilities for animation steps."""

    def __init__(self, theme: AnimationTheme):
        self.theme = theme

    def make_text(self, content: str, style_key: str, **overrides: Any) -> Text:
        return Text(content, **self.theme.style_kwargs(style_key, **overrides))

    def baseline_offset(self, radius: float) -> float:
        baseline_cfg = self.theme.baseline
        return max(baseline_cfg.min_offset, baseline_cfg.radius_scale * radius)

# ============================================================================
# DOMAIN MODELS (Single Responsibility)
# ============================================================================

@dataclass
class DataPoint:
    """Represents a single data point with position and type."""
    position: np.ndarray
    data_type: str  # 'real' or 'synthetic'
    
    @property
    def normalized(self) -> np.ndarray:
        """Return unit-normalized version of this point."""
        norm = np.linalg.norm(self.position)
        return self.position / norm if norm > 0 else self.position

@dataclass
class Panel:
    """Represents a visualization panel with position and content."""
    position: np.ndarray
    title: str
    subtitle: str
    color: str
    data_points: List[DataPoint]


def estimate_median_bandwidth(real_data: Sequence[DataPoint], synthetic_data: Sequence[DataPoint]) -> Optional[float]:
    """Estimate RBF bandwidth via the median distance heuristic."""

    vectors: List[np.ndarray] = [dp.normalized for dp in real_data] + [dp.normalized for dp in synthetic_data]
    count = len(vectors)
    if count < 2:
        return None

    distances: List[float] = []
    for idx, vec in enumerate(vectors[:-1]):
        for other in vectors[idx + 1 :]:
            distances.append(float(np.linalg.norm(vec - other)))

    if not distances:
        return None

    return float(np.median(distances))

# ============================================================================
# PROTOCOLS (Interface Segregation)
# ============================================================================

class DataGenerator(Protocol):
    """Interface for generating data points."""
    def generate_real_data(self, count: int) -> List[DataPoint]: ...
    def generate_synthetic_data(self, count: int) -> List[DataPoint]: ...

class KernelFunction(Protocol):
    """Interface for kernel functions."""
    def compute(self, point1: np.ndarray, point2: np.ndarray) -> float: ...

class AnimationStep(Protocol):
    """Interface for animation steps."""
    def execute(self, scene: Scene) -> None: ...

# ============================================================================
# IMPLEMENTATIONS (Single Responsibility)
# ============================================================================

class GaussianDataGenerator:
    """Generates Gaussian distributed data points."""
    
    def __init__(self, seed: int = 2):
        np.random.seed(seed)
    
    def generate_real_data(self, count: int) -> List[DataPoint]:
        """Generate real data points from Gaussian distribution."""
        points = np.random.normal(loc=[-0.6, 0.0], scale=0.4, size=(count, 2))
        return [DataPoint(np.array([x, y, 0.0]), 'real') for x, y in points]
    
    def generate_synthetic_data(self, count: int) -> List[DataPoint]:
        """Generate synthetic data points from different Gaussian."""
        points = np.random.normal(loc=[0.6, 0.2], scale=0.5, size=(count, 2))
        return [DataPoint(np.array([x, y, 0.0]), 'synthetic') for x, y in points]

class RBFKernel:
    """Radial Basis Function (Gaussian) kernel."""
    
    def __init__(self, sigma: float = 1.0):
        self.sigma = sigma
    
    def compute(self, point1: np.ndarray, point2: np.ndarray) -> float:
        """Compute RBF kernel value between two points."""
        distance = np.linalg.norm(point1 - point2)
        return float(np.exp(-(distance ** 2) / (2 * self.sigma ** 2)))

    def set_sigma(self, sigma: float) -> None:
        """Update the kernel bandwidth."""
        self.sigma = float(max(sigma, 1e-6))

class MMDCalculator:
    """Calculates Maximum Mean Discrepancy between datasets."""
    
    def __init__(self, kernel: KernelFunction):
        self.kernel = kernel
    
    def compute_mmd_squared(self, real_data: List[DataPoint], 
                           synthetic_data: List[DataPoint]) -> Tuple[float, float, float, float]:
        """
        Compute MMD² and its components.
        
        Returns:
            Tuple of (mmd_squared, real_real_mean, synth_synth_mean, real_synth_mean)
        """
        real_points = [dp.normalized for dp in real_data]
        synth_points = [dp.normalized for dp in synthetic_data]
        
        # E[k(x,x')] - Real-Real kernel mean
        real_real_sum = sum(self.kernel.compute(p1, p2) 
                           for p1 in real_points for p2 in real_points)
        real_real_mean = real_real_sum / (len(real_points) ** 2)
        
        # E[k(y,y')] - Synthetic-Synthetic kernel mean  
        synth_synth_sum = sum(self.kernel.compute(p1, p2)
                             for p1 in synth_points for p2 in synth_points)
        synth_synth_mean = synth_synth_sum / (len(synth_points) ** 2)
        
        # E[k(x,y)] - Real-Synthetic kernel mean
        real_synth_sum = sum(self.kernel.compute(p1, p2)
                            for p1 in real_points for p2 in synth_points)
        real_synth_mean = real_synth_sum / (len(real_points) * len(synth_points))
        
        # MMD² = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]
        mmd_squared = real_real_mean + synth_synth_mean - 2 * real_synth_mean
        
        return mmd_squared, real_real_mean, synth_synth_mean, real_synth_mean

# ============================================================================
# ANIMATION STEPS (Single Responsibility + Open/Closed)
# ============================================================================

class IntroductionStep(BaseStep):
    """Handles the introduction animation."""

    def __init__(self, theme: AnimationTheme):
        super().__init__(theme)

    def execute(self, scene: Scene) -> None:
        title = self.make_text("Maximum Mean Discrepancy (MMD)", "intro_title")
        subtitle = self.make_text(
            "Measuring distance between probability distributions",
            "intro_subtitle",
        )
        subtitle.next_to(title, DOWN, buff=self.theme.spacing.intro_subtitle_buff)

        mmd_formula = self.make_text(
            "MMD² = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]",
            "intro_formula",
        )
        mmd_formula.next_to(subtitle, DOWN, buff=self.theme.spacing.subtitle_formula_buff)

        intro_group = VGroup(title, subtitle, mmd_formula)
        intro_group.move_to(ORIGIN)

        scene.play(Write(title), run_time=self.theme.scaled_time("intro", 1.5))
        scene.play(Write(subtitle), run_time=self.theme.scaled_time("intro", 1.0))
        scene.play(Write(mmd_formula), run_time=self.theme.scaled_time("intro", 1.5))
        scene.wait(self.theme.timings.intro_hold)
        scene.play(FadeOut(intro_group), run_time=self.theme.scaled_time("intro", 1.0))
        scene.wait(self.theme.timings.between_steps)


class DataGenerationStep(BaseStep):
    """Handles Step 1: Data generation and normalization."""

    def __init__(self, data_generator: DataGenerator, theme: AnimationTheme):
        super().__init__(theme)
        self.data_generator = data_generator

    def execute(
        self,
        scene: Scene,
        step_counter: Text,
    ) -> Tuple[List[DataPoint], List[DataPoint], Text]:

        new_step = self.make_text("Step 1: Generate & Normalize Data", "step_label")
        new_step.to_edge(UP)
        scene.play(
            Transform(step_counter, new_step),
            run_time=self.theme.scaled_time("step_transition", 1.0),
        )

        real_data = self.data_generator.generate_real_data(self.theme.data.real_count)
        synthetic_data = self.data_generator.generate_synthetic_data(self.theme.data.synthetic_count)

        real_dots = [Dot(dp.position, color=BLUE, radius=self.theme.data.point_radius) for dp in real_data]
        synth_dots = [Dot(dp.position, color=YELLOW, radius=self.theme.data.point_radius) for dp in synthetic_data]

        data_label = self.make_text("Original Data Points", "data_label")
        data_label.to_edge(DOWN)

        scene.play(
            *[FadeIn(dot) for dot in real_dots + synth_dots],
            Write(data_label),
            run_time=self.theme.scaled_time("data", 1.5),
        )
        scene.wait(self.theme.timings.data_hold)
        scene.play(
            FadeOut(data_label),
            *[FadeOut(dot) for dot in real_dots + synth_dots],
            run_time=self.theme.scaled_time("data", 1.0),
        )
        scene.wait(self.theme.timings.between_steps)

        return real_data, synthetic_data, step_counter


class EmbeddingStep(BaseStep):
    """Handles Step 2: Place normalized vectors inside three reference panels."""

    def __init__(self, theme: AnimationTheme):
        super().__init__(theme)

    def execute(
        self,
        scene: Scene,
        real_data: List[DataPoint],
        synthetic_data: List[DataPoint],
        step_counter: Text,
    ) -> Tuple[Text, VGroup, Dict[str, Dict[str, Any]]]:

        layout = self.theme.embedding
        new_step = self.make_text("Step 2: Normalized Embeddings", "step_label")
        new_step.to_edge(UP)
        scene.play(
            Transform(step_counter, new_step),
            run_time=self.theme.scaled_time("step_transition", 1.0),
        )

        vertical_shift = UP * layout.panel_vertical_shift
        horizontal_shift = layout.panel_horizontal_shift
        left_pos = LEFT * horizontal_shift + vertical_shift
        center_pos = ORIGIN + vertical_shift
        right_pos = RIGHT * horizontal_shift + vertical_shift

        circle_radius = layout.circle_radius
        vector_length = circle_radius

        real_vectors = [dp.normalized for dp in real_data]
        synth_vectors = [dp.normalized for dp in synthetic_data]

        left_circle = Circle(
            radius=circle_radius,
            color=BLUE,
            stroke_opacity=0.9,
            stroke_width=layout.circle_stroke_width,
        ).move_to(left_pos)
        center_circle = Circle(
            radius=circle_radius,
            color=WHITE,
            stroke_opacity=0.9,
            stroke_width=layout.circle_stroke_width,
        ).move_to(center_pos)
        right_circle = Circle(
            radius=circle_radius,
            color=YELLOW,
            stroke_opacity=0.9,
            stroke_width=layout.circle_stroke_width,
        ).move_to(right_pos)

        left_origin = Dot(left_pos, radius=layout.origin_radius, color=WHITE)
        center_origin = Dot(center_pos, radius=layout.origin_radius, color=WHITE)
        right_origin = Dot(right_pos, radius=layout.origin_radius, color=WHITE)

        def build_arrows(origin: np.ndarray, vectors: List[np.ndarray], color) -> List[Arrow]:
            return [
                Arrow(
                    origin,
                    origin + vec * vector_length,
                    buff=0,
                    color=color,
                    stroke_width=3,
                    max_tip_length_to_length_ratio=0.12,
                )
                for vec in vectors
            ]

        real_arrows_left = build_arrows(left_pos, real_vectors, BLUE)
        real_arrows_center = build_arrows(center_pos, real_vectors, BLUE)
        synth_arrows_center = build_arrows(center_pos, synth_vectors, YELLOW)
        synth_arrows_right = build_arrows(right_pos, synth_vectors, YELLOW)

        label_buff = self.theme.spacing.panel_label_buff
        real_label_left = self.make_text("Real (normalized)", "panel_heading", color=BLUE)
        real_label_left.next_to(left_circle, UP, buff=label_buff)

        embedding_label = self.make_text("Normalized Embedding Space", "panel_heading")
        embedding_label.next_to(center_circle, UP, buff=label_buff)

        synth_label_right = self.make_text("Synthetic (normalized)", "panel_heading", color=YELLOW)
        synth_label_right.next_to(right_circle, UP, buff=label_buff)

        axis_extension = layout.axis_extension
        x_axis = Line(
            center_circle.get_center() + LEFT * (circle_radius + axis_extension),
            center_circle.get_center() + RIGHT * (circle_radius + axis_extension),
            color=GRAY,
            stroke_opacity=0.35,
        )
        y_axis = Line(
            center_circle.get_center() + DOWN * (circle_radius + axis_extension),
            center_circle.get_center() + UP * (circle_radius + axis_extension),
            color=GRAY,
            stroke_opacity=0.35,
        )

        scene.play(
            Create(left_circle),
            Create(center_circle),
            Create(right_circle),
            run_time=self.theme.scaled_time("embedding", 1.6),
        )
        scene.play(
            FadeIn(left_origin),
            FadeIn(center_origin),
            FadeIn(right_origin),
            run_time=self.theme.scaled_time("embedding", 0.8),
        )
        scene.play(
            Create(x_axis),
            Create(y_axis),
            run_time=self.theme.scaled_time("embedding", 0.8),
        )
        scene.play(
            LaggedStart(
                *[GrowArrow(arrow) for arrow in real_arrows_left],
                lag_ratio=0.2,
                run_time=self.theme.scaled_time("embedding", 1.6),
            ),
            LaggedStart(
                *[GrowArrow(arrow) for arrow in real_arrows_center],
                lag_ratio=0.2,
                run_time=self.theme.scaled_time("embedding", 1.6),
            ),
            LaggedStart(
                *[GrowArrow(arrow) for arrow in synth_arrows_center],
                lag_ratio=0.2,
                run_time=self.theme.scaled_time("embedding", 1.6),
            ),
            LaggedStart(
                *[GrowArrow(arrow) for arrow in synth_arrows_right],
                lag_ratio=0.2,
                run_time=self.theme.scaled_time("embedding", 1.6),
            ),
        )
        scene.play(
            Write(real_label_left),
            Write(embedding_label),
            Write(synth_label_right),
            run_time=self.theme.scaled_time("embedding", 1.0),
        )
        scene.wait(self.theme.timings.embedding_hold)
        scene.wait(self.theme.timings.between_steps)

        panel_info: Dict[str, Dict[str, object]] = {
            "left": {
                "circle": left_circle,
                "origin": left_origin,
                "arrows": real_arrows_left,
                "label": real_label_left,
                "normalized_vectors": real_vectors,
                "radius": circle_radius,
            },
            "center": {
                "circle": center_circle,
                "origin": center_origin,
                "arrows_real": real_arrows_center,
                "arrows_synth": synth_arrows_center,
                "label": embedding_label,
                "x_axis": x_axis,
                "y_axis": y_axis,
                "vectors_real": real_vectors,
                "vectors_synth": synth_vectors,
                "radius": circle_radius,
            },
            "right": {
                "circle": right_circle,
                "origin": right_origin,
                "arrows": synth_arrows_right,
                "label": synth_label_right,
                "normalized_vectors": synth_vectors,
                "radius": circle_radius,
            },
        }

        all_elements = VGroup(
            left_circle,
            center_circle,
            right_circle,
            left_origin,
            center_origin,
            right_origin,
            *real_arrows_left,
            *real_arrows_center,
            *synth_arrows_center,
            *synth_arrows_right,
            real_label_left,
            embedding_label,
            synth_label_right,
            x_axis,
            y_axis,
        )

        return step_counter, all_elements, panel_info

class ThreePanelStep(BaseStep):
    """Handles Step 3: Highlight pairwise distances and kernel expectations."""

    def __init__(self, mmd_calculator: MMDCalculator, theme: AnimationTheme):
        super().__init__(theme)
        self.mmd_calculator = mmd_calculator

    def execute(
        self,
        scene: Scene,
        real_data: List[DataPoint],
        synthetic_data: List[DataPoint],
        step_counter: Text,
        existing_elements: VGroup,
        panel_info: Dict[str, Dict[str, Any]],
    ) -> Tuple[Text, VGroup, Dict[str, Any]]:

        new_step = self.make_text("Step 3: Pairwise Distances & Kernel Expectations", "step_label")
        new_step.to_edge(UP)
        scene.play(
            Transform(step_counter, new_step),
            run_time=self.theme.scaled_time("step_transition", 1.0),
        )

        scene.play(
            existing_elements.animate.scale(self.theme.embedding.scale_factor, about_point=ORIGIN),
            run_time=self.theme.scaled_time("panel_sequence", 1.0),
        )
        scene.wait(self.theme.timings.step3_intro_hold)

        left_label_mobject = cast(Text, panel_info["left"]["label"])
        center_label_mobject = cast(Text, panel_info["center"]["label"])
        right_label_mobject = cast(Text, panel_info["right"]["label"])

        left_label_target = self.make_text("E[k(x,x')]", "panel_heading", color=BLUE)
        center_label_target = self.make_text("E[k(x,y)]", "panel_heading", color=GREEN)
        right_label_target = self.make_text("E[k(y,y')]", "panel_heading", color=YELLOW)

        left_label_target.move_to(left_label_mobject.get_center())
        center_label_target.move_to(center_label_mobject.get_center())
        right_label_target.move_to(right_label_mobject.get_center())

        scene.play(
            Transform(left_label_mobject, left_label_target),
            Transform(center_label_mobject, center_label_target),
            Transform(right_label_mobject, right_label_target),
            run_time=self.theme.scaled_time("panel_sequence", 1.4),
        )
        scene.wait(self.theme.timings.panel_micro_pause)

        sublabel_buff = self.theme.spacing.sublabel_buff
        left_sublabel = self.make_text("Real-Real", "panel_sublabel", color=BLUE)
        center_sublabel = self.make_text("Real-Synthetic", "panel_sublabel", color=GREEN)
        right_sublabel = self.make_text("Synthetic-Synthetic", "panel_sublabel", color=YELLOW)

        left_sublabel.next_to(left_label_mobject, DOWN, buff=sublabel_buff)
        center_sublabel.next_to(center_label_mobject, DOWN, buff=sublabel_buff)
        right_sublabel.next_to(right_label_mobject, DOWN, buff=sublabel_buff)

        scene.play(
            Write(left_sublabel),
            Write(center_sublabel),
            Write(right_sublabel),
            run_time=self.theme.scaled_time("panel_sequence", 1.0),
        )
        scene.wait(self.theme.timings.panel_micro_pause)

        left_circle = cast(Circle, panel_info["left"]["circle"])
        center_circle = cast(Circle, panel_info["center"]["circle"])
        right_circle = cast(Circle, panel_info["right"]["circle"])

        left_arrows = cast(List[Arrow], panel_info["left"]["arrows"])
        center_real_arrows = cast(List[Arrow], panel_info["center"]["arrows_real"])
        center_synth_arrows = cast(List[Arrow], panel_info["center"]["arrows_synth"])
        right_arrows = cast(List[Arrow], panel_info["right"]["arrows"])

        left_real_positions = [arrow.get_end() for arrow in left_arrows]
        right_synth_positions = [arrow.get_end() for arrow in right_arrows]
        center_real_positions = [arrow.get_end() for arrow in center_real_arrows]
        center_synth_positions = [arrow.get_end() for arrow in center_synth_arrows]

        left_vectors = cast(List[np.ndarray], panel_info["left"].get("normalized_vectors", []))
        center_vectors_real = cast(List[np.ndarray], panel_info["center"].get("vectors_real", []))
        center_vectors_synth = cast(List[np.ndarray], panel_info["center"].get("vectors_synth", []))
        right_vectors = cast(List[np.ndarray], panel_info["right"].get("normalized_vectors", []))

        panel_baselines: Dict[str, Dict[str, Any]] = {}

        baseline_cfg = self.theme.baseline
        bars_cfg = self.theme.bars
        chord_cfg = self.theme.chords

        def visualize_pair_data(
            panel_key: str,
            circle: Circle,
            color,
            positions_a: List[np.ndarray],
            positions_b: List[np.ndarray],
            vectors_a: List[np.ndarray],
            vectors_b: List[np.ndarray],
            unique_pairs_only: bool,
        ) -> Tuple[VGroup, List[Dict[str, Any]]]:
            pair_records: List[Dict[str, Any]] = []
            if unique_pairs_only:
                for idx_a in range(len(positions_a)):
                    for idx_b in range(idx_a + 1, len(positions_b)):
                        start = positions_a[idx_a]
                        end = positions_b[idx_b]
                        distance = float(np.linalg.norm(start - end))
                        kernel_val = float(
                            self.mmd_calculator.kernel.compute(vectors_a[idx_a], vectors_b[idx_b])
                        )
                        pair_records.append({"start": start, "end": end, "distance": distance, "kernel": kernel_val})
            else:
                for idx_a in range(len(positions_a)):
                    for idx_b in range(len(positions_b)):
                        start = positions_a[idx_a]
                        end = positions_b[idx_b]
                        distance = float(np.linalg.norm(start - end))
                        kernel_val = float(
                            self.mmd_calculator.kernel.compute(vectors_a[idx_a], vectors_b[idx_b])
                        )
                        pair_records.append({"start": start, "end": end, "distance": distance, "kernel": kernel_val})

            pair_records = pair_records[:6]

            original_color = circle.get_color()
            scene.play(
                circle.animate.set_stroke(color=color, width=4),
                run_time=self.theme.scaled_time("panel_sequence", 0.4),
            )

            lines = VGroup()
            for record in pair_records:
                line = Line(
                    record["start"],
                    record["end"],
                    color=color,
                    stroke_width=2,
                    stroke_opacity=0.65,
                )
                record["line"] = line
                lines.add(line)

            if lines:
                scene.play(
                    LaggedStart(
                        *[Create(line) for line in lines],
                        lag_ratio=0.1,
                        run_time=self.theme.scaled_time("panel_sequence", 1.2),
                    )
                )
            scene.play(
                circle.animate.set_stroke(color=original_color, width=2),
                run_time=self.theme.scaled_time("panel_sequence", 0.3),
            )
            for record in pair_records:
                cast(Line, record["line"]).set_stroke(opacity=0.45)
            scene.wait(self.theme.timings.panel_micro_pause)

            panel_radius = float(panel_info[panel_key].get("radius", circle.radius))
            baseline_offset = self.baseline_offset(panel_radius)
            baseline_y = circle.get_bottom()[1] - baseline_offset
            center_x = circle.get_center()[0]
            baseline = Line(
                np.array([center_x - baseline_cfg.half_length, baseline_y, 0.0]),
                np.array([center_x + baseline_cfg.half_length, baseline_y, 0.0]),
                color=color,
                stroke_width=baseline_cfg.stroke_width,
                stroke_opacity=baseline_cfg.stroke_opacity,
            )
            scene.play(Create(baseline), run_time=self.theme.scaled_time("panel_metrics", 0.6))

            max_distance = max((record["distance"] for record in pair_records), default=1.0)
            max_kernel = max((record["kernel"] for record in pair_records), default=1.0)

            bars = VGroup()
            distance_targets: List[Rectangle] = []
            kernel_targets: List[Rectangle] = []

            for idx, record in enumerate(pair_records):
                bar = Rectangle(
                    width=bars_cfg.width,
                    height=0.02,
                    fill_color=color,
                    fill_opacity=bars_cfg.fill_opacity,
                    stroke_width=0,
                )
                offset = (idx - (len(pair_records) - 1) / 2) * (bars_cfg.width + bars_cfg.spacing)
                base_x = center_x + offset
                bar.move_to(np.array([base_x, baseline_y + 0.01, 0.0]))
                bars.add(bar)

                distance_height = max(bars_cfg.min_height, (record["distance"] / max_distance) * bars_cfg.max_height)
                distance_target = bar.copy()
                distance_target.stretch_to_fit_height(distance_height)
                distance_target.move_to(np.array([base_x, baseline_y + distance_height / 2, 0.0]))
                distance_targets.append(distance_target)

                kernel_height = max(bars_cfg.min_height, record["kernel"] * bars_cfg.max_height)
                kernel_target = bar.copy()
                kernel_target.stretch_to_fit_height(kernel_height)
                kernel_target.move_to(np.array([base_x, baseline_y + kernel_height / 2, 0.0]))
                kernel_targets.append(kernel_target)

                strength = record["kernel"] / max_kernel if max_kernel > 1e-6 else 0.0
                record["kernel_strength"] = strength

            if bars:
                scene.play(
                    LaggedStart(
                        *[Transform(bar, target) for bar, target in zip(bars, distance_targets)],
                        lag_ratio=0.1,
                        run_time=self.theme.scaled_time(
                            "panel_metrics",
                            bars_cfg.distance_run_time,
                        ),
                    )
                )

            distance_label = self.make_text("Pairwise distances", "distance_label", color=color)
            distance_label.next_to(baseline, DOWN, buff=self.theme.spacing.distance_label_buff)
            kernel_label = self.make_text("Kernel weights", "kernel_label", color=color)
            kernel_label.next_to(baseline, DOWN, buff=self.theme.spacing.kernel_label_buff)
            scene.play(
                FadeIn(distance_label),
                run_time=self.theme.scaled_time("panel_metrics", 0.6),
            )
            existing_elements.add(distance_label)
            scene.wait(self.theme.timings.panel_distance_pause)

            line_kernel_anims: List[Any] = []
            for record in pair_records:
                line = cast(Line, record["line"])
                strength = float(record.get("kernel_strength", 0.0))
                target_color = interpolate_color(color, WHITE, chord_cfg.color_mix_ratio * strength)
                line_kernel_anims.append(
                    line.animate.set_stroke(
                        opacity=chord_cfg.base_opacity + chord_cfg.opacity_gain * strength,
                        width=chord_cfg.base_width + chord_cfg.width_gain * strength,
                        color=target_color,
                    )
                )

            bar_kernel_transforms = [Transform(bar, target) for bar, target in zip(bars, kernel_targets)]

            animations: List[Any] = []
            if bar_kernel_transforms:
                animations.append(
                    LaggedStart(
                        *bar_kernel_transforms,
                        lag_ratio=0.1,
                        run_time=self.theme.scaled_time("panel_metrics", bars_cfg.kernel_run_time),
                    )
                )
            if line_kernel_anims:
                animations.append(
                    LaggedStart(
                        *line_kernel_anims,
                        lag_ratio=0.08,
                        run_time=self.theme.scaled_time("panel_sequence", 1.2),
                    )
                )
            animations.append(FadeOut(distance_label))
            animations.append(FadeIn(kernel_label))
            scene.play(*animations)
            existing_elements.remove(distance_label)
            scene.wait(self.theme.timings.panel_micro_pause)

            panel_baselines[panel_key] = {
                "baseline": baseline,
                "bars": bars,
                "kernel_label": kernel_label,
            }
            existing_elements.add(baseline, bars)
            return lines, pair_records

        left_distance_lines, left_pair_records = visualize_pair_data(
            "left",
            left_circle,
            BLUE,
            left_real_positions,
            left_real_positions,
            left_vectors,
            left_vectors,
            unique_pairs_only=True,
        )

        if self.theme.timings.real_panel_hold > 0:
            scene.wait(self.theme.timings.real_panel_hold)
        if self.theme.timings.panel_transition_gap > 0:
            scene.wait(self.theme.timings.panel_transition_gap)

        right_distance_lines, right_pair_records = visualize_pair_data(
            "right",
            right_circle,
            YELLOW,
            right_synth_positions,
            right_synth_positions,
            right_vectors,
            right_vectors,
            unique_pairs_only=True,
        )

        if self.theme.timings.synth_panel_hold > 0:
            scene.wait(self.theme.timings.synth_panel_hold)
        if self.theme.timings.panel_transition_gap > 0:
            scene.wait(self.theme.timings.panel_transition_gap)

        center_distance_lines, center_pair_records = visualize_pair_data(
            "center",
            center_circle,
            GREEN,
            center_real_positions,
            center_synth_positions,
            center_vectors_real,
            center_vectors_synth,
            unique_pairs_only=False,
        )

        if self.theme.timings.cross_panel_hold > 0:
            scene.wait(self.theme.timings.cross_panel_hold)
        if self.theme.timings.panel_transition_gap > 0:
            scene.wait(self.theme.timings.panel_transition_gap)
        scene.wait(self.theme.timings.panel_micro_pause)

        # Kernel expectation values --------------------------------------------------
        mmd_squared, real_real_mean, synth_synth_mean, real_synth_mean = self.mmd_calculator.compute_mmd_squared(
            real_data,
            synthetic_data,
        )

        left_baseline_line = cast(Line, panel_baselines["left"]["baseline"])
        center_baseline_line = cast(Line, panel_baselines["center"]["baseline"])
        right_baseline_line = cast(Line, panel_baselines["right"]["baseline"])

        expectation_buff = self.theme.spacing.expectation_buff
        left_expectation = self.make_text(
            f"E[k(x,x')] = {real_real_mean:.3f}", "expectation", color=BLUE
        )
        left_expectation.next_to(left_baseline_line, DOWN, buff=expectation_buff)

        center_expectation = self.make_text(
            f"E[k(x,y)] = {real_synth_mean:.3f}", "expectation", color=GREEN
        )
        center_expectation.next_to(center_baseline_line, DOWN, buff=expectation_buff)

        right_expectation = self.make_text(
            f"E[k(y,y')] = {synth_synth_mean:.3f}", "expectation", color=YELLOW
        )
        right_expectation.next_to(right_baseline_line, DOWN, buff=expectation_buff)

        scene.play(
            Write(left_expectation),
            Write(center_expectation),
            Write(right_expectation),
            run_time=self.theme.scaled_time("panel_metrics", 1.2),
        )
        scene.wait(self.theme.timings.expectations_hold)

        kernel_values: Dict[str, Any] = {
            "mmd_squared": mmd_squared,
            "real_real": real_real_mean,
            "synth_synth": synth_synth_mean,
            "real_synth": real_synth_mean,
        }

        existing_elements.add(
            left_sublabel,
            center_sublabel,
            right_sublabel,
            left_expectation,
            center_expectation,
            right_expectation,
            left_distance_lines,
            right_distance_lines,
            center_distance_lines,
        )

        for key in ("left", "center", "right"):
            kernel_label = panel_baselines[key].get("kernel_label")
            if kernel_label is not None:
                existing_elements.add(cast(VMobject, kernel_label))

        kernel_values["expectation_labels"] = {
            "left": left_expectation,
            "center": center_expectation,
            "right": right_expectation,
        }
        kernel_values["circles"] = {
            "left": left_circle,
            "center": center_circle,
            "right": right_circle,
        }
        kernel_values["baselines"] = {
            "left": left_baseline_line,
            "center": center_baseline_line,
            "right": right_baseline_line,
        }

        if self.theme.timings.between_steps > 0:
            scene.wait(self.theme.timings.between_steps)

        return step_counter, existing_elements, kernel_values

class FinalMMDStep(BaseStep):
    """Handles Step 4: Calculate and display final MMD result."""

    def __init__(self, mmd_calculator: MMDCalculator, theme: AnimationTheme):
        super().__init__(theme)
        self.mmd_calculator = mmd_calculator

    def execute(
        self,
        scene: Scene,
        real_data: List[DataPoint],
        synthetic_data: List[DataPoint],
        step_counter: Text,
        existing_elements: VGroup,
        kernel_values: Optional[Dict[str, Any]] = None,
    ) -> None:

        new_step = self.make_text("Step 4: Calculate Final MMD", "step_label")
        new_step.to_edge(UP)
        scene.play(
            Transform(step_counter, new_step),
            run_time=self.theme.scaled_time("step_transition", 1.0),
        )

        expectation_labels_map: Optional[Dict[str, Text]] = None
        center_panel_circle: Optional[Circle] = None
        center_baseline_line: Optional[Line] = None
        expectation_stack: Optional[VGroup] = None

        if kernel_values:
            real_real = float(kernel_values["real_real"])
            synth_synth = float(kernel_values["synth_synth"])
            real_synth = float(kernel_values["real_synth"])
            mmd_squared = float(kernel_values.get("mmd_squared", real_real + synth_synth - 2 * real_synth))
            expectation_labels_map = cast(Dict[str, Text], kernel_values.get("expectation_labels", {}))
            center_panel_circle = cast(Dict[str, Circle], kernel_values.get("circles", {})).get("center")
            center_baseline_line = cast(Dict[str, Line], kernel_values.get("baselines", {})).get("center")
            sigma_info = cast(Optional[Dict[str, Any]], kernel_values.get("sigma_info"))
        else:
            mmd_squared, real_real, synth_synth, real_synth = self.mmd_calculator.compute_mmd_squared(
                real_data,
                synthetic_data,
            )
            sigma_info = None

        if sigma_info is None:
            sigma_value_attr = getattr(self.mmd_calculator.kernel, "sigma", None)
            if sigma_value_attr is not None:
                sigma_info = {"value": float(sigma_value_attr), "source": "Kernel σ"}

        if expectation_labels_map:
            left_label = expectation_labels_map.get("left")
            center_label = expectation_labels_map.get("center")
            right_label = expectation_labels_map.get("right")
            if left_label and center_label and right_label:
                expectation_stack = VGroup(left_label, center_label, right_label)
                scene.wait(self.theme.timings.panel_micro_pause)
        else:
            regenerated_labels = VGroup(
                self.make_text(f"E[k(x,x')] = {real_real:.3f}", "expectation", color=BLUE),
                self.make_text(f"E[k(x,y)] = {real_synth:.3f}", "expectation", color=GREEN),
                self.make_text(f"E[k(y,y')] = {synth_synth:.3f}", "expectation", color=YELLOW),
            )
            regenerated_labels.arrange(DOWN, buff=self.theme.spacing.calc_line_spacing, aligned_edge=LEFT)
            if center_baseline_line:
                regenerated_labels.next_to(center_baseline_line, DOWN, buff=self.theme.spacing.expectation_buff)
                regenerated_labels.align_to(center_baseline_line, LEFT)
            elif center_panel_circle:
                regenerated_labels.next_to(center_panel_circle, DOWN, buff=self.theme.spacing.expectation_buff)
            else:
                regenerated_labels.move_to(DOWN * 1.3)
            scene.play(
                *[Write(label) for label in regenerated_labels],
                run_time=self.theme.scaled_time("panel_metrics", 1.0),
            )
            existing_elements.add(regenerated_labels)
            scene.wait(self.theme.timings.panel_micro_pause)
            expectation_stack = regenerated_labels

        calc_cfg = self.theme.calculation
        calc_lines = VGroup(
            self.make_text(
                f"MMD² = {real_real:.3f} + {synth_synth:.3f} - 2×{real_synth:.3f}",
                calc_cfg.body_style_key,
            ),
            self.make_text(
                f"MMD² = {mmd_squared:.4f}",
                calc_cfg.result_style_key,
            ),
        )

        calc_lines.arrange(DOWN, buff=calc_cfg.line_spacing)
        calc_lines.move_to(DOWN * calc_cfg.vertical_offset)

        sigma_text: Optional[Text] = None
        if sigma_info and sigma_info.get("value") is not None:
            sigma_value = float(sigma_info["value"])
            source_label = str(sigma_info.get("source", "Kernel σ"))
            sigma_text = self.make_text(
                f"σ ≈ {sigma_value:.3f} ({source_label})",
                "calc_note",
            )
            sigma_text.next_to(calc_lines, DOWN, buff=calc_cfg.line_spacing)
            sigma_text.align_to(calc_lines, LEFT)

        for line in calc_lines:
            scene.play(Write(line), run_time=self.theme.scaled_time("calc", calc_cfg.run_time))

        if self.theme.timings.final_calc_hold > 0:
            scene.wait(self.theme.timings.final_calc_hold)

        if sigma_text is not None:
            scene.play(Write(sigma_text), run_time=self.theme.scaled_time("finale", 0.8))
            existing_elements.add(sigma_text)
            if self.theme.timings.sigma_hold > 0:
                scene.wait(self.theme.timings.sigma_hold)

        if self.theme.timings.takeaway_hold > 0:
            scene.wait(self.theme.timings.takeaway_hold)

# ============================================================================
# MAIN SCENE (Dependency Inversion + Composition)
# ============================================================================

class SOLIDMMDVisualization(Scene):
    """
    Main scene demonstrating MMD using SOLID principles.
    
    Dependencies are injected, making the class testable and extensible.
    """
    
    def __init__(
        self,
        data_generator: Optional[DataGenerator] = None,
        kernel: Optional[KernelFunction] = None,
        theme: Optional[AnimationTheme] = None,
        theme_overrides: Optional[Dict[str, Any]] = None,
        theme_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        # Dependency Injection (Dependency Inversion Principle)
        self.data_generator = data_generator or GaussianDataGenerator()
        self.kernel = kernel or RBFKernel(sigma=0.8)
        self.mmd_calculator = MMDCalculator(self.kernel)
        base_theme = theme or (AnimationTheme.from_file(theme_path) if theme_path else AnimationTheme.default())
        self.theme = base_theme.with_overrides(theme_overrides or {})
        self.kernel_sigma_info: Optional[Dict[str, Any]] = None
        
        # Animation steps (Strategy Pattern + Single Responsibility)
        self.steps = [
            IntroductionStep(self.theme),
            DataGenerationStep(self.data_generator, self.theme),
            EmbeddingStep(self.theme),
            ThreePanelStep(self.mmd_calculator, self.theme),
            FinalMMDStep(self.mmd_calculator, self.theme),
        ]
    
    def construct(self):
        """Execute all animation steps in sequence."""
        
        # Step 0: Introduction
        self.steps[0].execute(self)
        
        # Initialize step counter
        step_counter = Text("", **self.theme.style_kwargs("step_label"))
        step_counter.to_edge(UP)
        
        # Step 1: Data Generation  
        real_data, synthetic_data, step_counter = self.steps[1].execute(self, step_counter)

        sigma_value: Optional[float] = None
        estimated_sigma = False
        sigma_setter = getattr(self.kernel, "set_sigma", None)
        if callable(sigma_setter):
            sigma_estimate = estimate_median_bandwidth(real_data, synthetic_data)
            if sigma_estimate is not None and sigma_estimate > 1e-6:
                sigma_setter(sigma_estimate)
                sigma_value = float(sigma_estimate)
                estimated_sigma = True
            else:
                sigma_value = getattr(self.kernel, "sigma", None)
        else:
            sigma_value = getattr(self.kernel, "sigma", None)

        if sigma_value is not None:
            self.kernel_sigma_info = {
                "value": float(sigma_value),
                "source": "Median distance heuristic" if estimated_sigma else "Configured σ",
            }
        
        # Step 2: Embedding Visualization 
        step_counter, elements, panel_info = self.steps[2].execute(self, real_data, synthetic_data, step_counter)
        
        # Step 3: Transform to Three Panel Layout
        step_counter, elements, kernel_values = self.steps[3].execute(
            self,
            real_data,
            synthetic_data,
            step_counter,
            elements,
            panel_info,
        )
        
        if kernel_values is not None and self.kernel_sigma_info is not None:
            kernel_values.setdefault("sigma_info", self.kernel_sigma_info)

        # Step 4: Final MMD Calculation
        self.steps[4].execute(self, real_data, synthetic_data, step_counter, elements, kernel_values)

# ============================================================================
# USAGE EXAMPLES (Open/Closed Principle - Easy to extend)
# ============================================================================

# You can easily extend with new kernel functions:
class LinearKernel:
    """Linear kernel implementation."""
    def compute(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(np.dot(point1, point2))

# Or new data generators:
class UniformDataGenerator:
    """Generates uniformly distributed data."""
    def generate_real_data(self, count: int) -> List[DataPoint]:
        points = np.random.uniform(-1, 1, size=(count, 2))
        return [DataPoint(np.array([x, y, 0.0]), 'real') for x, y in points]
    
    def generate_synthetic_data(self, count: int) -> List[DataPoint]:
        points = np.random.uniform(-0.5, 1.5, size=(count, 2))  
        return [DataPoint(np.array([x, y, 0.0]), 'synthetic') for x, y in points]

# Main scene class (backward compatible)
class MMDVisualization(SOLIDMMDVisualization):
    """Backward compatible main scene."""
    pass
