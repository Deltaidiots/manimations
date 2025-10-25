"""SOLID-inspired Maximum Mean Discrepancy visualization."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple, cast

import numpy as np
from manim import (
    Arrow,
    BLACK,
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

class IntroductionStep:
    """Handles the introduction animation."""
    
    def execute(self, scene: Scene) -> None:
        title = Text("Maximum Mean Discrepancy (MMD)", font_size=36, color=YELLOW, weight=BOLD)
        subtitle = Text("Measuring distance between probability distributions", font_size=22, color=GRAY)
        subtitle.next_to(title, DOWN, buff=0.5)
        
        mmd_formula = Text("MMD² = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]", font_size=20, color=BLUE)
        mmd_formula.next_to(subtitle, DOWN, buff=0.7)
        
        intro_group = VGroup(title, subtitle, mmd_formula)
        intro_group.move_to(ORIGIN)

        scene.play(Write(title), run_time=1.5)
        scene.play(Write(subtitle), run_time=1)
        scene.play(Write(mmd_formula), run_time=1.5)
        scene.wait(2)
        scene.play(FadeOut(intro_group))

class DataGenerationStep:
    """Handles Step 1: Data generation and normalization."""
    
    def __init__(self, data_generator: DataGenerator):
        self.data_generator = data_generator
        
    def execute(self, scene: Scene, step_counter: Text) -> Tuple[List[DataPoint], List[DataPoint], Text]:
        # Update step label
        new_step = Text("Step 1: Generate & Normalize Data", font_size=24, color=YELLOW)
        new_step.to_edge(UP)
        scene.play(Transform(step_counter, new_step))
        
        # Generate data
        real_data = self.data_generator.generate_real_data(4)
        synthetic_data = self.data_generator.generate_synthetic_data(4)
        
        # Show original data points
        real_dots = [Dot(dp.position, color=BLUE, radius=0.05) for dp in real_data]
        synth_dots = [Dot(dp.position, color=YELLOW, radius=0.05) for dp in synthetic_data]
        
        data_label = Text("Original Data Points", font_size=20, color=WHITE)
        data_label.to_edge(DOWN)
        
        scene.play(
            *[FadeIn(dot) for dot in real_dots + synth_dots],
            Write(data_label),
            run_time=1.5
        )
        scene.wait(0.5)
        scene.play(FadeOut(data_label), *[FadeOut(dot) for dot in real_dots + synth_dots])
        
        return real_data, synthetic_data, step_counter

class EmbeddingStep:
    """Handles Step 2: Place normalized vectors inside three reference panels."""
    
    def execute(
        self,
        scene: Scene,
        real_data: List[DataPoint],
        synthetic_data: List[DataPoint],
        step_counter: Text,
    ) -> Tuple[Text, VGroup, Dict[str, Dict[str, Any]]]:
        
        # Update step label for normalized embeddings across the three panels
        new_step = Text("Step 2: Normalized Embeddings", font_size=24, color=YELLOW)
        new_step.to_edge(UP)
        scene.play(Transform(step_counter, new_step))
        
        # Shared layout positions
        vertical_shift = UP * 0.8
        LEFT_POS = LEFT * 4 + vertical_shift
        CENTER_POS = ORIGIN + vertical_shift
        RIGHT_POS = RIGHT * 4 + vertical_shift
        circle_radius = 1.25
        vector_length = circle_radius  # use full radius so arrows touch the boundary

        real_vectors = [dp.normalized for dp in real_data]
        synth_vectors = [dp.normalized for dp in synthetic_data]
        
        # Circles to establish each panel before placing vectors
        left_circle = Circle(radius=circle_radius, color=BLUE, stroke_opacity=0.9, stroke_width=2)
        center_circle = Circle(radius=circle_radius, color=WHITE, stroke_opacity=0.9, stroke_width=2)
        right_circle = Circle(radius=circle_radius, color=YELLOW, stroke_opacity=0.9, stroke_width=2)
        left_circle.move_to(LEFT_POS)
        center_circle.move_to(CENTER_POS)
        right_circle.move_to(RIGHT_POS)
        
        # Origins for each panel
        left_origin = Dot(LEFT_POS, radius=0.06, color=WHITE)
        center_origin = Dot(CENTER_POS, radius=0.06, color=WHITE)
        right_origin = Dot(RIGHT_POS, radius=0.06, color=WHITE)
        
        # Unit vectors residing within each panel
        real_arrows_left = [
            Arrow(
                LEFT_POS,
                LEFT_POS + vec * vector_length,
                buff=0,
                color=BLUE,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.12,
            )
            for vec in real_vectors
        ]
        real_arrows_center = [
            Arrow(
                CENTER_POS,
                CENTER_POS + vec * vector_length,
                buff=0,
                color=BLUE,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.12,
            )
            for vec in real_vectors
        ]
        synth_arrows_center = [
            Arrow(
                CENTER_POS,
                CENTER_POS + vec * vector_length,
                buff=0,
                color=YELLOW,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.12,
            )
            for vec in synth_vectors
        ]
        synth_arrows_right = [
            Arrow(
                RIGHT_POS,
                RIGHT_POS + vec * vector_length,
                buff=0,
                color=YELLOW,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.12,
            )
            for vec in synth_vectors
        ]
        
        # Panel labels
        real_label_left = Text("Real (normalized)", font_size=18, color=BLUE)
        real_label_left.next_to(left_circle, UP, buff=0.5)
        
        embedding_label = Text("Normalized Embedding Space", font_size=18, color=WHITE)
        embedding_label.next_to(center_circle, UP, buff=0.5)
        
        synth_label_right = Text("Synthetic (normalized)", font_size=18, color=YELLOW)
        synth_label_right.next_to(right_circle, UP, buff=0.5)
        
        # Optional crosshair axes in the shared embedding space for orientation only
        x_axis = Line(center_circle.get_center() + LEFT * (circle_radius + 0.3),
                      center_circle.get_center() + RIGHT * (circle_radius + 0.3),
                      color=GRAY, stroke_opacity=0.35)
        y_axis = Line(center_circle.get_center() + DOWN * (circle_radius + 0.3),
                      center_circle.get_center() + UP * (circle_radius + 0.3),
                      color=GRAY, stroke_opacity=0.35)
        
        # Animate: circles first, then origins, then arrows and labels
        scene.play(
            Create(left_circle),
            Create(center_circle),
            Create(right_circle),
            run_time=1.6,
        )
        scene.play(FadeIn(left_origin), FadeIn(center_origin), FadeIn(right_origin), run_time=0.8)
        scene.play(Create(x_axis), Create(y_axis), run_time=0.8)
        scene.play(
            LaggedStart(*[GrowArrow(arrow) for arrow in real_arrows_left], lag_ratio=0.2, run_time=1.6),
            LaggedStart(*[GrowArrow(arrow) for arrow in real_arrows_center], lag_ratio=0.2, run_time=1.6),
            LaggedStart(*[GrowArrow(arrow) for arrow in synth_arrows_center], lag_ratio=0.2, run_time=1.6),
            LaggedStart(*[GrowArrow(arrow) for arrow in synth_arrows_right], lag_ratio=0.2, run_time=1.6),
        )
        scene.play(
            Write(real_label_left),
            Write(embedding_label),
            Write(synth_label_right),
            run_time=1.0,
        )
        scene.wait(1)
        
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

class ThreePanelStep:
    """Handles Step 3: Highlight pairwise distances and kernel expectations."""

    def __init__(self, mmd_calculator: MMDCalculator):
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

        # Update step label covering both distances and expectations
        new_step = Text(
            "Step 3: Pairwise Distances & Kernel Expectations",
            font_size=24,
            color=YELLOW,
        )
        new_step.to_edge(UP)
        scene.play(Transform(step_counter, new_step))

        # Gentle scale to make space for additional annotations without moving centers dramatically
        scene.play(existing_elements.animate.scale(0.92, about_point=ORIGIN), run_time=1)
        scene.wait(0.4)

        # Transform Step 2 labels into kernel component headings
        left_label_mobject = cast(Text, panel_info["left"]["label"])
        center_label_mobject = cast(Text, panel_info["center"]["label"])
        right_label_mobject = cast(Text, panel_info["right"]["label"])

        left_label_target = Text("E[k(x,x')]", font_size=20, color=BLUE, weight=BOLD)
        center_label_target = Text("E[k(x,y)]", font_size=20, color=GREEN, weight=BOLD)
        right_label_target = Text("E[k(y,y')]", font_size=20, color=YELLOW, weight=BOLD)

        left_label_target.move_to(left_label_mobject.get_center())
        center_label_target.move_to(center_label_mobject.get_center())
        right_label_target.move_to(right_label_mobject.get_center())

        scene.play(
            Transform(left_label_mobject, left_label_target),
            Transform(center_label_mobject, center_label_target),
            Transform(right_label_mobject, right_label_target),
            run_time=1.4,
        )
        scene.wait(0.4)

        # Sub-labels for clarity on relationships
        left_sublabel = Text("Real-Real", font_size=14, color=BLUE)
        center_sublabel = Text("Real-Synthetic", font_size=14, color=GREEN)
        right_sublabel = Text("Synthetic-Synthetic", font_size=14, color=YELLOW)

        left_sublabel.next_to(left_label_mobject, DOWN, buff=0.2)
        center_sublabel.next_to(center_label_mobject, DOWN, buff=0.2)
        right_sublabel.next_to(right_label_mobject, DOWN, buff=0.2)

        scene.play(
            Write(left_sublabel),
            Write(center_sublabel),
            Write(right_sublabel),
            run_time=1.0,
        )
        scene.wait(0.4)

        # Pairwise distance visuals -------------------------------------------------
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
                        pair_records.append(
                            {
                                "start": start,
                                "end": end,
                                "distance": distance,
                                "kernel": kernel_val,
                            }
                        )
            else:
                for idx_a in range(len(positions_a)):
                    for idx_b in range(len(positions_b)):
                        start = positions_a[idx_a]
                        end = positions_b[idx_b]
                        distance = float(np.linalg.norm(start - end))
                        kernel_val = float(
                            self.mmd_calculator.kernel.compute(vectors_a[idx_a], vectors_b[idx_b])
                        )
                        pair_records.append(
                            {
                                "start": start,
                                "end": end,
                                "distance": distance,
                                "kernel": kernel_val,
                            }
                        )

            pair_records = pair_records[:6]

            original_color = circle.get_color()
            scene.play(circle.animate.set_stroke(color=color, width=4), run_time=0.4)

            lines = VGroup()
            for record in pair_records:
                line = Line(record["start"], record["end"], color=color, stroke_width=2, stroke_opacity=0.65)
                record["line"] = line
                lines.add(line)

            if lines:
                scene.play(
                    LaggedStart(*[Create(line) for line in lines], lag_ratio=0.1, run_time=1.2)
                )
            scene.play(circle.animate.set_stroke(color=original_color, width=2), run_time=0.3)
            for record in pair_records:
                cast(Line, record["line"]).set_stroke(opacity=0.45)
            scene.wait(0.45)

            panel_radius = float(panel_info[panel_key].get("radius", circle.radius))
            baseline_offset = max(0.55, 0.6 * panel_radius)
            baseline_y = circle.get_bottom()[1] - baseline_offset
            baseline = Line(
                np.array([circle.get_center()[0] - 0.9, baseline_y, 0.0]),
                np.array([circle.get_center()[0] + 0.9, baseline_y, 0.0]),
                color=color,
                stroke_width=2,
                stroke_opacity=0.6,
            )
            scene.play(Create(baseline), run_time=0.6)

            bar_width = 0.18
            bar_spacing = 0.06
            bar_max_height = 1.0
            max_distance = max((record["distance"] for record in pair_records), default=1.0)
            max_kernel = max((record["kernel"] for record in pair_records), default=1.0)

            bars = VGroup()
            distance_targets: List[Rectangle] = []
            kernel_targets: List[Rectangle] = []
            heat_dots = VGroup()

            for idx, record in enumerate(pair_records):
                bar = Rectangle(
                    width=bar_width,
                    height=0.02,
                    fill_color=color,
                    fill_opacity=0.7,
                    stroke_width=0,
                )
                offset = (idx - (len(pair_records) - 1) / 2) * (bar_width + bar_spacing)
                base_x = circle.get_center()[0] + offset
                bar.move_to(np.array([base_x, baseline_y + 0.01, 0.0]))
                bars.add(bar)

                distance_height = max(0.05, (record["distance"] / max_distance) * bar_max_height)
                distance_target = bar.copy()
                distance_target.stretch_to_fit_height(distance_height)
                distance_target.move_to(np.array([base_x, baseline_y + distance_height / 2, 0.0]))
                distance_targets.append(distance_target)

                kernel_height = max(0.05, record["kernel"] * bar_max_height)
                kernel_target = bar.copy()
                kernel_target.stretch_to_fit_height(kernel_height)
                kernel_target.move_to(np.array([base_x, baseline_y + kernel_height / 2, 0.0]))
                kernel_targets.append(kernel_target)

                midpoint = 0.5 * (record["start"] + record["end"])
                strength = record["kernel"] / max_kernel if max_kernel > 1e-6 else 0.0
                heat_color = interpolate_color(BLACK, color, strength)
                heat_dot = Dot(midpoint, radius=0.085, color=heat_color)
                heat_dot.set_fill(heat_color, opacity=0.82)
                heat_dot.set_stroke(width=0)
                heat_dot.set_z_index(-1)
                heat_dots.add(heat_dot)

            if bars:
                scene.play(
                    LaggedStart(
                        *[Transform(bar, target) for bar, target in zip(bars, distance_targets)],
                        lag_ratio=0.1,
                        run_time=1.2,
                    )
                )

            distance_label = Text("Pairwise distances", font_size=14, color=color)
            distance_label.next_to(baseline, DOWN, buff=0.2)
            kernel_label = Text("Kernel weights", font_size=14, color=color)
            kernel_label.next_to(baseline, DOWN, buff=0.2)
            scene.play(FadeIn(distance_label), run_time=0.6)
            existing_elements.add(distance_label)
            scene.wait(0.5)

            line_opacity_anims = [
                cast(Line, record["line"]).animate.set_stroke(opacity=0.25 + 0.6 * record["kernel"])
                for record in pair_records
            ]
            bar_kernel_transforms = [
                Transform(bar, target) for bar, target in zip(bars, kernel_targets)
            ]

            animations: List[Any] = []
            if bar_kernel_transforms:
                animations.append(
                    LaggedStart(*bar_kernel_transforms, lag_ratio=0.1, run_time=1.5)
                )
            if heat_dots:
                animations.append(LaggedStart(*[FadeIn(dot, scale=0.25) for dot in heat_dots], lag_ratio=0.08, run_time=1.0))
            animations.extend(line_opacity_anims)
            animations.append(FadeOut(distance_label))
            animations.append(FadeIn(kernel_label))
            scene.play(*animations)
            existing_elements.remove(distance_label)
            scene.wait(0.9)

            panel_baselines[panel_key] = {
                "baseline": baseline,
                "bars": bars,
                "kernel_label": kernel_label,
                "heatmap": heat_dots,
            }
            existing_elements.add(baseline, bars, heat_dots)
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

        scene.wait(0.8)
        scene.wait(0.4)

        # Kernel expectation values --------------------------------------------------
        mmd_squared, real_real_mean, synth_synth_mean, real_synth_mean = self.mmd_calculator.compute_mmd_squared(
            real_data,
            synthetic_data,
        )

        left_baseline_line = cast(Line, panel_baselines["left"]["baseline"])
        center_baseline_line = cast(Line, panel_baselines["center"]["baseline"])
        right_baseline_line = cast(Line, panel_baselines["right"]["baseline"])

        left_expectation = Text(f"E[k(x,x')] = {real_real_mean:.3f}", font_size=16, color=BLUE)
        left_expectation.next_to(left_baseline_line, DOWN, buff=0.4)

        center_expectation = Text(f"E[k(x,y)] = {real_synth_mean:.3f}", font_size=16, color=GREEN)
        center_expectation.next_to(center_baseline_line, DOWN, buff=0.4)

        right_expectation = Text(f"E[k(y,y')] = {synth_synth_mean:.3f}", font_size=16, color=YELLOW)
        right_expectation.next_to(right_baseline_line, DOWN, buff=0.4)

        scene.play(
            Write(left_expectation),
            Write(center_expectation),
            Write(right_expectation),
            run_time=1.2,
        )
        scene.wait(0.6)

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

        return step_counter, existing_elements, kernel_values

class FinalMMDStep:
    """Handles Step 4: Calculate and display final MMD result."""
    
    def __init__(self, mmd_calculator: MMDCalculator):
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
        
        # Update step label  
        new_step = Text("Step 4: Calculate Final MMD", font_size=24, color=YELLOW)
        new_step.to_edge(UP)
        scene.play(Transform(step_counter, new_step))
        
        expectation_labels_map: Optional[Dict[str, Text]] = None
        center_panel_circle: Optional[Circle] = None
        center_baseline_line: Optional[Line] = None
        expectation_stack: Optional[VGroup] = None

        # Calculate or reuse MMD components
        if kernel_values:
            real_real = float(kernel_values["real_real"])
            synth_synth = float(kernel_values["synth_synth"])
            real_synth = float(kernel_values["real_synth"])
            mmd_squared = float(kernel_values.get("mmd_squared", real_real + synth_synth - 2 * real_synth))
            if "expectation_labels" in kernel_values:
                expectation_labels_map = cast(Dict[str, Text], kernel_values["expectation_labels"])
            if "circles" in kernel_values:
                center_panel_circle = cast(Dict[str, Circle], kernel_values["circles"]).get("center")
            if "baselines" in kernel_values:
                center_baseline_line = cast(Dict[str, Line], kernel_values["baselines"]).get("center")
        else:
            mmd_squared, real_real, synth_synth, real_synth = self.mmd_calculator.compute_mmd_squared(
                real_data,
                synthetic_data,
            )
        
        # Show computation below the existing visualization
        computation_y = DOWN * 2.5
        
        # Gather existing expectation labels to center list if available
        if expectation_labels_map:
            left_label = expectation_labels_map.get("left")
            center_label = expectation_labels_map.get("center")
            right_label = expectation_labels_map.get("right")
            if left_label and center_label and right_label:
                expectation_stack = VGroup(left_label, center_label, right_label)
                scene.wait(0.3)
        else:
            # If labels are missing (e.g., direct call), recreate them centered
            regenerated_labels = VGroup(
                Text(f"E[k(x,x')] = {real_real:.3f}", font_size=16, color=BLUE),
                Text(f"E[k(x,y)] = {real_synth:.3f}", font_size=16, color=GREEN),
                Text(f"E[k(y,y')] = {synth_synth:.3f}", font_size=16, color=YELLOW),
            )
            regenerated_labels.arrange(DOWN, buff=0.25, aligned_edge=LEFT)
            if center_baseline_line:
                regenerated_labels.next_to(center_baseline_line, DOWN, buff=0.35)
                regenerated_labels.align_to(center_baseline_line, LEFT)
            elif center_panel_circle:
                regenerated_labels.next_to(center_panel_circle, DOWN, buff=0.35)
            else:
                regenerated_labels.move_to(DOWN * 1.3)
            scene.play(*[Write(label) for label in regenerated_labels], run_time=1.0)
            existing_elements.add(regenerated_labels)
            scene.wait(0.3)
            expectation_stack = regenerated_labels

        # Display step-by-step calculation beneath the list
        calc_lines = VGroup(
            Text(f"MMD² = {real_real:.3f} + {synth_synth:.3f} - 2×{real_synth:.3f}", font_size=16, color=WHITE),
            Text(f"MMD² = {mmd_squared:.4f}", font_size=18, color=RED, weight=BOLD),
        )

        calc_lines.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        if center_baseline_line:
            calc_lines.next_to(center_baseline_line, DOWN, buff=0.85)
            calc_lines.align_to(center_baseline_line, LEFT)
        elif center_panel_circle:
            calc_lines.next_to(center_panel_circle, DOWN, buff=1.1)
        else:
            calc_lines.move_to(computation_y + DOWN * 0.4)

        for line in calc_lines:
            scene.play(Write(line), run_time=0.8)
        
        # Final interpretation
        interpretation = Text(
            f"MMD = {np.sqrt(abs(mmd_squared)):.3f} " + 
            ("(Similar distributions)" if mmd_squared < 0.1 else "(Different distributions)"),
            font_size=16, color=GREEN if mmd_squared < 0.1 else RED
        )
        interpretation.next_to(calc_lines, DOWN, buff=0.4)
        scene.play(Write(interpretation), run_time=1.5)
        
        scene.wait(2)

# ============================================================================
# MAIN SCENE (Dependency Inversion + Composition)
# ============================================================================

class SOLIDMMDVisualization(Scene):
    """
    Main scene demonstrating MMD using SOLID principles.
    
    Dependencies are injected, making the class testable and extensible.
    """
    
    def __init__(self, 
                 data_generator: Optional[DataGenerator] = None,
                 kernel: Optional[KernelFunction] = None,
                 **kwargs):
        super().__init__(**kwargs)
        
        # Dependency Injection (Dependency Inversion Principle)
        self.data_generator = data_generator or GaussianDataGenerator()
        self.kernel = kernel or RBFKernel(sigma=0.8)
        self.mmd_calculator = MMDCalculator(self.kernel)
        
        # Animation steps (Strategy Pattern + Single Responsibility)
        self.steps = [
            IntroductionStep(),
            DataGenerationStep(self.data_generator),
            EmbeddingStep(),
            ThreePanelStep(self.mmd_calculator), 
            FinalMMDStep(self.mmd_calculator)
        ]
    
    def construct(self):
        """Execute all animation steps in sequence."""
        
        # Step 0: Introduction
        self.steps[0].execute(self)
        
        # Initialize step counter
        step_counter = Text("", font_size=24, color=YELLOW)
        step_counter.to_edge(UP)
        
        # Step 1: Data Generation  
        real_data, synthetic_data, step_counter = self.steps[1].execute(self, step_counter)
        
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
