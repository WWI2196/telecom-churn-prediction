"""Visualization modules for EDA and model performance."""

from .eda_plots import EDAVisualizer
from .model_performance import ModelPerformanceVisualizer

__all__ = ["EDAVisualizer", "ModelPerformanceVisualizer"]


# Convenience function to regenerate all figures
def regenerate_all_figures():
    """
    Regenerate all report figures.
    
    Usage:
        from visualization import regenerate_all_figures
        regenerate_all_figures()
    """
    import sys
    from pathlib import Path
    
    # Import from parent src directory
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from regenerate_figures import FigureGenerator
    
    generator = FigureGenerator()
    generator.generate_all()

