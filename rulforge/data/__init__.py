"""Trajectory inputs and configurable bearing feature extraction."""
from .features import FeatureExtractor
from .partitions import SensorPartitions
from .trajectory_metadata import TrajectoryMetadata
from .survival import SurvivalTarget

__all__ = ["FeatureExtractor", "SensorPartitions", "SurvivalTarget", "TrajectoryMetadata"]
