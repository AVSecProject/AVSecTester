"""CARLA recipe dataset with its scripted driving specifications and Scenic recipe generator.

``dataset`` defines the recipes and the dataset. ``scripted_driving`` holds the serializable
driving targets and maneuvers that recipe vehicles follow. ``scenic_scenarios`` samples Scenic
programs into recipes and needs the optional Scenic package.
"""

from .dataset import CarlaDataset, CarlaRecipe, PrescribedMotion


__all__ = ["CarlaDataset", "CarlaRecipe", "PrescribedMotion"]
