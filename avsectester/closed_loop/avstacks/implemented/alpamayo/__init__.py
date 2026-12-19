"""Alpamayo camera policy and its teacher-forced reasoning-logit scorer.

``stack`` adapts the installed AlpaSim model. ``reasoning`` holds the white-box scorer, which
``alpamayo_driving_adapter`` imports when it binds.
"""

from .stack import ALPASIM_CAMERA_IDS, AlpamayoAVStack, alpamayo_driving_adapter


__all__ = ["ALPASIM_CAMERA_IDS", "AlpamayoAVStack", "alpamayo_driving_adapter"]
