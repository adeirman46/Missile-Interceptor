"""
Missile Guidance Package

Proportional Navigation (PN) guidance implementation with tunable parameters.
Based on theory from MISSILE_GNC.pdf and MATLAB reference.
"""

from .pn_guidance import PNGuidance, PNGuidanceParams, GuidanceLaw
from .guidance_interface import GuidanceInterface

__all__ = [
    'PNGuidance',
    'PNGuidanceParams', 
    'GuidanceLaw',
    'GuidanceInterface'
]
