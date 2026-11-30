"""Through cracks in spherical shells under membrane tension."""

from dataclasses import dataclass

from ._ordered import _ShellThroughCrack


@dataclass(frozen=True)
class SphereThroughCrack(_ShellThroughCrack):
    """TC06 meridional arc in a sphere under membrane tension, in mm."""

    _case = "TC06"
    _title = "TC06 · Sphere through crack"
