"""Programs that only run in motion, image after image. `programs/display.py` launches them."""

from programs.motion import film, slug

MOTION = {"film": film, "slug": slug}  # each module has ABOUT
