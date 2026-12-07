# Importing anything from `src` first applies the privacy hardening (see privacy.py).
from . import privacy as _privacy

_privacy.harden()
