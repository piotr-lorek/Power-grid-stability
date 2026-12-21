"""Labels shared across the package. Each is defined once, here."""

from __future__ import annotations

CLASS_NAMES: dict[int, str] = {0: "stable", 1: "unstable"}
UNCERTAIN = "uncertain"    # expert output when no rule fires or the fired rules conflict
REVIEW = "review"          # hybrid final label for a case passed to a human

# Appended to every "frozen file differs" error.
FROZEN_HINT = ("Frozen results are never overwritten. To run with other settings, use "
               "--output-dir DIR (a fresh folder) or delete the frozen files on purpose. "
               "Library versions other than those in requirements.txt can also cause this, "
               "because they retrain different weights.")
