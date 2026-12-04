"""Configuration for the independent 2-left/2-right fractal pivot pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PivotConfig:
    """Fractal pivot parameters.

    The baseline is deliberately strict: a pivot high must be greater than every
    candle in its left and right windows, and a pivot low must be lower than all
    of them.  Equality never qualifies as a pivot.
    """

    left: int = 2
    right: int = 2
    equality_tolerance: float = 0.0
    strict: bool = True

    def __post_init__(self) -> None:
        if int(self.left) != self.left or self.left < 1:
            raise ValueError("left must be an integer >= 1")
        if int(self.right) != self.right or self.right < 1:
            raise ValueError("right must be an integer >= 1")
        if float(self.equality_tolerance) < 0:
            raise ValueError("equality_tolerance must be >= 0")
        if not self.strict:
            raise ValueError("this baseline supports strict pivots only")

    @property
    def window_bars(self) -> int:
        return int(self.left) + int(self.right) + 1

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.update(
            {
                "method": "fractal_pivot",
                "pivot_high": "high[i] > high[i-k] and high[i] > high[i+k] "
                "for every k in 1..left and 1..right",
                "pivot_low": "low[i] < low[i-k] and low[i] < low[i+k] "
                "for every k in 1..left and 1..right",
                "comparison": "strict",
                "confirmation": "candle i+right fully completed",
                "dual_pivot_policy": "raw pivot only; excluded from the "
                "alternating structural sequence",
                "same_type_policy": "retain the most extreme candidate in a run "
                "of consecutive same-type pivots; keep the earlier candidate on "
                "an exact extreme tie",
            }
        )
        return data
