from collections import defaultdict
from contextlib import contextmanager
import sys
from time import perf_counter
from typing import Iterator

_TIMINGS: dict[str, float] = defaultdict(float)
_COUNTS: dict[str, int] = defaultdict(int)


@contextmanager
def timed(label: str) -> Iterator[None]:
    t0 = perf_counter()
    try:
        yield
    finally:
        dt = perf_counter() - t0
        _TIMINGS[label] += dt
        _COUNTS[label] += 1


def get_timings() -> dict[str, float]:
    return dict(_TIMINGS)


def get_counts() -> dict[str, int]:
    return dict(_COUNTS)


def record_timing(label: str, elapsed_seconds: float) -> None:
    """Record a duration measured by an external clock, such as CUDA events."""
    _TIMINGS[label] += float(elapsed_seconds)
    _COUNTS[label] += 1


def reset_timings() -> None:
    _TIMINGS.clear()
    _COUNTS.clear()


def print_timings(sort: bool = True) -> None:
    items = list(_TIMINGS.items())
    if sort:
        items.sort(key=lambda x: x[1], reverse=True)

    lines = ["", "Timing summary:"]
    for label, total in items:
        count = _COUNTS[label]
        avg = total / count if count else 0.0
        lines.append(
            f"{label:30s} total={total:10.6f}s  "
            f"count={count:4d}  avg={avg:10.6f}s"
        )
    print("\n".join(lines), file=sys.stdout, flush=True)
