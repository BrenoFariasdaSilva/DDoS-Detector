"""Bound display work without changing analytical observations."""


def page_slice(frame, page, size):
    """Return a deterministic page of the complete result."""
    if page < 1 or size < 1:
        raise ValueError("Page and size must be positive")
    return frame.iloc[(page - 1) * size : page * size]


def plot_sample(frame, limit):
    """Evenly sample ordered observations, retaining endpoints when possible."""
    if limit < 1:
        raise ValueError("Plot limit must be positive")
    if len(frame) <= limit:
        return frame
    if limit == 1:
        return frame.tail(1)
    return frame.iloc[[i * (len(frame) - 1) // (limit - 1) for i in range(limit)]]
