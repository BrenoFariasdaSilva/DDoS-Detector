"""Publication outputs from explicitly selected analytical tables and figures."""


def latex_table(frame):
    """Escape LaTeX control characters in labels and values; omit dataframe index."""
    return frame.to_latex(index=False, escape=True, na_rep="--").encode("utf-8")


def figure_bytes(figure, format_name):
    """Generate static figure bytes without writing to experiment directories."""
    if format_name not in {"png", "svg", "pdf"}:
        raise ValueError("Unsupported figure format")
    return figure.to_image(
        format=format_name,
        width=1400,
        height=900,
        scale=2 if format_name == "png" else 1,
    )
