"""Shared CIC flow-domain rules for training, generation and artifact validation."""

from typing import Any

import numpy as np


def is_discrete_flow_feature(name: Any) -> bool:
    """Identify CIC flow fields that must be selected from observed discrete domains.

    :param name: Original flow feature column name.
    :return: Whether the column is a discrete-valued flow field.
    """

    column = str(name).strip().lower()  # Normalize original CIC feature naming.
    if column in {
        "source port",
        "destination port",
        "protocol",
        "inbound",
        "act_data_pkt_fwd",
        "min_seg_size_forward",
        "down/up ratio",
        "fwd psh flags",
        "bwd psh flags",
        "fwd urg flags",
        "bwd urg flags",
        "init_win_bytes_forward",
        "init_win_bytes_backward",
    }:  # Identify known integer and categorical fields.
        return True  # Preserve empirical discrete support.
    return "flag count" in column or column in {
        "total fwd packets",
        "total backward packets",
        "subflow fwd packets",
        "subflow bwd packets",
        "total length of fwd packets",
        "total length of bwd packets",
        "fwd header length",
        "fwd header length.1",
        "bwd header length",
    }  # Preserve count and packet-length integer semantics.


def flow_feature_invalid_mask(name: Any, values: Any) -> np.ndarray:
    """Return the exact CIC flow-domain violations used by both decoding and quality validation.

    The header-length fields must be nonnegative even when a source CSV or old
    V3 checkpoint contains negative CICFlowMeter artifacts. Discrete decoding may
    select only domain-valid values actually observed for the corresponding class.
    Signed init-window byte sentinels remain intentionally permitted.
    """

    feature = str(name).strip().lower()
    numbers = np.asarray(values, dtype=np.float64)
    invalid = ~np.isfinite(numbers)
    port = feature in {"source port", "destination port"}
    protocol = feature == "protocol"
    binary = feature in {"inbound", "fwd psh flags", "bwd psh flags", "fwd urg flags", "bwd urg flags"}
    integral = is_discrete_flow_feature(feature) and feature not in {
        "init_win_bytes_forward",
        "init_win_bytes_backward",
    }
    nonnegative = (
        (
            "count" in feature
            or "packets" in feature
            or "bytes" in feature
            or "length" in feature
            or "duration" in feature
            or "iat" in feature
            or "flag" in feature
            or "size" in feature
            or "/s" in feature
        )
        and not feature.startswith("init_win_bytes")
        and feature != "min_seg_size_forward"
    )
    if nonnegative or port or protocol or binary:
        invalid |= numbers < 0
    if feature == "down/up ratio":
        invalid |= numbers < 0
    if port:
        invalid |= numbers > 65535
    if protocol:
        invalid |= numbers > 255
    if integral:
        finite = np.where(invalid, 0.0, numbers)
        invalid |= np.abs(finite - np.rint(finite)) > 1e-5
    if binary:
        invalid |= (numbers != 0) & (numbers != 1)
    return invalid
