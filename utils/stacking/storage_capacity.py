"""Read-only storage evidence for Stacking admission. Never create a probe file."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys

import psutil


def _limits(device: str, group: bool, identity: int) -> tuple[int | None, int | None]:
    """Linux Q_GETQUOTA for the calling user or the group that would own a new file.

    dqb_b*limit is in 1024-byte blocks. dqb_curspace is in bytes.
    Respect soft limits immediately, without depending on a grace period.
    """
    import ctypes

    class Quota(ctypes.Structure):
        _fields_ = [
            ("hard", ctypes.c_uint64),
            ("soft", ctypes.c_uint64),
            ("used", ctypes.c_uint64),
            ("ihard", ctypes.c_uint64),
            ("isoft", ctypes.c_uint64),
            ("files", ctypes.c_uint64),
            ("btime", ctypes.c_uint64),
            ("itime", ctypes.c_uint64),
            ("valid", ctypes.c_uint32),
        ]

    def remaining(hard, soft, used, unit):
        cap = min((n for n in (hard, soft) if n), default=None)
        return max(0, cap * unit - used) if cap is not None else None

    record = Quota()
    read = ctypes.CDLL(None).quotactl
    read.argtypes = [ctypes.c_uint, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(Quota)]
    command = (0x800007 << 8) | int(group)
    if read(command, os.fsencode(device), identity, ctypes.byref(record)) != 0 or record.valid & 15 != 15:
        raise OSError("Cannot verify active disk quota")
    return remaining(record.hard, record.soft, record.used, 1024), remaining(
        record.ihard, record.isoft, record.files, 1
    )


def constrain(directory: Path, free: int) -> dict:
    """Honor visible block and inode limits. Unknown project quotas cannot authorize a write."""
    if not hasattr(os, "statvfs"):
        return {"free_bytes": free, "free_inodes": None, "quota": "unavailable"}
    info = os.statvfs(directory)
    free = min(free, max(0, info.f_bavail * info.f_frsize))
    files = max(0, info.f_favail) if info.f_files else None
    if info.f_flag & os.ST_RDONLY or not os.access(directory, os.W_OK | os.X_OK):
        return {"free_bytes": 0, "free_inodes": 0, "quota": "read_only"}
    quota = "statvfs_only"
    if sys.platform == "linux":
        try:
            mount = max(
                (p for p in psutil.disk_partitions(all=True) if directory.is_relative_to(p.mountpoint)),
                key=lambda p: len(p.mountpoint),
                default=None,
            )
            if mount is not None:
                options = {x.partition("=")[0] for x in mount.opts.split(",")}
                if options & {"prjquota", "pquota"}:
                    raise OSError("Project quota unknown")
                user = options & {"usrquota", "usrjquota", "uquota", "quota"}
                group = options & {"grpquota", "grpjquota", "gquota"}
                if user or group:
                    attrs = directory.stat()
                    gid = attrs.st_gid if attrs.st_mode & stat.S_ISGID else os.getegid()
                    for is_group, active, owner in ((False, user, os.geteuid()), (True, group, gid)):
                        if active:
                            space, inodes = _limits(mount.device, is_group, owner)
                            if space is not None:
                                free = min(free, space)
                            if inodes is not None:
                                files = min(files, inodes) if files is not None else inodes
                    quota = "verified"
        except (OSError, AttributeError, psutil.Error, ValueError):
            return {"free_bytes": 0, "free_inodes": 0, "quota": "unverified"}
    return {"free_bytes": free, "free_inodes": files, "quota": quota}


def inode_demand(details: dict, scratch: int, output: int) -> tuple[int, int]:
    """Known new files and owned directories. Auxiliary outputs can require more."""
    # A split directory, two partitions, bundle and optional metadata, an active-ratio directory,
    # train/test, labels and optionally a position index.
    preparation = details.get("phase") != "fit"
    count = 0
    if preparation and details.get("pca_replay_bytes"):
        count += 1
    if preparation and details.get("split_disk_bytes"):
        count += 5
    if preparation and details.get("ratio_disk_bytes"):
        count += 5
    if preparation and details.get("spill_disk_bytes"):
        # Each spill owns a fresh directory and two partition files.
        count += 3 * max(1, sum(bool(details.get(k)) for k in ("source_spill_bytes", "selected_spill_bytes")))
    if details.get("phase") != "prepare":
        # The archive has a private directory and file; the optional cast owns two arrays and a directory.
        if details.get("forest_archive_bytes"):
            count += 2
        if details.get("forest_cast_disk_bytes"):
            count += 3
    # Atomic publication plus CSV and its backup. Existing files already
    # occupy inodes, but temporary siblings need fresh ones before replacement.
    return (max(1, count) if scratch else 0, 3 if output else 0)
