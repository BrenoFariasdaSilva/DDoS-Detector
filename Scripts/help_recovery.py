"""Describe shared parser options without inspecting a working configuration."""

from collections.abc import Callable
from dataclasses import replace

from Scripts.help_arguments import Note


def provenance_notes() -> tuple[Note, ...]:
    """Describe the four producer controls resolved by utils.provenance_options."""
    priority = "CLI overrides provenance YAML, then the built-in default."
    return (
        Note(
            ("--enable-provenance",),
            "Switch, YAML boolean",
            "Enabled",
            "Repeatable. Record optional evidence.",
            "provenance.enabled",
            priority,
        ),
        Note(
            ("--disable-provenance",),
            "Switch, YAML boolean",
            "Recording enabled",
            "Repeatable. Skip optional recording without disabling checkpoint checks.",
            "provenance.enabled",
            priority,
        ),
        Note(
            ("--provenance-dir",),
            "Nonblank path without NUL. YAML null selects the default.",
            "~/.local/state/ddos-detector/provenance",
            "Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.",
            "provenance.directory",
            priority,
        ),
        Note(
            ("--provenance-policy",),
            "String, compatibility or strict",
            "compatibility",
            "Last value wins. Use strict when reading artifacts requires matching evidence.",
            "provenance.policy",
            priority,
        ),
    )


def recovery_notes(script: str) -> tuple[Note, ...]:
    """Supply notes for add_oom_recovery_arguments with the supervisor's script key.

    Use only for reviewed non-stacking launchers. Describe the resolved policy
    for YAML input. Each caller must explain its own configuration discovery,
    eligibility checks and any limits on supervision in the operation page.
    """
    if not script.isidentifier() or not script.isascii() or script == "stacking":
        raise ValueError("expected a script key with standard recovery precedence")
    priority = f"CLI overrides {script}, then execution, then the built-in default."

    def retry(flag: str, key: str, values: str, default: str, usage: str) -> Note:
        """Pair a restart option with its script and shared YAML keys."""
        return Note(
            (flag,),
            values,
            default,
            usage,
            f"{script}.oom_recovery.{key} or execution.oom_recovery.{key}",
            priority,
        )

    return (_boot_note(script), *provenance_notes(), *_retry_notes(retry))


def _boot_note(script: str, usage: str = "") -> Note:
    """Combine common boot policy constraints with optional launcher eligibility details."""
    return Note(
        ("--boot-recovery",),
        "String, auto, enabled or disabled",
        "auto",
        "Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery."
        " Boot recovery requires a supported Linux launch."
        + usage,
        f"{script}.boot_recovery.policy or execution.boot_recovery.policy",
        f"CLI overrides {script}, then execution, then the built-in default.",
    )


def _retry_notes(retry: Callable[[str, str, str, str, str], Note]) -> tuple[Note, ...]:
    """Apply a launcher's YAML and precedence rules to the six ordered OOM controls."""
    switch = "Switch, YAML boolean"
    enabled = "Enabled for confirmed OOM. Primary-process supervision requires POSIX."
    seconds = "Finite number of seconds >= 0"
    last = "Last value wins."
    return (
        retry(
            "--auto-restart-on-oom", "enabled", switch, enabled, "Repeatable. Ordinary errors do not trigger retries."
        ),
        retry("--no-auto-restart-on-oom", "enabled", switch, enabled, "Repeatable. Disable automatic OOM retries."),
        retry(
            "--oom-max-restart-attempts", "max_restart_attempts", "Integer >= 0", "3", last + " Count extra launches."
        ),
        retry("--oom-restart-delay", "restart_delay_seconds", seconds, "10 seconds", last + " Zero skips the delay."),
        retry("--oom-restart-backoff-factor", "backoff_factor", "Finite multiplier >= 1", "2", last),
        retry("--oom-restart-max-delay", "max_restart_delay_seconds", seconds, "300 seconds", last + " Cap each wait."),
    )


def stacking_recovery_notes() -> tuple[Note, ...]:
    """Describe Stacking startup, recording and worker recovery without inspecting the launch environment."""
    boot = _boot_note(
        "stacking",
        " Enabled can request boot recovery even with OOM retries off. Boot has a separate attempt budget. Normal"
        " startup checks recovery before full parsing using --config or config.yaml beside stacking.py. Exact -h or"
        " --help, --cache-statistics-only, --prune-completed-models and cache recovery (--cache-recovery-only or"
        " execution.cache_recovery_only true) bypass supervision and optional recording. Maintenance and cache recovery"
        " still merge settings and validate OOM limits.",
    )
    recording = {
        "--enable-provenance": " Normal worker startup records on POSIX before full parsing.",
        "--disable-provenance": " Artifact policy still applies.",
        "--provenance-dir": " An explicit path is validated even when recording is disabled.",
        "--provenance-policy": (
            " Strict rejects unverified HPO destination holdouts and StackingClassifier runs with tuned parameters"
            " even when recording is disabled."
        ),
    }

    def retry(flag: str, key: str, values: str, default: str, usage: str) -> Note:
        """Resolve the two legacy Stacking exceptions separately from ordinary timing controls."""
        nested = f"stacking.oom_recovery.{key}"
        shared = f"execution.oom_recovery.{key}"
        if key == "enabled":
            yaml = f"{nested} or stacking.auto_restart_on_oom"
            priority = (
                "CLI including explicit false, then stacking.oom_recovery.enabled, then stacking.auto_restart_on_oom,"
                " then true. Stacking ignores execution.oom_recovery.enabled. The worker writes an explicit CLI"
                " switch to both Stacking keys. Status displays can reflect the legacy value alone."
            )
            if flag == "--auto-restart-on-oom":
                usage += (
                    " Persistent feature-worker recovery requires attributable OOM evidence and an exact skip"
                    " rule. Multiple selected runs prevent this worker restart."
                )
        elif key == "max_restart_attempts":
            yaml = f"{nested}, stacking.oom_max_restart_attempts or {shared}"
            priority = "CLI, then the listed YAML keys in order, then the default."
            usage += " Zero leaves supervision enabled when requested but permits no extra OOM launches."
        else:
            yaml = f"{nested} or {shared}"
            priority = "CLI overrides stacking, then execution, then the built-in default."
            if key == "backoff_factor":
                usage += " Multiply the initial delay by this factor for each retry after the first, up to the cap."
        return Note((flag,), values, default, usage, yaml, priority)

    return (
        boot,
        *(replace(note, usage=note.usage + recording[note.key[0]]) for note in provenance_notes()),
        *_retry_notes(retry),
    )
