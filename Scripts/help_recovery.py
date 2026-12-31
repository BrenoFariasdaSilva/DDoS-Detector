"""Describe shared parser options without inspecting a working configuration."""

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
    boot = Note(
        ("--boot-recovery",),
        "String, auto, enabled or disabled",
        "auto",
        "Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery."
        " Boot recovery requires a supported Linux launch.",
        f"{script}.boot_recovery.policy or execution.boot_recovery.policy",
        priority,
    )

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

    switch = "Switch, YAML boolean"
    enabled = "Enabled for confirmed OOM. Primary-process supervision requires POSIX."
    seconds = "Finite number of seconds >= 0"
    last = "Last value wins."
    return (
        boot,
        *provenance_notes(),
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
