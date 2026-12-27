"""Legacy dataset path resolution with caller-owned diagnostics and callbacks.

This intentionally preserves the existing first-match rename behavior; it is
not a read-only path checker. Callers supply their original source file so
repository-relative searches do not become relative to the utils directory.
"""

import os
from collections.abc import Callable
from typing import Any


def resolve_entry_with_trailing_space(
    current_path: str,
    entry: str,
    stripped_part: str,
    *,
    verbose_output: Callable[..., Any],
    colors: Any,
    style: Any,
) -> str:
    """Resolve a matched entry and retain historical rename semantics."""
    try:
        resolved = os.path.join(current_path, entry)
        if entry != stripped_part:
            corrected = os.path.join(current_path, stripped_part)
            try:
                os.rename(resolved, corrected)
                verbose_output(
                    true_string=(
                        f'{colors.GREEN}Renamed: {colors.CYAN}{resolved}'
                        f'{colors.GREEN} -> {colors.CYAN}{corrected}'
                        f'{style.RESET_ALL}'
                    )
                )
                resolved = corrected
            except Exception:
                verbose_output(true_string=f'{colors.RED}Failed to rename: {colors.CYAN}{resolved}{style.RESET_ALL}')
        return resolved
    except Exception:
        return os.path.join(current_path, entry)


def resolve_full_trailing_space_path(
    filepath: str,
    *,
    verbose_output: Callable[..., Any],
    colors: Any,
    style: Any,
    resolve_entry_with_trailing_space: Callable[[str, str, str], str],
) -> str:
    """Walk path components, resolving names that differ in whitespace."""
    try:
        verbose_output(
            true_string=(
                f'{colors.GREEN}Resolving full trailing space path for: {colors.CYAN}{filepath}{style.RESET_ALL}'
            )
        )
        if not isinstance(filepath, str) or not filepath:
            verbose_output(
                true_string=f'{colors.YELLOW}Invalid filepath provided, skipping resolution.{style.RESET_ALL}'
            )
            return filepath
        filepath = os.path.expanduser(filepath)
        parts = filepath.split(os.sep)
        if not parts:
            return filepath
        if filepath.startswith(os.sep):
            current_path = os.sep
            parts = parts[1:]
        else:
            current_path = parts[0] if parts[0] else os.getcwd()
            parts = parts[1:] if parts[0] else parts
        for part in parts:
            if part == '':
                continue
            try:
                entries = os.listdir(current_path) if os.path.isdir(current_path) else []
            except Exception:
                verbose_output(
                    true_string=f'{colors.RED}Failed to list directory: {colors.CYAN}{current_path}{style.RESET_ALL}'
                )
                return filepath
            stripped_part = part.strip()
            match_found = False
            for entry in entries:
                try:
                    if entry.strip() == stripped_part:
                        current_path = resolve_entry_with_trailing_space(current_path, entry, stripped_part)
                        match_found = True
                        break
                except Exception:
                    continue
            if not match_found:
                verbose_output(true_string=f'{colors.YELLOW}No match for segment: {colors.CYAN}{part}{style.RESET_ALL}')
                return filepath
        return current_path
    except Exception:
        verbose_output(true_string=f'{colors.RED}Error resolving full path: {colors.CYAN}{filepath}{style.RESET_ALL}')
        return filepath


def verify_filepath_exists(
    filepath: Any,
    *,
    source_file: str,
    verbose_output: Callable[..., Any],
    colors: Any,
    style: Any,
    resolve_full_trailing_space_path: Callable[[str], str],
) -> bool:
    """Check direct, normalized, repository-relative and repaired paths."""
    verbose_output(
        f'{colors.GREEN}Verifying if the file or folder exists at the path: {colors.CYAN}{filepath}{style.RESET_ALL}'
    )
    if not isinstance(filepath, str) or not filepath.strip():
        verbose_output(
            true_string=f'{colors.YELLOW}Invalid filepath provided, skipping existence verification.{style.RESET_ALL}'
        )
        return False
    if os.path.exists(filepath):
        return True
    candidate = str(filepath).strip()
    if (candidate.startswith("'") and candidate.endswith("'")) or (
        candidate.startswith('"') and candidate.endswith('"')
    ):
        candidate = candidate[1:-1].strip()
    candidate = os.path.expanduser(candidate)
    candidate = os.path.normpath(candidate)
    if os.path.exists(candidate):
        return True
    repo_dir = os.path.dirname(os.path.abspath(source_file))
    cwd = os.getcwd()
    alt = candidate.lstrip(os.sep) if candidate.startswith(os.sep) else candidate
    repo_candidate = os.path.join(repo_dir, alt)
    cwd_candidate = os.path.join(cwd, alt)
    for path_variant in (repo_candidate, cwd_candidate):
        try:
            normalized_variant = os.path.normpath(path_variant)
            if os.path.exists(normalized_variant):
                return True
        except Exception:
            continue
    try:
        abs_candidate = os.path.abspath(candidate)
        if os.path.exists(abs_candidate):
            return True
    except Exception:
        pass
    for path_variant in (candidate, repo_candidate, cwd_candidate):
        try:
            resolved = resolve_full_trailing_space_path(path_variant)
            if resolved != path_variant and os.path.exists(resolved):
                verbose_output(
                    f'{colors.YELLOW}Resolved trailing space mismatch: '
                    f'{colors.CYAN}{path_variant}{colors.YELLOW} -> '
                    f'{colors.CYAN}{resolved}{style.RESET_ALL}'
                )
                return True
        except Exception:
            continue
    return False


def verify_env_file(script_file: str, path_type, output, colors, style) -> bool:
    """Verify only existence of the caller-adjacent .env; never read credentials."""
    if os.environ.get('DDOS_NOTIFICATIONS_DISABLED') == '1':
        return False
    env_path = path_type(script_file).parent / ".env"
    try:
        present = env_path.exists()
    except OSError:
        output('Telegram provider check unavailable. Check .env permissions. Experiment continues.')
        return False
    if not present:
        output(
            f"{colors.CYAN}.env{colors.YELLOW} file not found at "
            f"{colors.CYAN}{env_path}{colors.YELLOW}. Telegram messages may not be sent.{style.RESET_ALL}"
        )
        return False
    return True
