"""Collect WGAN-GP argument contracts without starting the worker or loading configuration."""

from Scripts.help_arguments import Note
from Scripts.help_recovery import recovery_notes
from Scripts.help_wgangp_data import data_notes
from Scripts.help_wgangp_inputs import input_notes
from Scripts.help_wgangp_model import model_notes
from Scripts.help_wgangp_quality import quality_notes
from Scripts.help_wgangp_runtime import runtime_notes
from Scripts.help_wgangp_sampling import sampling_notes
from Scripts.help_wgangp_training import training_notes


def wgangp_notes() -> tuple[Note, ...]:
    """Return one note per native action, with shared recovery controls immediately after help."""
    help_note, *inputs = input_notes()
    return (
        help_note,
        *recovery_notes("wgangp"),
        *inputs,
        *training_notes(),
        *runtime_notes(),
        *model_notes(),
        *sampling_notes(),
        *quality_notes(),
        *data_notes(),
    )
