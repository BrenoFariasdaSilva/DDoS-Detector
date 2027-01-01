"""Describe WGAN-GP runtime options without probing devices, checkpoints or process state."""

from Scripts.help_arguments import Note

_ORDER = "Last value wins. CLI then YAML then built-in default."
_RESTORE = " In gen mode saved training settings override YAML and reject conflicting explicit CLI values."
_SWITCH = "Switch, YAML boolean"


def _make_switch(variable: str) -> str:
    """Explain how each WGAN-GP Make toggle adds a one-way training switch before ARGS."""
    return (
        f"Make {variable} defaults to empty. Any nonempty value including 0 adds the switch before ARGS."
        " Repeatable. Presence enables it over YAML. Omission preserves YAML. No inverse switch."
    )


def _execution_notes() -> tuple[Note, ...]:
    """Explain device selection, effective precision, compilation and experimental critic behavior."""
    return (
        Note(
            ("--force_cpu",),
            _SWITCH,
            "Off",
            "Repeatable. Run training and generation on CPU even with CUDA available. This disables automatic"
            " GPU batch scaling and BF16 autocast. Incompatible with primary critic training.",
            "wgangp.force_cpu",
            "CLI enables CPU execution over YAML. Omission preserves YAML. No inverse switch."
            " A supplied GPU index must pass validation before CPU selection.",
        ),
        Note(
            ("--gpu",),
            "Nonnegative integer visible CUDA index, zero-based. YAML null for automatic selection",
            "CUDA device 0 when available, otherwise CPU. Automatic multi-GPU training when unpinned",
            "Pin training and generation after CUDA_VISIBLE_DEVICES remapping. Unavailable indexes use"
            " GPU 0 or CPU without CUDA. Pinning disables DataParallel even on fallback. Automatic batch scaling"
            " still counts all visible GPUs on CUDA.",
            "wgangp.gpu",
            "Last value wins. CLI then YAML. After validation, --force_cpu takes priority over any index.",
        ),
        Note(
            ("--use_amp",),
            _SWITCH,
            "Off (FP32)",
            "Request generator training with BF16 autocast and no loss scaling. The critic and gradient penalty"
            " remain FP32. Without CUDA autocast or BF16 support on every active GPU, training falls back to FP32."
            " Checkpoint identity uses the effective setting.",
            "training.use_amp",
            _make_switch("USE_AMP") + _RESTORE,
        ),
        Note(
            ("--compile",),
            _SWITCH,
            "Off",
            "Request torch.compile in reduce-overhead mode for the generator then the critic during training."
            " Skip both when the generator uses DataParallel. Setup errors warn and continue with any successful"
            " compilation retained. Later execution failures can still stop training.",
            "training.compile",
            _make_switch("COMPILE"),
        ),
        Note(
            ("--critic-execution",),
            "Lowercase legacy or primary",
            "legacy",
            "Legacy distributes both models with DataParallel in automatic multi-GPU training. Primary"
            " keeps the critic on the primary GPU and distributes the generator with the same global batch."
            " Requires multiple visible CUDA GPUs without --gpu or forced CPU. This changes checkpoint identity."
            " Verify numerical behavior and sample quality before use.",
            "training.critic_execution",
            _ORDER + _RESTORE,
        ),
        Note(
            ("--coalesce-critic-forwards",),
            _SWITCH,
            "Off",
            "Experimental. Score real and generated inputs in one critic call with a shared label embedding and"
            " separate network passes. Gradient penalty remains separate. Reduction grouping can change, so"
            " enabling this changes checkpoint identity. Benchmark and validate quality.",
            "training.coalesce_critic_forwards",
            "Last positive or --no-coalesce-critic-forwards switch wins over YAML." + _RESTORE,
        ),
    )


def runtime_notes() -> tuple[Note, ...]:
    """Return the ordered WGAN-GP seed, interval, device, critic and fresh-training controls."""
    return (
        Note(
            ("--seed",),
            "Integer from 0 through 4294967295 for NumPy seeding",
            "42",
            "Seed Python, NumPy and PyTorch for training. Reseed before generation. Allow for sampling"
            " offsets such as 731 near the upper bound. Training resume restores saved random states."
            " CUDA continuation with saved GPU states requires matching visible device counts."
            " A seed alone cannot guarantee identical results across hardware.",
            "wgangp.seed",
            _ORDER + _RESTORE,
        ),
        Note(
            ("--save_every",),
            "Integer interval in epochs, use a positive value",
            "5",
            "Attempt a generator and critic checkpoint pair at each multiple and the final epoch. Keep numbered"
            " pairs and refresh the latest generator weights. Zero fails the modulo check. Negative intervals"
            " match the same multiples as their magnitude. The disk guard can skip saving when free space on the"
            " working filesystem is below 1.1 times the measured dataset size. Verify both files before resuming.",
            "training.save_every",
            _ORDER,
        ),
        Note(
            ("--log_interval",),
            "Integer interval in training minibatches, use a positive value",
            "50",
            "Sample losses at global step 0 and each multiple, retaining the step count on resume."
            " Zero fails the modulo check. Negative intervals behave like their magnitude."
            " Progress refresh uses training.progress_description_interval separately (default 25 batches).",
            "training.log_interval",
            _ORDER,
        ),
        Note(
            ("--sample_batch",),
            "Nonnegative integer rows",
            "16",
            "Allocate fixed noise and random labels at training setup. Zero creates empty tensors."
            " Negative sizes fail allocation. This consumes random draws and can change training even though"
            " these tensors are unused in the loop. It does not set --batch_size or --n_samples.",
            "training.sample_batch",
            _ORDER,
        ),
        *_execution_notes(),
        Note(
            ("--from_scratch",),
            _SWITCH,
            "Off, resume compatible training checkpoints when present",
            "Skip training resume and disable OOM supervision in train and both modes. Existing output checks"
            " can still skip both-mode work. This does not force regeneration or remove prior checkpoints."
            " Use a fresh location. Same-epoch saves can overwrite files and both mode can select an existing"
            " checkpoint if saving fails. gen still requires a checkpoint and retains its own retry rules.",
            "wgangp.from_scratch",
            _make_switch("FROM_SCRATCH"),
        ),
    )
