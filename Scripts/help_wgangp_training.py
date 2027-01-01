"""Explain WGAN-GP training settings and generation-time compatibility without importing the worker."""

from Scripts.help_arguments import Note

_LAST = "Last value wins. "
_ORDER = (
    "CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting"
    " explicit CLI values."
)


def _objective(name: str, effect: str) -> Note:
    """Pair each optional generator loss with its CLI spelling, YAML key and shared activation constraints."""
    values = "Finite nonnegative float, dimensionless. YAML integer or float, excluding booleans"
    usage = (
        _LAST
        + "Zero disables this loss. Positive values require --fidelity-batch-size or its YAML equivalent."
        " Use up to 128 generated rows per selected class. Without eligible references the loss is inactive. "
    )
    return Note(
        (f"--{name}-fidelity-weight",), values, "0 (off)", usage + effect, f"training.{name}_fidelity_weight", _ORDER
    )


def _optimizer_notes() -> tuple[Note, ...]:
    """Distinguish critic update counts, shared Adam constraints and the gradient penalty coefficient."""
    beta = "Float from 0 inclusive to 1 exclusive, validated by Adam after parsing"
    return (
        Note(
            ("--critic_steps",),
            "Integer critic updates per generator update",
            "5",
            _LAST
            + "Use a positive count. Each update reuses the real minibatch with fresh generator noise."
            " The parser imposes no minimum. Zero or negative counts skip critic updates while generator updates"
            " still run.",
            "training.critic_steps",
            _ORDER,
        ),
        Note(
            ("--lr",),
            "Nonnegative floating-point learning rate",
            "0.0001",
            _LAST
            + "Use a finite value for both Adam optimizers. Negative rates fail at optimizer construction."
            " Zero prevents parameter updates but the training loop and optimizer state can still advance.",
            "training.lr",
            _ORDER,
        ),
        Note(
            ("--beta1",),
            beta,
            "0.5",
            _LAST + "Control first-moment decay for both Adam optimizers. Zero discards previous gradient averages.",
            "training.beta1",
            _ORDER,
        ),
        Note(
            ("--beta2",),
            beta,
            "0.9",
            _LAST
            + "Control second-moment decay for both Adam optimizers. Zero uses only the current squared gradient.",
            "training.beta2",
            _ORDER,
        ),
        Note(
            ("--lambda_gp",),
            "Floating-point loss coefficient, no parser bounds",
            "10.0",
            _LAST
            + "Use a finite nonnegative value. Weight the mean squared deviation of the interpolated gradient norm"
            " from one. Zero removes its contribution but still computes and checks the penalty. Negative values"
            " reverse its effect. gradient_penalty.epsilon (default 1e-12) stabilizes the norm independently.",
            "training.lambda_gp",
            _ORDER,
        ),
    )


def training_notes() -> tuple[Note, ...]:
    """Return WGAN-GP training controls in native order with effective batch sizes and checkpoint rules."""
    return (
        Note(
            ("--epochs",),
            "Integer total training epochs",
            "60",
            _LAST
            + "Use a positive target. Resume starts at the completed epoch count. A target at or below that count,"
            " including zero or negative values accepted by parsing, runs no further epochs. In both mode a lower"
            " recorded generator epoch can prevent reuse of existing output.",
            "training.epochs",
            "Trailing ARGS overrides Make EPOCHS then YAML then default. In gen mode a checkpoint with a positive"
            " epoch restores its saved total or falls back to its epoch, even over an explicit CLI target.",
        ),
        Note(
            ("--batch_size",),
            "Integer rows per adversarial minibatch, effective size from 2 through the usable source row count",
            "64 before scaling",
            _LAST
            + "An explicit value sets training.batch_size_cli_override and skips scaling. Otherwise CPU uses the"
            " configured size and CUDA multiplies it by twice the visible GPU count, capped at a multiplier of 8,"
            " even with --gpu pinning. Training rejects zero and drops an incomplete final batch."
            " Resume requires a compatible effective size.",
            "training.batch_size",
            _ORDER,
        ),
        Note(
            ("--fidelity-batch-size",),
            "Integer synthetic rows per selected class, 0 or 8 through 1024",
            "0 (historical minibatches)",
            _LAST
            + "Positive sizes rotate one eligible class per active objective per generator update, sharing rows"
            " for the same class. With available references, enabled correlation needs 16 rows and quantiles need"
            " 16 for training.class_sampler_policy balanced_batch or 32 for weighted_random. Smaller dedicated"
            " sizes fail these checks. Dedicated size and positive optional weights change checkpoint identity"
            " and default output names. Keep incompatible samples separate.",
            "training.fidelity_batch_size",
            _ORDER,
        ),
        _objective(
            "mmd",
            "Weight squared maximum mean discrepancy with Gaussian kernels. Match the encoded joint distribution"
            " against a fixed sample of up to 128 real rows per class. Each class needs at least 8 real rows.",
        ),
        _objective(
            "diversity",
            "Penalize a shortfall in average capped pairwise separation within a class. Share the distribution"
            " reference sample of 8 to 128 real rows per eligible class even when the MMD weight is zero.",
        ),
        _objective(
            "classification",
            "Encourage generated features to predict their conditioning label using a frozen logistic regression"
            " fitted on standardized encoded training rows. Requires at least two classes with 8 or more real rows"
            " each. Fit on up to 512 real rows per eligible class.",
        ),
        *_optimizer_notes(),
    )
