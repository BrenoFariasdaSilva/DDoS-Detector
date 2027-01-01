"""Describe WGAN-GP model dimensions and checkpoint constraints without constructing either network."""

from Scripts.help_arguments import Note

_LAST = "Last value wins. "
_WIDTHS = "One or more space-separated integer layer widths, YAML list"
_SLOPE = "Dimensionless float. Use a finite nonnegative slope"
_ORDER = (
    "CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings"
    " override YAML and reject conflicting explicit CLI values."
)
_LAYERS = (
    "The last list replaces the entire earlier list. Specify positive widths in input-to-output order."
    " The parser checks integer syntax only. Negative dimensions fail construction and zero widths can"
    " collapse the model. YAML null uses the constructor defaults and an empty YAML list skips hidden layers. "
)
_ACTIVATION = (
    _LAST
    + "Zero gives ReLU behavior and one gives the identity. The parser imposes no bounds."
    " Negative slopes can fail during backpropagation with in-place LeakyReLU. "
)


def _generator_notes() -> tuple[Note, ...]:
    """Trace the generator's noise, label embedding, hidden stack and residual path to the effective model."""
    return (
        Note(
            ("--latent_dim",),
            "Integer noise coordinates per row",
            "100",
            _LAST
            + "Use a positive width for standard normal noise in training and generation. The generator"
            " concatenates each noise vector with the class embedding. Zero removes the noise input."
            " Negative dimensions fail tensor allocation after parsing.",
            "generator.latent_dim",
            _ORDER,
        ),
        Note(
            ("--g_hidden",),
            _WIDTHS,
            "256 512",
            _LAYERS
            + "For example, --g_hidden 128 256 builds two linear layers with batch normalization and LeakyReLU."
            " The last width feeds the residual blocks and output projection.",
            "generator.hidden_dims",
            _ORDER,
        ),
        Note(
            ("--g_embed_dim",),
            "Integer coordinates per class embedding",
            "32",
            _LAST
            + "Set the width of both the generator and critic label embeddings. Their learned tables are separate."
            " Use a positive width. Zero removes the embedding coordinates from both inputs. Negative dimensions"
            " fail construction. --d_embed_dim cannot override this width.",
            "generator.embed_dim",
            _ORDER,
        ),
        Note(
            ("--n_resblocks",),
            "Integer count of generator residual blocks",
            "3",
            _LAST
            + "Each block preserves its input width and adds a two-layer transformation to the shortcut."
            " Zero skips residual blocks. A negative count also creates no blocks but retains a distinct value"
            " in checkpoint provenance.",
            "generator.n_resblocks",
            _ORDER,
        ),
        Note(
            ("--g_leaky_relu_alpha",),
            _SLOPE,
            "0.2",
            _ACTIVATION
            + "Set the negative-input slope in generator hidden layers, inside residual branches and after"
            " shortcut addition. The same setting applies when rebuilding the generator for inference.",
            "generator.leaky_relu_alpha",
            _ORDER,
        ),
    )


def model_notes() -> tuple[Note, ...]:
    """Return all eight model actions in native order, including the inactive discriminator width override."""
    return (
        *_generator_notes(),
        Note(
            ("--d_hidden",),
            _WIDTHS,
            "512 256 128",
            _LAYERS
            + "For example, --d_hidden 256 128 maps encoded features and a class embedding through two linear"
            " layers with LeakyReLU before the scalar critic output. Generation checks the saved training widths"
            " even though it rebuilds only the generator.",
            "discriminator.hidden_dims",
            _ORDER,
        ),
        Note(
            ("--d_embed_dim",),
            "Integer configuration value, no range check",
            "32 in configuration. Effective width follows generator.embed_dim",
            _LAST
            + "The worker stores this override but passes the generator embedding width to the critic."
            " Even zero or negative values here leave the model unchanged. Use --g_embed_dim to set both widths.",
            "discriminator.embed_dim",
            "CLI replaces this YAML value only. The worker neither records it as a separate model dimension"
            " nor checks it as an explicit generation conflict. Option order relative to --g_embed_dim has no effect.",
        ),
        Note(
            ("--d_leaky_relu_alpha",),
            _SLOPE,
            "0.2",
            _ACTIVATION
            + "Set the negative-input slope after each critic hidden layer. The scalar output remains linear."
            " This training setting still participates in generation compatibility checks.",
            "discriminator.leaky_relu_alpha",
            _ORDER,
        ),
    )
