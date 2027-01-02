"""Describe offline options for the standalone documentation report and Make regression check."""

from hashlib import sha256

from Scripts.documentation_report import Options, parser
from Scripts.help_arguments import Note
from Scripts.help_pages import Arguments, Operation
from Scripts.parser_metadata import snapshot

_PARSER = "5672a97a24d88fe20371e7a04b63c1be349e528065225fa063792ad7ea2a5ad9"


def _option(key: str, values: str, default: str) -> Note:
    """Map a documentation key to its canonical flag and shared override rules."""
    return Note(
        ("--" + key.replace("_", "-"),),
        values,
        default,
        "Any order, last value wins.",
        "documentation." + key,
        "CLI overrides YAML, then default.",
    )


def _notes(*, check: bool) -> tuple[Note, ...]:
    """Share documentation option semantics while distinguishing implicit Make comparison from snapshot mode."""
    defaults = Options()
    commit = "40 hexadecimal digits, quote in YAML"
    mapping = "Nonempty path to a reviewed JSON Lines file"
    help_order = (
        "Make intercepts help before execution."
        if check
        else "Print native help and exit before reading YAML, sources or Git history."
    )
    mapping_base = mapping if check else mapping + ". Requires a comparison base from --base or documentation.base."
    return (
        Note(("-h",), "Switch", "Off", "Use alone.", "None", help_order),
        Note(("--config",), "YAML file path", "None", "Last path wins.", "None", "CLI selects the file."),
        _option("format", "String", defaults.format),
        _option(
            "details", "Boolean switch, --no-details disables output of site diagnostics", str(defaults.details).lower()
        ),
        _option(
            "limit",
            "Nonnegative integer, 0 shows all diagnostics unless --no-details. One site can have several.",
            str(defaults.limit),
        ),
        _option("revision", commit, "Tracked checkout including local edits"),
        _option("mappings", mapping, "No mappings"),
        _option("base", commit, "Local origin/main" if check else "Full snapshot, no comparison"),
        _option("base_mappings", mapping_base, "No merge-base mappings"),
    )


def report_arguments() -> Arguments:
    """Describe the standalone snapshot parser without resolving a base or examining the checkout."""
    cli = parser(check=False)
    return Arguments(cli, snapshot(cli), _notes(check=False))


def documentation_check() -> Operation:
    """Bind reviewed behavior to the English Python 3.12 regression parser.

    On declaration drift, review the snapshot and notes before updating the
    digest and regenerating the Makefile. Never load a profile or resolve Git
    references to calculate help defaults.
    """
    cli = parser(check=True)
    metadata = snapshot(cli)
    if sha256(metadata.encode()).hexdigest() != _PARSER:
        raise ValueError("review check-docstrings parser changes")
    return Operation(
        target="check-docstrings",
        purpose=str(cli.description),
        unix="venv/bin/python3 -B -W error -m Scripts.check_docstrings",
        windows="venv/Scripts/python.exe -B -W error -m Scripts.check_docstrings",
        prerequisites=(
            "No prerequisites in Make. Run at the repository root with GNU Make, Git history, "
            "Python 3.12, PyYAML and development tree-sitter packages."
        ),
        presets="No injected flags, positional arguments or subcommands. No option abbreviations.",
        make="Set PYTHON (interpreter path) or VENV (directory, default venv) outside ARGS.",
        environment="ARGS defaults to empty. Command-line ARGS overrides inherited ARGS. OS selects the launcher.",
        yaml="Only --config selects a file. Use the documentation mapping. YAML keys: "
        + ", ".join(Options._fields)
        + ".",
        precedence=(
            "Explicit PYTHON overrides VENV selection. CLI overrides YAML, then defaults, including false and 0."
        ),
        inputs=(
            "Compare tracked working files including local edits or --revision against the merge base. "
            "Use --base and HEAD or --revision for ancestry. Index new files. Mappings are optional. "
            "Relative paths start at the repository root. Use YAML strings for paths."
        ),
        outputs="Report on stdout. Diagnostic limits and visibility do not change the result.",
        effects="Reads local sources and history. No setup, fetch, training, logs or background jobs.",
        errors=(
            "Python exits 0 for no regressions, 1 for removals, new or ambiguous gaps or new structural findings, 2 for"
            " invalid input such as duplicate YAML keys. Existing gaps alone pass. Make reports failures as nonzero. "
            "Missing or shallow history fails without automatic repair."
        ),
        quoting="Use shell-style words in ARGS. Quote paths with spaces. Examples use POSIX shell quoting.",
        examples=(
            "make check-docstrings",
            "make check-docstrings ARGS='--format json --limit 10'",
            """make check-docstrings ARGS='--config "profiles/quality checks.yaml" --no-details'""",
            "make check-docstrings ARGS='--base be2e731b8102adf3392cad6aee7a68db819eec66'",
        ),
        arguments=Arguments(cli, metadata, _notes(check=True)),
    )


def reviewed_section(makefile: str, target: str = "check-docstrings") -> tuple[str, str]:
    """Extract the exact published arguments and return the independent action or script review pin.

    Require one dedicated page with an argument section followed by examples.
    Verify the complete dispatcher separately before accepting the publication.
    """
    approvals = {
        "benchmark-pipeline": "86354b1b9d1924388f2bccb2bdedb0ec6aa398b780b01127475fa0a667b0d859",
        "reproduction-package": "34d3ecba2c2fc2818ee05ab747009e5ad62ce28dbc0a589a1f6b9a92263e9814",
        "reproduction-verify": "bded3e79906f05dbe6d34de9ade0406c226c73221c964bc9a1be9a66052e9ec0",
        "imports_placement": "fa5710b3875880d95396ebe52e94eab2cf2a0b346490fa156a4b77de96bb3c9a",
        "imports_scanner": "a3e9f6415175531cd023d5f047caa4479881e3f672ef6dd64401b723c06a639b",
        "readme_committer": "88507b13ed169d5919a2daac65cfc06ddf1b9032e62b994ce519d56f2815a2f6",
        "standalone_comments_cleaner": "e176fe4756809951783c74e5d822143c865787ad2f0be415028725d9a61b4534",
        "unused_functions_finder": "bab4e1e6311cf047c91127e9e31694a5e5beaad4025f9907c5cd86628d43f449",
        "comments_standardizer": "5b6dd7d4cb889c27e1a52227a6a2d7e0c9b79e37475bbe6053fbd6a5f06720c1",
        "configuration_sections_standardizer": "893506baa5bae1d71fe2a7b47cb3f37e93101e7ba5c9d73fbe397ecff1953941",
        "function_order_validator": "3daf76897a91930f939240ed87b58884a15dc84c618de9f63dabb19e3c9c4432",
        "function_size_reporter": "aca60e92b8676f2878f83904550bf09aeddd2dc52abb44028d123b603045bd81",
        "functions_committer": "0e14ad74780272f4349c85bef674758df20cd0a53ebf3cff410c46eec4d7b5a4",
        "wgangp": "e8da39fb7c3264de4758b8743570d75d4343e4161bde843e73e6adea09545f91",
        "telegram_bot": "4a338a0f2a95148564b43294c1ebd96913993c79ef1eda262df179fd822535e1",
        "stacking": "6d9848716a1e632601ed90af7341fe05d5a9ad0cc2e4a4c7b9f266c0878b7856",
        "stacking-full": "3874418f6a7845bef7726b0f634e365b3c08a6d8c3e6d586519d0bc0c63af015",
        "zenodo-publish": "bc0b612304fbc96a417d006fa917256fb5d7e69ccb4a3a5ac3a909510c887f97",
        "zenodo-bundle-all": "75225150a34898771adaefaa09b8dad8f22351cce7b98df9e860e98cf4a63350",
        "zenodo-bundle-dataset": "cc8f8ed37d36a87c0a6576ad09f1f1c974cd9765c9a25d2b06b9701b0910a150",
        "rfe": "2ddc3c32eae138e80d2242628dd527e8995e81379c8561892b63e7282a6a8275",
        "pca": "a527675ee93d4ccb07d7d05f6525c6046024a1a823534209ec9470bee2a81685",
        "extratrees": "c7ae29135194c6424277cddf1699597a67ce12791d9cc4b993aee7fe05df4902",
        "genetic_algorithm": "996439da405996564fe78d06878aa0995c401b56791276bd1f769205e6c5df6c",
        "hyperparameters_optimization": "2cdfda318cd63bd848403bcc495548a62ffb198d459fc8feb1ac0879d1589541",
        "dataset-descriptor": "358c8eba25b4c2e4ea2bce62e7fbb55c1862b399e672c350431a3297c5644a2a",
        "dataset_descriptor": "5f027b842651edba3a9b96b952cb8e82c1e0b0615439e6ab3c4e485b91fbec99",
        "dataset_converter": "d738903e64ff31a3ef9d019903386eec8c0597aa199ad2f1542a1e19e9222999",
        # No parser. Require the exact reviewed Bash source and the no-arguments statement.
        "download_datasets": "d9ef5fde68e0abb2394a0b2671ed39c707d8dc1bcc75a002e422082fba8d5f3d",
        "all": "17ef8b33c9d35a5e4b3d5985764fcc78d5a6c11099514eaa1d900df0c5df0ba8",
        "main": "545a5ec691e8390262f484f6473aca7b6dc91c1b09cd51b87db837a948279192",
        "check-docstrings": "34b16022365d7f7fc2a14b2195422269316923de8c9b6b554a9e0c7fb05bd3c7",
        "check-help": "08b91c6ad313587e0d053937835e6b6278cdf063b273c557e0786f77894ae354",
    }
    if target not in approvals:
        raise ValueError("missing argument review")
    marker = f"override define HELP_PAGE_{target}\n"
    if makefile.count(marker) != 1:
        raise ValueError(f"missing or duplicate {target} page")
    page, end, _ = makefile.split(marker, 1)[1].partition("\nendef")
    section, examples, _ = page.partition("\nExample:")
    if not end or not examples or section.count("\nArguments\n") != 1:
        raise ValueError(f"invalid {target} page")
    return section.split("\nArguments\n")[1], approvals[target]
