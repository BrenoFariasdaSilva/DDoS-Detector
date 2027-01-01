"""Describe effective dataset conversion settings without loading the worker."""

from typing import NoReturn

from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.converter_cli import parser


def _formats() -> tuple[Note, ...]:
    """Separate main's requested format string from the effective destination list."""
    output = "arff, csv, parquet, txt"
    values = "Comma-separated string of " + output
    usage = "Last value wins. CLI strips spaces and leading dots and ignores case."
    key = "dataset_converter.output_file_formats"
    return (
        Note(
            ("-f",),
            values,
            output,
            usage + " Prefer --output-file-formats to override configuration.",
            key + " (list)",
            "A nonempty --output-file-formats takes priority. Valid configured formats, including built-ins, "
            "override --formats. The latter is a fallback when the configured list has no supported entries.",
        ),
        Note(
            ("--input-file-formats",),
            values + ", pcap, stats",
            "arff, csv, parquet, pcap, stats, txt",
            usage
            + " Unsupported entries are filtered. With no supported entries discovery falls back to "
            + output
            + ".",
            "dataset_converter.input_file_formats (list)",
            "Nonempty parsed CLI list then YAML then defaults.",
        ),
        Note(
            ("--output-file-formats",),
            values,
            output,
            usage + " Excludes the source format. Use supported names only. The parser does not validate this list.",
            key + " (list)",
            "Nonempty parsed CLI list replaces YAML and takes priority over --formats, then configured defaults.",
        ),
    )


def _memory() -> tuple[Note, ...]:
    """Distinguish the initialized default from the resolver's invalid-value fallback."""
    return tuple(
        Note(
            (flag,),
            "Switch, YAML boolean",
            "Low memory enabled",
            "Repeatable. Passing both switches fails during resolution. Non-boolean YAML falls back to false.",
            "dataset_converter.low_memory",
            "CLI then YAML then initialized default.",
        )
        for flag in ("--low-memory", "--no-low-memory")
    )


def conversion_notes() -> tuple[Note, ...]:
    """Describe converter settings independently of the parser and runtime."""
    last = "Last value wins. Quote spaces."
    return (
        Note(
            ("-h",),
            "Switch",
            "Off",
            "Use alone. The parser permits unambiguous long option prefixes. "
            "Use full spellings across startup parsers.",
            "None",
            "Help exits during parsing.",
        ),
        Note(
            ("--config",),
            "YAML mapping file path",
            "config.yaml in the working directory",
            last
            + " Use .yaml or .yml for supervision. An existing file with another extension bypasses "
            "primary-process supervision.",
            "Selects the configuration file",
            "CLI selects the file before full parsing. Absent converter settings retain built-in values.",
        ),
        *recovery_notes("dataset_converter"),
        Note(
            ("--process-name",),
            "Nonblank string without NUL",
            "Generated from script and arguments",
            last + " Surrounding whitespace is stripped. Requires setproctitle.",
            "dataset_converter.process_name can set the preliminary title",
            "After parsing, CLI then generated title replaces the preliminary title.",
        ),
        Note(
            ("-i",),
            "Existing file or directory path",
            "Configured dataset paths, none built in",
            last + " Missing paths are skipped. No valid input ends conversion early.",
            "dataset_converter.datasets maps names to paths, lists or mappings with path/input and paths/inputs",
            "A nonempty CLI input replaces the configured paths. input_directory is not a fallback here.",
        ),
        Note(
            ("-o",),
            "Directory path or in-place",
            "./Converted",
            last
            + " Use in-place to write beside each source. Relative destinations start under the input directory "
            "or the input file's parent. Absolute paths select the base directly. Subdirectories are preserved.",
            "dataset_converter.output_directory",
            "Nonempty CLI path then YAML then default. An empty configured directory falls back to ./Output.",
        ),
        *_formats(),
        Note(
            ("-v",),
            "Switch, YAML boolean",
            "Off",
            "Repeatable. Enables verbose messages after resolving paths.",
            "dataset_converter.verbose",
            "CLI enables verbosity. Otherwise YAML then default.",
        ),
        *_memory(),
    )


def options() -> Arguments:
    """Bind a fresh converter parser to its reviewed effective settings."""
    cli = parser("dataset_converter.py")
    return Arguments(cli, snapshot(cli), conversion_notes())


def section(arguments: Arguments) -> str:
    """Return the same argument text for early help and coverage verification."""
    return render_arguments(arguments.parser, arguments.snapshot, arguments.notes)


def show_help(argv: list[str]) -> NoReturn:
    """Exit after native help or a parse error without starting conversion."""
    arguments = options()
    try:
        arguments.parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print("\nArgument details")
            print(section(arguments))
        raise
    arguments.parser.error("request help with -h or --help")
