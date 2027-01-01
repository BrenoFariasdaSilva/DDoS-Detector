"""Describe the fixed dataset downloader without loading it or contacting its sources."""

from Scripts.help_pages import NoArguments, Operation


def dataset_download() -> Operation:
    """Describe the Bash script separately from Make's environment and service setup."""
    return Operation(
        target="download_datasets",
        purpose="Download and extract the three configured CSV archives for CICDDoS2019 and CICIDS2017.",
        unix=(
            "Run chmod +x ./download_datasets.sh then ./download_datasets.sh from the repository root. "
            "Requires /bin/bash, chmod, basename, wget and unzip."
        ),
        windows=(
            "The same chmod and Bash commands follow cls. Native Command Prompt alone is unsupported. "
            "The Windows branch uses python and venv/Scripts/python.exe for setup."
        ),
        prerequisites=(
            "GNU Make runs dependencies first. experiment-dependencies creates a missing virtual environment, "
            "upgrades pip on creation, installs requirements.txt and runs utils.table_images. "
            "A recursive make then runs services-setup before any archive transfer."
        ),
        presets="All three archives in script order. No selectors, positional inputs, subcommands or dry run.",
        make=(
            "VENV selects the environment directory (venv). PYTHON_CMD selects the bootstrap executable "
            "(python3 on Unix). PYTHON selects the environment interpreter (venv/bin/python3 on Unix). "
            "LOG_DIR selects the directory Make creates (./Logs). ARGS is not forwarded. DETACH and LOG_FILE "
            "do not control this foreground recipe."
        ),
        environment=(
            "OS selects the platform. PATH must provide the tools. Wget can use proxy settings. "
            "Linux service setup uses XDG_CONFIG_HOME (default ~/.config)."
        ),
        yaml=(
            "No dataset YAML settings. Linux services-setup independently reads repository config.yaml if present "
            "and may provision Telegram services (telegram.enabled defaults to true) and boot recovery. "
            "Per-script boot_recovery and oom_recovery settings override execution defaults for service setup. "
            "The downloader itself has no restart supervisor."
        ),
        precedence=(
            "Command-line Make assignments override setup defaults. Only DATASET_KEYS and case mappings "
            "in download_datasets.sh select sources and destinations."
        ),
        inputs=(
            "The script fetches CSV-01-12.zip and CSV-03-11.zip for CICDDoS2019 and GeneratedLabelledFlows.zip "
            "for CICIDS2017 from cicresearch.ca over HTTP. No checksum verification. Verify source trust before use."
        ),
        outputs=(
            "Retains archives and extracted files under Datasets/CICDDoS2019 and Datasets/CICIDS2017 respectively. "
            "Allow space for both copies."
        ),
        effects=(
            "Creates directories, clears the terminal, changes script permissions and uses the network. The wget"
            " continue option (-c) attempts to resume existing downloads. unzip -o overwrites matching files without"
            " prompting. Back up local changes before running."
        ),
        logs="Progress and errors go to the terminal. Make does not capture a download log.",
        errors=(
            "Check setup, terminal, permissions, tools, connectivity, archive integrity and free space. "
            "A failed transfer or extraction stops the script and fails Make. Partial files remain."
        ),
        quoting="Quote Make path assignments in the calling shell. Request help separately from execution.",
        examples=("make download_datasets", "make download_datasets VENV=venv-data"),
        arguments=NoArguments.VERIFIED,
    )
