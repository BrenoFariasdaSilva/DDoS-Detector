"""Select and verify local snapshots and optionally deposit them on Zenodo."""

import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from Scripts import help_publication
from Scripts import zenodo_bundle as bundle
from Scripts import zenodo_citations as citations
from Scripts.zenodo_bundle import BackgroundColors, log
from Scripts.zenodo_deposit import COMMUNITY_URL, Blocked, check_account, deposit, journal, local_owner, require

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "ZENODO_ACCESS_TOKEN"


def token():
    """Read a literal bearer token without sourcing the file or exporting any values."""
    if TOKEN in os.environ:
        value = os.environ[TOKEN].strip()
        require(value, "ZENODO_ACCESS_TOKEN is empty in the process. Unset it to use the repository .env.")
    else:
        env = ROOT / ".env"
        require(not env.is_symlink(), "The repository .env must be a regular file, not a symlink.")
        require(env.exists(), "Missing .env at the repository root. Set ZENODO_ACCESS_TOKEN there.")
        require(env.is_file(), "Expected a regular .env file at the repository root.")
        try:
            lines = env.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            raise Blocked("Cannot read the repository .env as UTF-8.") from None
        entries = [line for line in lines if re.match(rf"^\s*(?:export\s+)?{TOKEN}\b", line)]
        require(entries, "Missing ZENODO_ACCESS_TOKEN in the repository .env.")
        require(len(entries) == 1, "Keep only one ZENODO_ACCESS_TOKEN assignment in the repository .env.")
        match = re.fullmatch(
            rf"""\s*(?:export\s+)?{TOKEN}\s*=\s*(?P<quote>["']?)(?P<value>[^\s"'#]*)(?P=quote)\s*(?:#.*)?""",
            entries[0],
        )
        if match is None:
            raise Blocked("Malformed ZENODO_ACCESS_TOKEN assignment in the repository .env.")
        value = match["value"]
        require(value, "ZENODO_ACCESS_TOKEN is empty in the repository .env.")
    require(re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value), "Invalid ZENODO_ACCESS_TOKEN format. Use a literal token.")
    return value


def credentials(*, online=False):
    credential = token()
    local = ROOT / ".zenodo-local"
    owner = local_owner(local)
    if online:
        owner = check_account(credential, local)
    return credential, owner


def generation_failure(stderr: str) -> str:
    """Translate known bundler diagnostics to fixed advice without disclosing captured output."""
    for line in stderr.splitlines():
        if not line.startswith("Bundle failed: "):
            continue
        reason = line.removeprefix("Bundle failed: ")
        if reason.startswith(
            (
                "Invalid Statistics member:",
                "Wrong Statistics manifest:",
                "Invalid Statistics PNG:",
                "Unverified Statistics graph:",
                "Malformed Statistics CSV:",
                "Statistics row mismatch:",
                "Empty Statistics manifest:",
                "Excluded Statistics manifest:",
            )
        ):
            return (
                "Bundle generation failed. Check Statistics/Manifest.csv against the complete report, "
                "including file hashes and row counts. Regenerate inconsistent Statistics outputs."
            )
        if reason.startswith(
            (
                "Active writer in ",
                "Possible active SQLite journal:",
                "Results changed during packaging",
            )
        ):
            return "Bundle generation failed. Wait for all result writers to finish before retrying."
        if reason == "Insufficient disk space":
            return "Bundle generation failed. Free disk space for the local snapshot and retry."
    return "Bundle generation failed. Check local Make prerequisites and active writers."


def generate(dataset, mode):
    """Build a single named or combined local snapshot and return the verified output path.

    Pass the content mode to Make without publisher credentials. Raise Blocked
    if Make fails, reports an ambiguous destination or selects other inputs.
    """
    expected = bundle.discover(ROOT / "Datasets", dataset, report=False)
    target = "zenodo-bundle-all" if dataset is None else "zenodo-bundle-dataset"
    args = ["make", target, f"MODE={mode}"]
    if dataset is not None:
        require("$" not in dataset and dataset.isprintable(), "Unsafe Make variable")
        args.append(f"DATASET={dataset}")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (TOKEN, "MAKEFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "DATASET", "DASHBOARD")
    }
    log(f"Generating {mode} bundle for {dataset or 'all datasets'}…")
    result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    matches = re.findall(r"^Output: (.+)$", result.stdout, re.M)
    if result.returncode:
        raise Blocked(generation_failure(result.stderr))
    require(
        len(matches) == 1,
        "Expected one bundle output. Check local Make output before retrying.",
    )
    folder = ROOT / matches[0]
    require(folder.parent == ROOT / "Bundle", "Unexpected Make output")
    (manifest,) = folder.glob("DDoS-Detector-*.json")
    result_index = json.loads(manifest.read_text())
    require(result_index["selected"] == expected and result_index["mode"] == mode, "Make selection or mode mismatch")
    log(f"Generated {folder}", BackgroundColors.GREEN)
    return folder


def fingerprints(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        while block := source.read(bundle.BLOCK):
            sha.update(block)
            md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "size": path.stat().st_size}


def screen(path):
    markers = (
        *bundle.PRIVATE_MARKERS,
        b"bearer ",
        b"ghp_",
        b"github_pat_",
        b"telegram_api",
        b"secret_key",
        b"/private/var/",
        b"/root/",
        b"file://",
    )
    tail = b""
    with path.open("rb") as source:
        while block := source.read(bundle.BLOCK):
            data = (tail + block).lower()
            require(
                not any(marker in data for marker in markers), "Possible credential or host path. Review privately."
            )
            tail = data[-128:]


def verify(folder):
    """Validate a local snapshot and return its index and per-file fingerprints.

    Restore results-only bundles into a temporary tree for privacy and report
    checks. Full bundles are verified without extraction. Reject invalid
    inventories or changed content before any upload.
    """
    require(folder.is_dir() and not folder.is_symlink(), "Expected ordinary snapshot directory")
    (manifest,) = [p for p in folder.iterdir() if p.name == "manifest.json" or p.match("DDoS-Detector-*.json")]
    require(not manifest.is_symlink() and manifest.is_file(), "Invalid manifest")
    files = {manifest.name: fingerprints(manifest)}
    index = json.loads(manifest.read_text())
    names = index["selected"]
    require(
        names
        and names == sorted(set(names))
        and all(len(bundle.safe(n).parts) == 1 and n.isprintable() for n in names),
        "Invalid selection",
    )
    require(index["included"].keys().isdisjoint(index["excluded"]), "Contradictory inventory")
    require(index["mode"] in ("results-only", "full"), "Unknown policy")
    bundle.safe(index.get("archive", bundle.ARCHIVE))
    for part in index["parts"]:
        require(len(bundle.safe(part["name"]).parts) == 1, "Unsafe part")
    if index["mode"] == "full":
        bundle.restore(folder, None)
    else:
        screen(manifest)
        with tempfile.TemporaryDirectory() as temp:
            tree = Path(temp) / "results"
            bundle.restore(folder, tree)
            bundle.verify_configuration_plots(tree, index["included"])
            for name in index["included"]:
                require(not bundle.exclusion(bundle.safe(name), stat.S_IFREG), "Non-result or private member")
                screen(tree / name)
    for part in index["parts"]:
        digest = fingerprints(folder / part["name"])
        require(digest["sha256"] == part["sha256"] and digest["size"] == part["size"], "Part changed")
        files[part["name"]] = digest
    require(files[manifest.name] == fingerprints(manifest), "Manifest changed")
    return index, files


def ask(prompt):
    log(prompt, BackgroundColors.BOLD + BackgroundColors.CYAN, end="")
    return input().strip()


def choose(prompt, items, default=None):
    for i, item in enumerate(items, 1):
        log(f"{i}. {item}")
    while True:
        value = ask(prompt) or default
        if value in [str(i) for i in range(1, len(items) + 1)]:
            return int(value) - 1
        log(f"Enter a number from 1 to {len(items)}.", BackgroundColors.YELLOW)


def generation_actions(selections, mode, requested):
    """Resolve every decision before starting the first Make target."""
    if mode == "full":
        require(requested in (None, "dry-run"), "Full bundles are private. Upload disabled.")
        if requested is None and choose("Action > ", ["Generate locally only", "Cancel"]):
            return []
        return ["dry-run"] * len(selections)
    if requested is not None:
        return [requested] * len(selections)

    labels = ["Save draft", "Publish verified draft", "Cancel", "Generate and verify locally only"]
    actions = ["draft-only", "publish", "cancel", "dry-run"]
    if len(selections) > 1:
        log(f"Choose an action for all {len(selections)} bundles before generation.")
        labels.append("Choose separately for each dataset now")
    log("Publication requires an approved review for each exact manifest.", BackgroundColors.YELLOW)
    choice = choose("Action > ", labels)
    if choice < len(actions):
        return [] if actions[choice] == "cancel" else [actions[choice]] * len(selections)

    plan = []
    for name in selections:
        action = actions[choose(f"Action for {name} > ", labels[:4])]
        if action == "cancel":
            return []
        plan.append(action)
    return plan


def generate_bundles(selections, mode, requested):
    actions = generation_actions(selections, mode, requested)
    if not actions:
        return []
    if any(action != "dry-run" for action in actions):
        credentials(online=True)
    return [(generate(name, mode), action) for name, action in zip(selections, actions, strict=True)]


def menu(requested=None):
    action = choose("Choice > ", ["Generate a new bundle", "Use an existing bundle", "Exit"])
    if action == 2:
        return []
    if action == 0:
        names = bundle.discover(ROOT / "Datasets", None, report=False)
        dataset = [None, *names][choose("Dataset > ", ["All datasets", *names])]
        selections = [dataset]
        if dataset is None:
            layout = choose("Bundle layout > ", ["One combined bundle", "One bundle per dataset", "Cancel"])
            if layout == 2:
                return []
            if layout == 1:
                selections = names
        mode = choose("Mode [1] > ", ["results-only", "full (private/local only)"], "1")
        return generate_bundles(selections, ("results-only", "full")[mode], requested)
    labels = []
    paths = []
    for folder in sorted((ROOT / "Bundle").glob("*")):
        if folder.is_dir() and not folder.name.startswith("."):
            try:
                index, files = verify(folder)
                size = sum(p["size"] for p in index["parts"])
                labels.append(
                    f"{index['prepared_utc']} {index['selected']} {index['mode']} {size} compressed bytes"
                    f" {folder/next(iter(files))} VERIFIED"
                )
                paths.append(folder)
            except Exception:
                log("Skipped unverified snapshot", BackgroundColors.YELLOW)
    choice = choose("Snapshot > ", labels + ["Enter local path", "Cancel"])
    if choice == len(paths) + 1:
        return []
    folder = paths[choice] if choice < len(paths) else Path(ask("Snapshot directory > ")).expanduser()
    return [(folder, requested)]


def default_title(names):
    """Return the fallback Zenodo title for one dataset or the combined series."""
    series = names[0] if len(names) == 1 else "ALL-DATASETS"
    return f"DDoS-Detector results — {series}"


def reviewed_fields(review, metadata):
    """Apply optional descriptive fields to a new proposal, keeping its identity markers.

    Read only the supported keys of the manifest review. Raise Blocked for
    invalid values or reserved keywords before any deposition requests.
    """
    if "title" in review:
        title = review["title"]
        require(isinstance(title, str) and title.strip(), "Expected a nonempty title")
        metadata["title"] = title.strip()
    if "language" in review:
        language = review["language"]
        require(isinstance(language, str) and re.fullmatch("[a-z]{3}", language), "Expected a three-letter language")
        metadata["language"] = language
    keywords = review.get("keywords", [])
    require(isinstance(keywords, list), "Expected a list of keywords")
    for word in keywords:
        require(isinstance(word, str) and word.strip(), "Expected a nonempty keyword")
        word = word.strip()
        require(not word.casefold().startswith(("ddos-series-", "ddos-snapshot-")), "Reserved Zenodo keyword")
        if word not in metadata["keywords"]:
            metadata["keywords"].append(word)
    if "related_identifiers" in review:
        links = review["related_identifiers"]
        require(isinstance(links, list), "Expected a list of related identifiers")
        for link in links:
            require(
                isinstance(link, dict)
                and {"identifier", "relation"} <= link.keys() <= {"identifier", "relation", "resource_type", "scheme"}
                and all(isinstance(value, str) and value.strip() for value in link.values()),
                "Invalid related identifier",
            )
        metadata["related_identifiers"] = links


def proposal(index, files, local):
    """Build the public metadata preview and approval blockers for the verified snapshot.

    Use the first file's manifest digest to select and screen the local
    review. Return the series key, metadata, blockers and review path.
    Descriptive fields cannot stand in for approval of this exact manifest.
    """
    return _proposal(index, files, local)[:4]


def _proposal(index, files, local):
    """Return the preview and explicit review keys from one screened read for draft inheritance."""
    names = index["selected"]
    key = hashlib.sha256(json.dumps(names if len(names) == 1 else []).encode()).hexdigest()
    identity = index["sha256"]
    manifest_hash = next(iter(files.values()))["sha256"]
    path = local / f"{manifest_hash}.review.json"
    if path.is_file():
        screen(path)
    review = json.loads(path.read_text()) if path.is_file() else {}
    rights = review.get("attribution", {})
    metadata = dict(
        title=default_title(names),
        upload_type="dataset",
        version=identity,
        keywords=[f"ddos-series-{key}", f"ddos-snapshot-{identity}"],
        description=review.get("description", ""),
        creators=review.get("creators", []),
        contributors=review.get("contributors", []),
        license=review.get("license", ""),
        access_right="open",
    )
    reviewed_fields(review, metadata)
    blockers = []
    for field in ("description", "creators", "license"):
        if not metadata[field] or (isinstance(metadata[field], str) and not metadata[field].strip()):
            blockers.append(field)
    for role in ("creators", "contributors"):
        people = metadata[role]
        if not isinstance(people, list) or any(
            not person.get("name", "").strip() or (role == "contributors" and not person.get("type"))
            for person in people
        ):
            blockers.append(f"invalid {role}")
    metadata["references"] = citations.references(names, review, blockers)
    for name in dict.fromkeys([*names, *rights]):
        if not rights.get(name, "").strip():
            blockers.append(f"attribution and redistribution evidence for {name}")
        else:
            metadata["description"] += f"\n{name} — {rights[name]}"
    if review.get("approved_manifest") != manifest_hash:
        blockers.append("ownership, authors, contributors, license and privacy sign-off")
    if not index["included"]:
        blockers.append("empty results")
    return key, metadata, blockers, path, frozenset(review)


def main(argv=None):
    """Process the supplied option list or process arguments, returning zero on success.

    Help and invalid arguments exit through argparse. A batch may generate
    local snapshots or contact Zenodo according to the selected action.
    Blocked operations stop the batch and preserve the existing journals.
    """
    parser = help_publication.source_parser()
    action = parser.add_mutually_exclusive_group()
    for flag in ("--draft-only", "--publish", "--dry-run"):
        action.add_argument(flag, dest="action", action="store_const", const=flag[2:])
    try:
        args = parser.parse_args(argv)
    except SystemExit as stopped:
        if stopped.code == 0:
            print(help_publication.section(help_publication.options(parser)))
        raise
    if args.confirm_caida is not None:
        if args.action:
            parser.error("Confirm a CAIDA report separately")
        citations.confirm(ROOT / ".zenodo-local", args.confirm_caida)
        return 0
    if args.check_config or args.check_account:
        if args.action:
            parser.error("Account checks run alone")
        _, owner = credentials(online=args.check_account)
        if args.check_account:
            log(
                f"Zenodo deposit listing accessible. Verified {COMMUNITY_URL}. No upload performed.",
                BackgroundColors.GREEN,
            )
        elif owner:
            log("Token and owner settings found. No network request made.", BackgroundColors.GREEN)
        else:
            log("Token found. Owner will be discovered on first use. No network request made.")
        return 0
    interactive = sys.stdin.isatty()
    if not interactive and not args.action:
        parser.error("Specify --dry-run, --draft-only or --publish")
    if args.bundle is not None:
        if len(args.bundle) > 1 and not args.action:
            parser.error("Multiple bundles require --dry-run, --draft-only or --publish")
        jobs = [(folder, args.action) for folder in args.bundle]
    elif args.dataset is not None or args.all or args.separate:
        selections = bundle.discover(ROOT / "Datasets", None, report=False) if args.separate else [args.dataset]
        jobs = generate_bundles(selections, "results-only", args.action)
    elif interactive:
        jobs = menu(args.action)
    else:
        parser.error("Specify --bundle, --dataset, --all or --separate")

    status = 0
    for number, (folder, action_name) in enumerate(jobs, 1):
        log(f"Verifying bundle {number} of {len(jobs)}: {folder}")
        try:
            if process_bundle(folder, action_name):
                status = 1
        except Blocked:
            if action_name and len(jobs) > 1:
                command = ["python3", "-m", "Scripts.zenodo_publish", "--" + action_name]
                for pending, planned in jobs[number - 1 :]:
                    if planned != action_name:
                        break
                    command.append(f"--bundle={pending}")
                log("Resume this action after resolving the blocker: " + shlex.join(command), BackgroundColors.YELLOW)
            raise
    return status


def process_bundle(folder, action):
    """Verify one snapshot, preview the proposal and perform the selected action.

    Prompt for an omitted action only for an eligible results snapshot.
    Dry runs stop before authentication. Keep the series journal locked
    during deposition and propagate blocked operations to the batch handler.
    """
    index, files = verify(folder)
    log(f"VERIFIED {folder} {index['prepared_utc']} {index['selected']} {index['mode']}", BackgroundColors.GREEN)
    for field in ("included", "excluded"):
        size = sum(f["size"] for f in index[field].values())
        log(
            f"{field} {len(index[field])} files {size} bytes",
            BackgroundColors.YELLOW if field == "excluded" else BackgroundColors.CYAN,
        )
    for name, item in files.items():
        log(f"{name} {item['size']} {item['sha256']}")
    total = sum(item["size"] for item in files.values())
    log(f"Quota {total}/{bundle.LIMIT} bytes, {len(files)}/100 files")
    if index["mode"] == "full":
        log("Private local bundle. Upload disabled.", BackgroundColors.YELLOW)
        return 1 if action in ("publish", "draft-only") else 0
    local = ROOT / ".zenodo-local"
    key, metadata, blockers, path, review_fields = _proposal(index, files, local)
    log(f"Mandatory Zenodo community: {COMMUNITY_URL}")
    log("Proposed metadata for public release after review " + json.dumps(metadata, ensure_ascii=False))
    log(
        f"Rights and review {path} {blockers or 'approved'}",
        BackgroundColors.YELLOW if blockers else BackgroundColors.GREEN,
    )
    require(
        total <= bundle.LIMIT and len(files) <= 100 and all(f["size"] <= bundle.LIMIT for f in files.values()),
        f"Default free quota exceeded by {max(0, total - bundle.LIMIT)} bytes or file limit exceeded",
    )
    with journal(local, key) as (state, save):
        log(f"Series {state.get('concept', 'new')} draft {state.get('draft')} previous {state.get('latest')}")
        if action == "dry-run":
            return
        if action is None:  # Existing snapshot selected interactively.
            choice = choose("Action > ", ["Save draft", "Publish verified draft", "Cancel"])
            if choice == 2:
                return
            action = ("draft-only", "publish")[choice]
        require(action in ("draft-only", "publish"), "Invalid upload action")
        credential, owner = credentials()
        return deposit(
            credential,
            owner,
            folder,
            files,
            metadata,
            blockers,
            action == "publish",
            state,
            save,
            local=local,
            on_public=citations.track,
            review_fields=review_fields,
        )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Blocked as exc:
        log(f"BLOCKED {exc}", BackgroundColors.RED, error=True)
        sys.exit(1)
    except (Exception, KeyboardInterrupt):
        log(
            "BLOCKED Invalid snapshot, configuration or interrupted operation. Check local files and reconcile before"
            " retrying.",
            BackgroundColors.RED,
            error=True,
        )
        sys.exit(1)
