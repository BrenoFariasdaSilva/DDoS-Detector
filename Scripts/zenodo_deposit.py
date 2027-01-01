"""Zenodo deposition protocol. Persist intent before non-idempotent operations."""

import fcntl
import hashlib
import stat
import tempfile
import time
import json
import os
import re
from contextlib import contextmanager
from functools import partial
from http.client import HTTPSConnection, IncompleteRead
from urllib.parse import quote

from Scripts.zenodo_bundle import BackgroundColors, log

BASE = "/api/deposit/depositions"
HOST = "zenodo.org"
COMMUNITY = "brenofariasdasilva"
COMMUNITY_ID = "08c25108-6909-4473-b376-682eb5f7d70d"
COMMUNITY_URL = f"https://{HOST}/communities/{COMMUNITY}/"


class Blocked(Exception):
    """Only fixed diagnostics, never raw server responses or request headers."""


class Unauthorized(Blocked):
    """A definite authentication or authorization rejection."""


def require(condition, message):
    if not condition:
        raise Blocked(message)


@contextmanager
def journal(local, key):
    local.mkdir(mode=0o700, exist_ok=True)
    require(not local.is_symlink(), "Unsafe journal directory")
    path = local / f"{key}.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(path.read_text()) if path.exists() else {"published": {}}

        def save():
            tmp = path.with_suffix(".tmp")
            with tmp.open("w") as handle:
                json.dump(state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(path)
            fd = os.open(local, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        yield state, save


def request(token, method, path, body=None):
    operation = (
        "deposit listing"
        if path.startswith(BASE + "?")
        else {
            "GET": "record lookup",
            "PUT": "file upload" if path.startswith("/api/files/") else "metadata update",
            "DELETE": "file removal",
            "POST": (
                "draft creation"
                if path == BASE
                else "publication" if path.endswith(("/publish", "/submit-review")) else "version creation"
            ),
        }[method]
    )
    for attempt in range(1, 4):
        try:
            return _request_once(token, method, path, body)
        except Transient as exc:
            if method != "GET":
                raise Blocked(f"Zenodo {operation}: {exc}. Write uncertain. Reconcile before retrying.") from None
            if attempt == 3:
                raise Blocked(f"Zenodo {operation}: {exc} after 3 attempts. Resume later.") from None
            log(f"Zenodo {operation}: {exc}. Retrying read in {attempt}s.", BackgroundColors.YELLOW)
            time.sleep(attempt)


class Transient(Blocked):
    """An interrupted request that is safe to repeat only for reads."""


def _request_once(token, method, path, body):
    headers = {"User-Agent": "DDoS-Detector/1.0 (+https://github.com/BrenoFariasdaSilva/DDoS-Detector)"}
    if path.startswith("/api/records/"):
        headers["Accept"] = "application/vnd.inveniordm.v1+json"
    if token:
        headers["Authorization"] = "Bearer " + token
    if isinstance(body, dict):
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    elif body is not None:
        headers["Content-Length"] = str(os.fstat(body.fileno()).st_size)
        headers["Content-Type"] = "application/octet-stream"
    conn = HTTPSConnection(HOST, timeout=180, blocksize=1024 * 1024)
    try:
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        if response.status in (401, 403):
            raise Unauthorized("Check account and deposit:write / deposit:actions permissions")
        if response.status in (408, 500, 502, 503, 504):
            raise Transient(f"HTTP {response.status}")
        require(200 <= response.status < 300, f"Zenodo HTTP {response.status}. Reconcile before retrying.")
        data = response.read()
        return json.loads(data) if data else {}
    except (TimeoutError, ConnectionError, IncompleteRead):
        raise Transient("connection interrupted") from None
    except Blocked:
        raise
    except Exception:
        raise Blocked("Zenodo response uncertain. Rerun to reconcile.") from None
    finally:
        conn.close()


def identifier(value):
    require(re.fullmatch("[1-9][0-9]*", str(value)), "Missing Zenodo identifier")
    return str(value)


def inventory(record):
    result = {}
    for file in record["files"]:
        name = file.get("filename", file.get("key"))
        require(name and name not in result, "Duplicate or missing remote filename")
        result[name] = file
    return result


def compare(remote, files):
    require(remote.keys() == files.keys(), "Remote file list differs")
    for name, item in remote.items():
        algorithm, sep, value = item["checksum"].rpartition(":")
        algorithm = algorithm if sep else "md5"
        require(
            algorithm in ("md5", "sha256")
            and files[name][algorithm] == value
            and item.get("filesize", item.get("size")) == files[name]["size"],
            "Remote checksum or size differs",
        )


def check_community(call):
    community = call("GET", f"/api/communities/{COMMUNITY}")
    require(community["id"] == COMMUNITY_ID and community["slug"] == COMMUNITY, "Required Zenodo community mismatch")


def community_route(call, rid, owner, concept, *, select):
    """Select a receiver on an unassigned first draft. Never replace an existing review."""
    path = f"/api/records/{identifier(rid)}/draft"
    draft = call("GET", path)
    parent = draft["parent"]
    require(
        identifier(draft["id"]) == rid
        and draft["is_draft"]
        and not draft["is_published"]
        and identifier(parent["id"]) == concept
        and identifier(parent["access"]["owned_by"]["user"]) == owner,
        "Community draft identity mismatch",
    )
    communities = parent["communities"]
    require(not (draft.get("review") and parent.get("review")), "Ambiguous community reviews")
    review = draft.get("review") or parent.get("review")
    expected = {"type": "community-submission", "receiver": {"community": COMMUNITY_ID}}
    if not review:
        if COMMUNITY_ID in communities.get("ids", []):
            require(draft["versions"]["index"] > 1, "Unexpected community on first draft")
            return path + "/actions/publish"
        require(select and not communities and draft["versions"]["index"] == 1, "Required Zenodo community missing")
        call("PUT", path + "/review", expected)
        return community_route(call, rid, owner, concept, select=False)
    require(
        review["type"] == expected["type"] and review["receiver"] == expected["receiver"],
        "Conflicting Zenodo community review",
    )
    require(review["status"] == "created", "Community review already submitted or closed")
    return path + "/actions/submit-review"


def public(record_id, concept, files, identity):
    record = request(None, "GET", f"/api/records/{record_id}")
    doi = record["pids"]["doi"]["identifier"]
    require(COMMUNITY_ID in record["parent"]["communities"].get("ids", []), "Public community membership unverified")
    require(
        identifier(record["id"]) == record_id
        and identifier(record["parent"]["id"]) == concept
        and record["is_published"]
        and not record["is_draft"]
        and record["access"]["record"] == record["access"]["files"] == "public"
        and record["access"]["status"] == "open"
        and record["metadata"]["version"] == identity
        and doi == f"10.5281/zenodo.{record_id}",
        "Public DOI, version, visibility or series unverified",
    )
    compare(record["files"]["entries"], files)
    return doi, record["metadata"]


def owned(record, owner, concept=None):
    require(str(record["owner"]) == owner, "Zenodo account mismatch")
    if concept:
        require(identifier(record["conceptrecid"]) == concept, "Wrong version series")
    return identifier(record["id"])


def listed_deposits(call):
    page = 1
    while True:
        batch = call("GET", f"{BASE}?size=100&all_versions=true&page={page}")
        require(isinstance(batch, list), "Invalid Zenodo deposit listing")
        yield from batch
        if len(batch) < 100:
            return
        page += 1


def local_owner(local):
    path = local / "owner"
    require(not local.is_symlink() and not path.is_symlink(), "Unsafe local Zenodo owner path")
    if not path.exists():
        return None
    require(path.is_file(), "Expected a regular .zenodo-local/owner file")
    value = path.read_text().strip()
    require(re.fullmatch("[1-9][0-9]*", value), "Invalid numeric owner in .zenodo-local/owner")
    return value


def pin_owner(local, owner):
    """Trust the authenticated account on first use. Never replace an existing pin."""
    owner = identifier(owner)
    if local_owner(local) is None:
        local.mkdir(mode=0o700, exist_ok=True)
        try:
            with (local / "owner").open("x") as handle:
                handle.write(owner + "\n")
        except FileExistsError:
            pass
    require(local_owner(local) == owner, "Zenodo account mismatch")
    return owner


def check_account(token, local):
    check_community(partial(request, token))
    owners = {identifier(entry.get("owner")) for entry in listed_deposits(partial(request, token))}
    require(len(owners) <= 1, "Conflicting Zenodo owners. No account selected.")
    if owners:
        return pin_owner(local, owners.pop())
    log("No deposits found. The first requested draft will verify the owner.", BackgroundColors.YELLOW)
    return local_owner(local)


def version_metadata(prior, current, review_fields):
    """Fill a draft proposal with reusable fields from its verified published parent.

    Keep the current identity, access policy and explicit values. Replace the
    generated default title only when the parent has a title. Combine citations
    and subject keywords in first-seen order, current first. Retain source links
    only when the current proposal supplies no links. Never import the parent's
    DOI, approval, publication date or community. Neither input is modified.
    """
    result = dict(current)
    for field in ("title", "creators", "contributors", "license", "language"):
        if field not in review_fields and prior.get(field):
            result[field] = prior[field]
    if "description" not in review_fields and prior.get("description"):
        # A partial review can add attribution without supplying a description.
        result["description"] = prior["description"] + current["description"]
    topics = [k for k in prior.get("keywords", []) if not k.casefold().startswith(("ddos-series-", "ddos-snapshot-"))]
    result["keywords"] = list(dict.fromkeys([*current["keywords"], *topics]))
    result["references"] = list(dict.fromkeys([*current["references"], *prior.get("references", [])]))
    if "related_identifiers" not in current:
        sources = [
            link
            for link in prior.get("related_identifiers", [])
            if link.get("relation", "").lower() in {"isderivedfrom", "references"}
        ]
        if sources:
            result["related_identifiers"] = sources
    return result


def previous_version(call, state, owner):
    """Read the published parent and its journal entry, rejecting mismatched identities or files."""
    previous = identifier(state["latest"])
    parent = call("GET", f"{BASE}/{previous}")
    require(owned(parent, owner, state["concept"]) == previous and parent["submitted"], "Invalid previous version")
    entry = state["published"].get(parent["metadata"]["version"])
    require(entry and identifier(entry["id"]) == previous, "Previous version differs from the journal")
    compare(inventory(parent), entry["files"])
    return parent, entry


def check_inherited(remote, inherited, previous):
    """Allow only unchanged parent files remaining after zero or more interrupted deletions."""
    require(remote.keys() <= set(inherited) <= previous.keys(), "Unexpected files in version draft")
    compare(remote, {name: previous[name] for name in remote})


def version_draft_id(call, state, save, owner, parent, identity):
    """Create once or recover a unique unsubmitted version when the parent link is stale.

    Persist the intent before POST. On retry only inspect this owner's series.
    Return the candidate ID for separate metadata and file checks. Raise
    Blocked for a preexisting draft, conflicting identity or uncertain retry.
    """
    previous = state["latest"]
    linked = parent["links"].get("latest_draft", "").rstrip("/").split("/")[-1]
    candidates = [
        owned(record, owner, state["concept"])
        for record in listed_deposits(call)
        if not record["submitted"] and str(record["conceptrecid"]) == state["concept"]
    ]
    if state.get("phase") == "versioning":
        require(state["identity"] == identity, "Another version is in progress")
        require(len(candidates) == 1 and linked in ("", previous, candidates[0]), "Ambiguous version draft")
        return candidates[0]
    require(not candidates and linked in ("", previous), "A separate version draft already exists")
    state.update(phase="versioning", identity=identity)
    save()
    response = call("POST", f"{BASE}/{previous}/actions/newversion")
    link = response["links"]["latest_draft"]
    require(link.startswith(f"https://{HOST}{BASE}/"), "Unexpected version endpoint")
    return identifier(link.split("/")[-1])


def check_version_source(draft, parent):
    """Accept an inherited version or a Zenodo reset with matching descriptive metadata."""
    source = parent["metadata"]
    current = draft["metadata"]
    require(current.get("version") in (None, source["version"]), "Unexpected draft version")
    if current.get("version") is None:
        reset = {"doi", "publication_date", "version", "prereserve_doi"}
        require(
            all(current.get(key) == source.get(key) for key in (current.keys() | source.keys()) - reset),
            "Existing draft needs review",
        )


def create(call, state, save, owner, metadata):
    """Create a first draft or recover a version draft belonging to this exact series.

    Persist the intent through save before requesting a new deposit. Validate
    the account, draft identity and inherited inventory before recording the
    draft in state. Raise Blocked on conflicting identities or unowned work.
    """
    previous = state.get("latest")
    if previous:
        parent, entry = previous_version(call, state, owner)
        draft_id = version_draft_id(call, state, save, owner, parent, metadata["version"])
        require(draft_id != previous, "Missing new version")
        draft = call("GET", f"{BASE}/{draft_id}")
        require(owned(draft, owner, state["concept"]) == draft_id and not draft["submitted"], "Invalid version draft")
        check_version_source(draft, parent)
        compare(inventory(draft), entry["files"])
        state["inherited"] = list(inventory(draft))
    else:
        # A lost POST response must never trigger another blind creation.
        deposits = list(listed_deposits(call))
        if deposits and owner is None:
            owner = identifier(deposits[0].get("owner"))
        for entry in deposits:
            owned(entry, owner)
            if metadata["keywords"][0] in entry["metadata"].get("keywords", []):
                raise Blocked("Existing Zenodo series found. Restore the original journal.")
        if state.get("phase") == "creating":
            candidates = [
                owned(d, owner) for d in deposits if not d["submitted"] and str(d["id"]) not in state["before"]
            ]
            raise Blocked(f"Ambiguous creation. Inspect new drafts {candidates} and recover the journal.")
        state.update(phase="creating", before=[str(d["id"]) for d in deposits])
        save()
        try:
            draft = call("POST", BASE, {})
        except Unauthorized:
            state["phase"] = "unauthorized"
            save()
            raise
        if owner is None:
            owner = identifier(draft.get("owner"))
        draft_id = owned(draft, owner)
        require(not draft["submitted"] and not inventory(draft), "Unexpected new deposit")
        state["concept"] = identifier(draft["conceptrecid"])
    state.update(owner=owner, draft=draft_id, phase="draft", identity=metadata["version"], completed=[])
    save()


@contextmanager
def verified_upload(path, expected):
    """Freeze exactly the reviewed bytes, even if local producers change files during PUT."""
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as staged:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
            require(stat.S_ISREG(os.fstat(source.fileno()).st_mode), "Expected regular file")
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                staged.write(chunk)
        require(staged.tell() == expected["size"] and digest.hexdigest() == expected["sha256"], "Changed upload source")
        staged.seek(0)
        yield staged


def deposit(
    token,
    owner,
    folder,
    files,
    metadata,
    blockers,
    publish,
    state,
    save,
    *,
    local,
    on_public,
    review_fields=frozenset(),
):
    """Save the verified files to a private draft or publish after manifest approval.

    Use the authenticated owner and locked local series journal. Persist state
    through save before non-idempotent operations. Draft-only version updates
    inherit missing fields unless explicitly supplied in review_fields.
    Only a publication request without blockers can submit.
    Reconcile existing releases through on_public. Return 1 for an initial
    unapproved publication left in draft, or raise Blocked for unsafe retries.
    """
    call = partial(request, token)

    check_community(call)
    identity = metadata["version"]
    if state.get("owner") is not None:
        require(owner is None or owner == state["owner"], "Journal belongs to another account")
        owner = identifier(state["owner"])
    if owner is not None:
        state["owner"] = owner
    if identity in state["published"]:
        old = state["published"][identity]
        rid = identifier(old["id"])
        owned(call("GET", f"{BASE}/{rid}"), owner, state["concept"])
        doi, published = public(rid, state["concept"], old["files"], identity)
        on_public(local, doi, published, old.get("references", metadata["references"]))
        log(f"NO CHANGE https://{HOST}/records/{rid} {doi}", BackgroundColors.GREEN)
        return
    require(not (publish and state.get("latest") and blockers), "Review required before publishing a new version")
    manifest_hash = next(iter(files.values()))["sha256"]
    if state.get("draft") or state.get("phase") == "versioning":
        require(state.get("manifest") == manifest_hash, "Resume using the original manifest")
    if not state.get("draft"):
        state["manifest"] = manifest_hash
        create(call, state, save, owner, metadata)
        owner = state["owner"]
    rid = identifier(state["draft"])
    path = f"{BASE}/{rid}"
    require(identity == state["identity"], "Another snapshot has an unfinished draft")

    def fetch():
        """Read the journaled deposit and verify the owner, concept and draft ID."""
        draft = call("GET", path)
        require(owned(draft, owner, state["concept"]) == rid, "Draft ID mismatch")
        return draft

    draft = fetch()
    pin_owner(local, owner)
    log(f"Zenodo account {owner}, deposit https://{HOST}/uploads/{rid}")
    if not draft["submitted"]:
        require(state["phase"] != "review", "Community review pending. Check the existing Zenodo submission.")
        require(state["phase"] != "publishing", "Publish pending or ambiguous. Check Zenodo before retrying.")
        community_route(call, rid, owner, state["concept"], select=True)
        log(f"Required community: {COMMUNITY_URL}")
        bucket = draft["links"]["bucket"]
        require(re.fullmatch(r"https://zenodo\.org/api/files/[a-zA-Z0-9-]+", bucket), "Invalid bucket")
        remote = inventory(draft)
        if state.get("inherited"):
            parent, old = previous_version(call, state, owner)
            check_inherited(remote, state["inherited"], old["files"])
            # A lost PUT response or interrupted deletion may leave the new
            # identity already installed. Preserve subsequent manual edits.
            if draft["metadata"].get("version") != identity:
                check_version_source(draft, parent)
                proposal = version_metadata(parent["metadata"], metadata, review_fields) if blockers else metadata
                call("PUT", path, {"metadata": proposal})
                updated = fetch()
                require(
                    not updated["submitted"] and updated["metadata"].get("version") == identity,
                    "Draft version mismatch",
                )
                remote = inventory(updated)
                check_inherited(remote, state["inherited"], old["files"])
            for file in remote.values():
                call("DELETE", path + "/files/" + quote(str(file["id"]), safe=""))
            remote = inventory(fetch())
        state["inherited"] = []
        require(remote.keys() <= files.keys(), "Unrecognized draft files")
        compare(remote, {name: files[name] for name in remote})
        state["completed"] = list(remote)
        save()
        for name in files:
            if name not in remote:
                log(f"Uploading {name}")
                with verified_upload(folder / name, files[name]) as source:
                    call("PUT", bucket.removeprefix("https://zenodo.org") + "/" + quote(name, safe=""), source)
                state["completed"].append(name)
                save()
        uploaded = fetch()
        compare(inventory(uploaded), files)
        if state.get("latest") and blockers:
            require(
                not uploaded["submitted"] and uploaded["metadata"].get("version") == identity, "Draft version mismatch"
            )
        if blockers:
            community_route(call, rid, owner, state["concept"], select=False)
            log("DRAFT. Missing review: " + ", ".join(blockers), BackgroundColors.YELLOW)
            return 1 if publish else 0
        call("PUT", path, {"metadata": metadata})
        draft = fetch()
        compare(inventory(draft), files)
        require(
            all(draft["metadata"].get(k, [] if k == "contributors" else None) == v for k, v in metadata.items()),
            "Review server-normalized metadata",
        )
        route = community_route(call, rid, owner, state["concept"], select=False)
        if not publish:
            log("DRAFT", BackgroundColors.GREEN)
            return
        state["submitted_references"] = metadata["references"]
        state["phase"] = "publishing"
        save()
        try:
            response = call("POST", route, {})
        except Unauthorized:
            state["phase"] = "draft"
            save()
            raise
        if response.get("status") == "submitted":
            state["phase"] = "review"
            save()
        draft = fetch()
    require(
        draft["submitted"] and identifier(draft["record_id"]) == rid,
        "Awaiting publication in the required community. Check Zenodo review status.",
    )
    doi, published = public(rid, state["concept"], files, identity)
    expected = state.pop("submitted_references", metadata.get("references", []))
    state["published"][identity] = {"id": rid, "doi": doi, "files": files, "references": expected}
    state.update(latest=rid, draft=None, phase="published")
    save()
    on_public(local, doi, published, expected)
    log(f"PUBLISHED https://{HOST}/records/{rid} {doi}", BackgroundColors.GREEN)
