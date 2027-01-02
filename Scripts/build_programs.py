"""Resolve reviewed build inputs for declaration discovery without invoking Make or a shell."""

from hashlib import sha256
import re

from Scripts.example_inventory import ExampleSite, Program, example_sites
from Scripts.make_inventory import MakeSite, make_sites
from Scripts.workflow_inventory import WorkflowProgram

# Only this step binds PY to venv interpreters on both platforms and passes an inline program.
_RENDER_STEP = "86e48330f21918ebb2ea39e4977f6e4b27f888479e66dc296baf00b5e062ee97"


def workflow_sites(step: WorkflowProgram, revision: str) -> list[ExampleSite]:
    """Authorize the renderer's interpreter alias only after checking the complete step."""
    aliases = None
    if (step.path, step.job, step.step) == (".github/workflows/table-images.yml", "render", 3):
        if sha256(step.source.encode()).hexdigest() != _RENDER_STEP:
            raise ValueError(f"{step.path}: review changed renderer interpreter")
        aliases = {"$PY": "python"}
    return example_sites(step, revision, aliases=aliases)


# Bind the log path, file comprehension, tool arguments and all CHECK_PYTHON callers.
# Recheck these lines for executable syntax or declarations before accepting any change.
# Keep earlier selections for historical comparisons. Literal help can also
# mention LOG_DIR, CHECK_PYTHON and TRACKED_PYTHON without executing recipes.
_BUILD_INPUTS = {
    "1759e9544c6c3b75ae960949bcd5ffd2eb59c4e1a9878775f05f3d8fd0a782be",
    "84329ca15cf16ea237c9dde69227c567a4ef5d406c9a0c2b2ded276f09740d73",
    "94a317b7b7c0b58580662254f319ca248ed496c4b4622592b0e087d440fac2b1",
    "95d1921c28ccdbb39aa8e179850a9c063ac1aeda9ab233db5cf5039b22afc9ad",
    "b7342a788e31f0ea26e7609083aaf2372c6086d3fe5918770117e6cff98a1acb",
    "3a412c78fab64f2d199014cc03a1f1075cf43cee9786510bfb4ac59b949f0a8e",
    "f599e2a8b01147ada8a1b9f4041edff7c215ec6d838545415b5cd704c704b8ef",
    "dc067f41d8af1cbe1aeee6c286d9328aad02262379477872c903925eca764a91",
    "966ba9b6fe9d24ee1b5c127479c96bb1c63ff59abc7f836ff5922459be7b7bdf",
    "9aea08aa5a0402e327f6bb945888eacd6853d20397e16f06580415e2fa775a7e",
    "d63040734cf9b7bec57ce1ba03dd856fc941d029c1287c6bc76604870bebac96",
    "f7fc3531ee0ee7478ea1da7da20426afbbf1b12cb85db3cd52ec1be52cf9d6fa",
    "21122b4a31273e5dbfb118d70980fa98693454945e9a5bfc5fc5cf52c3628e31",
    "09cdb31b2f3618ca285bc6ac7e062595956f3e9ca89de941725c5bbe8ba46f45",
    "4564cfdac404fc9c64d34272e57a99e34bbed86fbf9cab4e77cb35cd7e3db002",
    "debd29f472fd09ce67f9948a4f2155e97918e4b47647d97742c58be9e3c7df29",
    "74f96501ed44a1af84816427986d5570f2bea61d2c6c9167f1bce34538d88043",
    "60f1b05df00f07fab6cd777ff65703c88ff919054671812f21b8ce10412322ff",
}
_TEMPLATES = {
    "ENSURE_LOG_DIR.<python>": ("LOG_DIR",),
    "CHECK_PYTHON.<python>": ("1", "2", "TRACKED_PYTHON"),
    "<recipe>.<python>": ("TRACKED_PYTHON",),
}


def _project(site: MakeSite, reviewed: bool) -> str:
    """Keep byte offsets while modeling the reviewed data slots with inert tokens."""
    if not site.references:
        return site.source
    if not reviewed or _TEMPLATES.get(site.name) != site.references:
        raise ValueError(f"{site.path}:{site.line}: unsupported Make program references")
    text = site.source
    for ref in site.references:
        marker = "$(" + ref + ")"
        value = {"TRACKED_PYTHON": "[]", "2": ""}.get(ref, "x")
        text = text.replace(marker, value.ljust(len(marker)))
    return text


def build_sites(path: str, source: str, revision: str) -> tuple[list[MakeSite], list[ExampleSite]]:
    """Return Make bindings and nested declarations separately, counting each template once."""
    lines = source.split("\n")
    inputs = re.compile(r"\b(CHECK_PYTHON|TRACKED_PYTHON|COMMA|LOG_DIR)\b")
    selected = "\n".join(line for line in lines if inputs.search(line))
    reviewed = path == "Makefile" and sha256(selected.encode()).hexdigest() in _BUILD_INPUTS
    bindings = []
    examples = []
    for site in make_sites(path, source):
        if site.kind == "binding":
            bindings.append(site)
            continue
        where = f"{path}:{site.line}"
        raw = lines[site.line - 1].encode()[site.column :].decode()
        prefix = re.match(r"""(?:\$\(\s*shell\s+|["'])""", raw)
        if not prefix or not raw.startswith(site.source, prefix.end()):
            raise ValueError(f"{where}: unmapped Make program")
        program = Program(path, site.kind, _project(site, reviewed), site.line, site.column + prefix.end())
        examples.extend(example_sites(program, revision))
    return bindings, examples
