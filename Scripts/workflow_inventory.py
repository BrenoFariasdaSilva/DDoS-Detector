"""Extract embedded workflow programs from YAML syntax without executing actions."""

from typing import NamedTuple

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


class WorkflowProgram(NamedTuple):
    """Identify a run block by workflow path, job key and one-based step number."""

    path: str
    job: str
    step: int
    shell: str
    source: str


def _mapping(node: Node | None, where: str) -> dict[str, Node]:
    """Read a mapping without collapsing duplicate keys or accepting YAML merges."""
    if not isinstance(node, MappingNode):
        raise ValueError(f"{where}: expected mapping")
    result: dict[str, Node] = {}
    for key, value in node.value:
        if not isinstance(key, ScalarNode) or key.value in result or key.value in {"", "<<"}:
            raise ValueError(f"{where}: invalid or duplicate key")
        result[key.value] = value
    return result


def _defaults(fields: dict[str, Node], where: str) -> Node | None:
    """Return the local run shell override, leaving inheritance to the caller."""
    if "defaults" not in fields:
        return None
    defaults = _mapping(fields["defaults"], where)
    return _mapping(defaults.get("run"), where).get("shell")


def _shell(choice: Node | None, job: dict[str, Node], where: str) -> str:
    """Select supported explicit shells or the default for a known Linux runner."""
    if choice is not None:
        if isinstance(choice, ScalarNode) and choice.value in {"bash", "sh", "python"}:
            return choice.value
        raise ValueError(f"{where}: unsupported shell")
    runner = job.get("runs-on")
    if isinstance(runner, ScalarNode) and runner.value.startswith("ubuntu-") and "$" not in runner.value:
        return "sh" if "container" in job else "bash"
    raise ValueError(f"{where}: unresolved runner shell")


def workflow_programs(path: str, source: str) -> list[WorkflowProgram]:
    """Read workflow run blocks in document order, excluding external action steps."""
    try:
        root = _mapping(yaml.compose(source, Loader=yaml.BaseLoader), path)
        jobs_node = root.get("jobs")
        for token in yaml.scan(source, Loader=yaml.BaseLoader):
            if isinstance(token, yaml.tokens.AliasToken) and jobs_node:
                if jobs_node.start_mark.index <= token.start_mark.index < jobs_node.end_mark.index:
                    raise ValueError(f"{path}: unsupported job alias")
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: malformed workflow") from error
    jobs = _mapping(root.get("jobs"), path)
    if not jobs:
        raise ValueError(f"{path}: empty jobs")
    default = _defaults(root, path)
    programs = []
    for name, node in jobs.items():
        where = f"{path}:{name}"
        job = _mapping(node, where)
        if "uses" in job and "steps" not in job:
            continue
        steps = job.get("steps")
        if not isinstance(steps, SequenceNode) or not steps.value or "uses" in job:
            raise ValueError(f"{where}: invalid steps")
        inherited = _defaults(job, where) or default
        for index, step in enumerate(steps.value, 1):
            location = f"{where}:{index}"
            fields = _mapping(step, location)
            run = fields.get("run")
            if run is None and "uses" in fields:
                continue
            if not isinstance(run, ScalarNode) or not run.value.strip() or "uses" in fields:
                raise ValueError(f"{location}: invalid run block")
            shell = _shell(fields.get("shell", inherited), job, location)
            programs.append(WorkflowProgram(path, name, index, shell, run.value))
    return programs
