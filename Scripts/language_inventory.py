"""Reconcile first-party declarations across tracked languages without importing application code."""

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from Scripts.build_programs import build_sites, workflow_sites
from Scripts.container_inventory import container_commands
from Scripts.embedded_inventory import Inventory, embedded_inventory
from Scripts.example_inventory import ExampleSite, Program, example_sites
from Scripts.generated_sources import generated_sources
from Scripts.javascript_inventory import JavaScriptSite, javascript_sites
from Scripts.make_inventory import MakeSite
from Scripts.make_rules import REVIEWER, reviewer_template
from Scripts.markdown_examples import markdown_sites
from Scripts.python_contracts import Contract, contracts
from Scripts.python_declarations import Declaration, revision_sources
from Scripts.source_inventory import NON_SOURCE, classify, tracked_paths
from Scripts.workflow_inventory import workflow_programs


class LanguageInventory(NamedTuple):
    """Keep direct declarations, projected sites and generated copies separate for coverage reports."""

    revision: str
    categories: dict[str, str]
    generated: dict[str, str]
    python: list[Declaration]
    javascript: list[JavaScriptSite]
    bindings: list[MakeSite]
    examples: list[ExampleSite]
    embedded: Inventory
    contracts: tuple[Contract, ...] = ()
    reviewer_source: str = ""
    source_digests: dict[str, str] | None = None


def language_inventory(root: Path, revision: str | None = None) -> LanguageInventory:
    """Read all tracked paths at one commit or in the checkout and fail on unreconciled inputs.

    Direct Python includes stubs. Shell definitions and nested build programs
    retain physical locations in examples. Embedded Python and browser callbacks
    retain their own host evidence. No documentation quality is inferred.
    """
    if revision is None:
        label = "checkout"
        categories = {path: classify(path) for path in tracked_paths(root)}
        files = {path: (root / path).read_bytes() for path, kind in categories.items() if kind != "media"}
    else:
        label, files = revision_sources(root, revision, all_files=True)
        categories = {path: classify(path) for path in files}
    generated = generated_sources(files, revision=revision is not None)
    bindings, examples = build_sites(REVIEWER, reviewer_template(files["utils/reviewer.py"].decode()), label)
    javascript: list[JavaScriptSite] = []
    modules: dict[str, bytes] = {}
    documents: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    for path, kind in sorted(categories.items()):
        if kind in NON_SOURCE or kind == "media":
            continue
        data = files[path]
        digests[path] = sha256(data).hexdigest()
        if kind in {"Python", "Python stub"}:
            modules[path] = data
        elif kind == "Markdown":
            documents[path] = data
        elif kind in {"JavaScript", "HTML", "SVG"}:
            javascript.extend(javascript_sites(path, data.decode()))
        elif kind == "Shell":
            examples.extend(example_sites(Program(path, "shell", data.decode()), label))
        elif kind == "Workflow":
            for step in workflow_programs(path, data.decode()):
                examples.extend(workflow_sites(step, label))
        elif kind == "Dockerfile":
            for command in container_commands(path, data.decode()):
                examples.extend(example_sites(command, label))
        elif kind == "Make":
            definitions, programs = build_sites(path, data.decode(), label)
            bindings.extend(definitions)
            examples.extend(programs)
        elif kind == "CSS":
            # Reviewed style rules and media queries only. New bytes require source inspection.
            stylesheets = {
                "Dashboards/research/augmentation.css": (
                    "debc8b1418d9c7fdbe8c281c7a76715ae6f353c3534821f39f25e2ab46b73213"
                ),
                "website/public/evidence.css": "bb0c5abcd314c5099dba3281773db1f3f1f75490571bcfcaefe13f8a8c3e56aa",
                "website/public/interaction.css": "bef57abf998536fadfd36f946c05463e993f254206e923fba110863d55f1d810",
                "website/public/routes.css": "5e733ac09e4acad9c42b1543a6c90ff47191a23c84dbd279bab44c3e05db86b9",
                "website/public/studio.css": "ee87ae99e2df51d4e570235aedfcb47136043f3377ca4e573417d21cc4bbec25",
                "website/public/site.css": "1114d226c180fcd56741475e178c7a5385ebcaca1f74584ea477f8723d49f531",
            }
            accepted = {stylesheets.get(path)}
            if revision is not None and path == "website/public/studio.css":
                accepted.add("5e56fe205fe2c150b86edb0857a2266bb0865e1937d0d0ece996a5574fc15426")  # Before #997
                accepted.add("0a6e4e60f94992aae30d7ab14b5b66b6eb4701250b1ed050d38d2f32e92584df")  # Before #976
            if revision is not None and path == "website/public/interaction.css":
                accepted.add("d559f2eb758b276584b673fa143ab816ac974f83f5ad98820a618144833ef046")  # Before #997
                accepted.add("3fc3e1a2c51f850d4eee65d743b93a86899966092329365ec16cc6270b9a342b")  # Before #976
            if revision is not None and path == "website/public/routes.css":
                accepted.add("7b01b0d9b5f97bcbf894164c203240f27214460086d9b1deb81b377160f9a630")  # Before #976
            if revision is not None and path == "website/public/site.css":
                accepted.add("cef2f7ba626f9e2e1f214dcff23b1be6053fe22c063de16c507ccb31c5ab3324")  # Before #997
                # Previously reviewed releases must remain readable as comparison bases.
                accepted.update(
                    {
                        "b12bad9a52af1efa0bbf2ce2cc5a1154fb0d054f1bb43dcdc10a5fec71d5f80b",  # #976
                        "7f72118061dacf697d653ce28276298a5913249e384fd3c27da5f70de1c14f90",  # #973
                        "225afa6b2e5e7412573d67617ec4712eeb0422db30fc8c312a1d7cde328bcaf1",  # #966
                        "9a3050227a1c3f957947d810734198fcab769104030959d458adacc5250d9565",  # #971
                        "a567ecd9e376d84ab50cfc2627156c9e5285bca659888416efeba3effbbd0f06",  # #943
                        "039cbc7534cb7e765fc6d964dac486806cb7d6cb042632f2e46eaf31d256bd0b",  # #907
                        "e21b4f90e8dd80938cf820a55c3de078d23a868c99a3ad1996f3a4f2854dfb7b",  # #793
                        "b05fd0aa85dc3b578e91820f098eda0c7d03151f9f5d02a236085363683553c2",  # #794
                        "c00629f2873f88718b0dc6700c0c709efc66fefeaef575c2e7d82e3a4ff77cf7",  # #795
                        "7fcb5dbadcacdc211656288230726507740c5ba0c2e9ab7e81d1a2506e1ae0ad",  # #796
                        "4e1a86cab883e406c1675f9f7ad7e6e2730fba1dab54062fa0c2fb4bf773b1a5",  # #797
                        "b86d089c386a54752bc1557658ca8b176b4350b1ee53681b489153c6b9898d89",  # #798
                        "2e6f3290764fe57d152a36d7e9b5eb18d49bd47be2ca4adde726d3ed881be68e",  # #799
                        "ff9fb4f757cffc15f8e71105c6c88cdac412e4e46c7aa14c60de2ef0e4b46e97",  # #800
                        "e8b34c601de3e308d33dca702cec77d79c341e12a5b12e0896a2fb522fd82ed6",  # #802
                        "873b07ff6dce552701f365c4721451ab747286872edc0da9093b7d6d0d879711",  # prior release
                        "0b52f0f564e6d324b6b7c5c8a65f546fcc0f4d9e808139bea46f9edca3d9487f",  # prior release
                        "0dd686f98c5aadca032e74a8d8a3c5e65c996028e0406db4b27ea368197067e0",  # prior release
                    }
                )
            if sha256(data).hexdigest() not in accepted:
                raise ValueError(f"{path}: review unsupported stylesheet")
        else:
            raise ValueError(f"{path}: unsupported source category {kind}")
    examples.extend(markdown_sites(documents, label))
    direct = tuple(item for path, data in modules.items() for item in contracts(path, data, label))
    python = [item.site for item in direct]
    if not python or "Makefile" not in files:
        raise ValueError(f"{label}: missing Python inventory or Makefile")
    try:
        embedded = embedded_inventory(
            modules,
            label,
            files["Scripts/embedded_sources.tsv"].decode(),
            evidence=files["Scripts/embedded_decisions.tsv"].decode(),
        )
    except KeyError as error:
        raise ValueError(f"{label}: missing inventory input {error}") from error
    embedded.require_complete()
    return LanguageInventory(
        label,
        categories,
        generated,
        python,
        javascript,
        bindings,
        examples,
        embedded,
        direct,
        modules["utils/reviewer.py"].decode(),
        digests,
    )
