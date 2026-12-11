"""Exact notification-only source revisions preserve established scientific identities."""

import ast
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path

import psutil
import pytest

from utils import oom_artifact
from utils.ga_execution import GA_SOURCE_NAMES, RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS, semantic_sources
from utils.oom_supervisor import SUPERVISED_ENV

ROOT = Path(__file__).resolve().parents[1]

SOURCE_BASELINES = {
    'main.py': {
        'raw': 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
        'ast': '9ee51eb10c1a490d67ad502d3ce12912d9c09e12fd5c864c1dac5dac69c3d8d4',
    },
    'dataset_converter.py': {
        'raw': '0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c',
        'ast': '21839a587bcb24d37d5dd6c033d2cd8dd79466386d3924761ccfb6e09fb7df93',
    },
    'dataset_descriptor.py': {
        'raw': 'f380d26e6b16b43db1f44d4578e0781c307cfd17a28fe604875ca61d5d1a1f4d',
        'ast': 'fd276d78a29ee30441a6c02f9d8c1d6030daa42bb9d05333ec7bdec03bb1252f',
    },
    'pca.py': {
        'raw': '15e7363e50a323841e3c637cb6338c569bd9b785fb9cb482d785a4474f63d6df',
        'ast': '7a2d03d36392ee5dd279d5fff2531b266a205baa8f3c64cdfb67842216923c3b',
    },
    'rfe.py': {
        'raw': 'f028ce1c5219566ea7759498849a1a665b9a2887d0f307557b9973400f70f4b5',
        'ast': '7db6baf11ffb2b38d025fdd4df4b5c78e0bd396a3759bf424a89fe5a19ff5d0f',
    },
    'extratrees.py': {
        'raw': 'ac181bb8ebcaeb2e4988660584bb515fc280b2b687d9e0a3f345ede10f2408e8',
        'ast': 'a485fbfd7367ec794c1083e44510d749f0e06400c12db397c94d98cb573e636b',
    },
    'genetic_algorithm.py': {
        'raw': 'ff1dbc5cc47ba8b047ef667e6c1456ada43f5d322368a27e34c6b49eb6d234a2',
        'ast': '66b81f815a1d047a30362dc0406b4742e9151ff0faad812bad9ca86e1f593a99',
    },
    'wgangp.py': {
        'raw': '816ad1998c0a32e77de04b498c299cfb7a09ffcdfb1abeb41f063a3f71efc96d',
        'ast': '411e186f710a1192f65a1ac4c69ea3eb03198e9378b6e3289448eb3f87f1415d',
    },
    'stacking.py': {
        'raw': '6d782e54f819251838a6d7e94bbe3b8085194072703e62f81e6b6e3948f5809a',
        'ast': '61a98825d309f1a016e89da8b7388d04511d606f74756035f9dc9f7d5e550093',
    },
    'utils/oom_artifact.py': {
        'raw': '7034d72323a7211b48feee246cfc52ffa7cc71b0888ae309811c7668cd0807e6',
        'ast': '41d8b93fb49c844feb6c904ce4080ff70adff27cf2d27622187f2af40c958af8',
    },
    'utils/hpo_progress.py': {
        'raw': 'ecea7e52ae79bf5f43695160bc5cac4e5f0f7ccffae442400967f71f4b63df2c',
        'ast': '55aadac5cf3865358f68b477a7346dbf7166b94e840abcf5e294e1dcc8205760',
    },
    'utils/wgangp_checkpoints.py': {
        'raw': 'fd987d9656314d49e324d745eb7f7fbf974d421c77c7b90ce7b431fabbc65485',
        'ast': '763cbb8d9b0b81301e940f5cb395c130e8ae0ccc32b3f0daeca611a130a5da05',
    },
    'utils/stacking/notifications.py': {
        'raw': '5579264d1a4e2901c19ee150c615b7c926bd17ffc2b58f140c5e271902498e42',
        'ast': '52638c90f3c02d3549c996836b08de665c35ab1330d14390446f487db1bdc4c1',
    },
}

NOTIFICATION_CALLS = {
    'main.py': {'1b9e869d7095895624bb1bbf1f88a89d0c47bf663e6e82bd29204d23a594134d': 1},
    'dataset_converter.py': {'789c38f8a9fd7be0a691eb95ea6690e5cea3c077f87be9e0600dd5c53cc89fa5': 2},
    'dataset_descriptor.py': {'450173089f88bdcccc00069289d18a7a443447c9e75908a849ebbbee4bc05587': 1},
    'pca.py': {'0c7edecb6204992703e618fdef7f22e98c4c98286c43eeec51ec17ce3234ccf8': 1},
    'rfe.py': {
        'bd5d3f94cb31289c12d504da31045cf7dc7a1824e8770dda4a71ae83f008720d': 1,
        '12201c7ae20d43971db2b649d063e811f177901a1365c976a9e65a89feb366b5': 1,
    },
    'extratrees.py': {'1a06a912a8a79151134c5381723d4295ac643367ee3f0f3363e4b12e23c5c9ae': 1},
    'genetic_algorithm.py': {
        'b1bedd3143720f9caf0684250e634ba2dfdd0655eec7aa97ce7c10bfef61833b': 1,
        '7018d34c1145c6198279c45360ce90f047e567b0f939e9c01e5c88aed5b50517': 1,
    },
    'wgangp.py': {'28d749d53659628092b8d23f752b6dc82929381bbcd501a6100a85e9990dfd73': 1},
    'stacking.py': {'5b2a9311444891ee3570a61a9ee8462f58f87a660c2f15d93a4ddd1fdc4f0dbc': 1},
    'utils/hpo_progress.py': {'64eaee7a81d7287b7034b2ed5ddbc61e30284289a97caf397928ec14a4d8444f': 1},
    'utils/wgangp_checkpoints.py': {'d6ad6ef0dfa31a053e36680ddc28d729e75faae2679b94a818fe9b26f783b6a3': 1},
    'utils/stacking/notifications.py': {'2227edafc4644e5c649b5af54561706c62be8a6c99a10742134a8deb9878f0a5': 1},
}

NOTIFICATION_GUARDS = {
    'dataset_converter.py': {'9c18ba3df4277463d5b0474c0182d74029e5c0c2e53c07a5e922a766db161ac3': 2},
    'utils/hpo_progress.py': {'cc5640211dd13b72d7ce76e99a88d71ff7e69aa53881f051879fa8b739305cf0': 1},
}

SOURCE_HASH_CALLS = {
    'main.py': {'a54d6016f06358b31674c2fa71f25b9db32d98f57893c21a8a8f341124474ebd': 1},
    'dataset_converter.py': {'a54d6016f06358b31674c2fa71f25b9db32d98f57893c21a8a8f341124474ebd': 1},
    'dataset_descriptor.py': {'a54d6016f06358b31674c2fa71f25b9db32d98f57893c21a8a8f341124474ebd': 1},
    'pca.py': {'70eeddd5d41153fe300ba7d02aeb2c2627fefa7545a24b39aaa64fd6ea3ab715': 1},
    'rfe.py': {'70eeddd5d41153fe300ba7d02aeb2c2627fefa7545a24b39aaa64fd6ea3ab715': 1},
}


def _digest(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


class NotificationOnlyEdits(ast.NodeTransformer):
    """Undo only the finite reviewed additions, never arbitrary notification-shaped code."""

    def __init__(self, name):
        self.name = name
        self.calls: Counter[str] = Counter()
        self.guards: Counter[str] = Counter()
        self.source_calls: Counter[str] = Counter()

    def visit_Module(self, node):
        if self.name == "utils/oom_artifact.py":
            added = {"scientific_source_sha256", "record_validated_recovery", "record_recovery_completion"}
            node.body = [
                item
                for item in node.body
                if not (isinstance(item, ast.FunctionDef) and item.name in added)
                and not (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and item.target.id == "_SCIENTIFIC_SOURCE_COMPATIBILITY"
                )
            ]
        return self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module == "utils.oom_artifact":
            added = {"record_validated_recovery", "record_recovery_completion", "scientific_source_sha256"}
            assert all(alias.asname is None for alias in node.names if alias.name in added)
            node.names = [alias for alias in node.names if alias.name not in added]
            if not node.names:
                return None
        return node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id in {"record_validated_recovery", "record_recovery_completion"}:
                digest = _digest(node.value)
                assert digest in NOTIFICATION_CALLS.get(self.name, {}), "unreviewed notification call"
                self.calls[digest] += 1
                return None
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "scientific_source_sha256":
            digest = _digest(node)
            assert digest in SOURCE_HASH_CALLS.get(self.name, {}), "unreviewed source hash call"
            self.source_calls[digest] += 1
            node.func.id = "file_sha256"
        return self.generic_visit(node)

    def visit_If(self, node):
        original = _digest(node)
        self.generic_visit(node)
        if not node.body:
            assert original in NOTIFICATION_GUARDS.get(self.name, {}), "unreviewed notification guard"
            assert not node.orelse
            self.guards[original] += 1
            return None
        return node


def original_tree(name, text=None):
    tree = ast.parse((ROOT / name).read_text() if text is None else text, type_comments=True)
    visitor = NotificationOnlyEdits(name)
    tree = visitor.visit(tree)
    assert visitor.calls == Counter(NOTIFICATION_CALLS.get(name, {}))
    assert visitor.guards == Counter(NOTIFICATION_GUARDS.get(name, {}))
    assert visitor.source_calls == Counter(SOURCE_HASH_CALLS.get(name, {}))
    return tree


@pytest.mark.parametrize("name", SOURCE_BASELINES)
def test_reviewed_hooks_leave_every_original_scientific_ast_unchanged(name):
    assert _digest(original_tree(name)) == SOURCE_BASELINES[name]["ast"]


@pytest.mark.parametrize("name", SOURCE_BASELINES)
def test_additional_executable_changes_are_not_treated_as_notification_edits(name):
    text = (ROOT / name).read_text() + "\n_unreviewed_scientific_setting = 1\n"
    assert _digest(original_tree(name, text)) != SOURCE_BASELINES[name]["ast"]


def test_notification_guards_and_call_arguments_require_exact_review():
    text = (ROOT / "utils/hpo_progress.py").read_text()
    with pytest.raises(AssertionError, match="unreviewed notification guard"):
        original_tree("utils/hpo_progress.py", text.replace("event.completed > 0", "unreviewed_side_effect()"))
    text = (ROOT / "genetic_algorithm.py").read_text()
    with pytest.raises(AssertionError, match="unreviewed notification call"):
        original_tree("genetic_algorithm.py", text.replace("RNG restored", "changed metadata", 1))


@pytest.mark.parametrize("name", SOURCE_HASH_CALLS)
def test_only_exact_reviewed_source_bytes_keep_the_previous_raw_identity(name, tmp_path):
    source = ROOT / name
    assert oom_artifact.scientific_source_sha256(source) == SOURCE_BASELINES[name]["raw"]
    assert oom_artifact.file_sha256(source) == hashlib.sha256(source.read_bytes()).hexdigest()
    changed = tmp_path / source.name
    changed.write_bytes(source.read_bytes() + b"\n# further revision\n")
    assert oom_artifact.scientific_source_sha256(changed) == oom_artifact.file_sha256(changed)
    assert oom_artifact.scientific_source_sha256(changed) != SOURCE_BASELINES[name]["raw"]
    link = tmp_path / "alias.py"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="not a regular artifact"):
        oom_artifact.scientific_source_sha256(link)


def test_ga_operational_hooks_preserve_the_finite_semantic_identity():
    sources = tuple((ROOT / name).read_text() for name in GA_SOURCE_NAMES)
    assert semantic_sources(sources) == RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS
    changed = list(sources)
    changed[0] = changed[0].replace("configured == 0", "configured == 1", 1)
    assert changed[0] != sources[0]
    assert semantic_sources(changed) != RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS


IDENTITY_FUNCTIONS = {
    "main.py": "_main_source_identity",
    "dataset_converter.py": "conversion_source_identity",
    "dataset_descriptor.py": "_descriptor_report_identity",
    "pca.py": "_pca_recovery_identity",
    "rfe.py": "_rfe_recovery_identity",
}


@pytest.mark.parametrize("name", IDENTITY_FUNCTIONS)
@pytest.mark.parametrize("boot_owned", [False, True])
def test_native_identity_is_exactly_equal_before_and_after_notification_hooks(name, boot_owned, tmp_path, monkeypatch):
    if boot_owned:
        monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "original-logical-run")
    else:
        monkeypatch.delenv("DDOS_DETECTOR_BOOT_RUN_ID", raising=False)
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    source = tmp_path / "dataset.csv"
    source.write_text("a,label\n1,0\n2,1\n")
    script = ROOT / name
    config = {"scientific": {"seed": 7, "features": ["a"]}}

    def legacy_hash(path):
        return SOURCE_BASELINES[name]["raw"] if path.resolve() == script else oom_artifact.file_sha256(path)

    shared = dict(
        Path=Path,
        hashlib=hashlib,
        json=json,
        os=os,
        psutil=psutil,
        __file__=str(script),
        SUPERVISED_ENV=SUPERVISED_ENV,
        DEFAULTS=config,
        CONFIG=config,
        cfg=config,
        SAMPLE_SIZE=100,
        CROSS_N_FOLDS=2,
        CPU_PROCESSES=1,
        N_JOBS=1,
    )
    scopes = []
    for tree, file_hash in [
        (original_tree(name), legacy_hash),
        (ast.parse(script.read_text(), type_comments=True), oom_artifact.file_sha256),
    ]:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == IDENTITY_FUNCTIONS[name])
        scope = {**shared, "file_sha256": file_hash, "scientific_source_sha256": oom_artifact.scientific_source_sha256}
        exec(compile(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]), str(script), "exec"), scope)
        scopes.append(scope)

    def call(scope):
        function = scope[IDENTITY_FUNCTIONS[name]]
        if name == "main.py":
            return function([str(source)])
        if name == "dataset_converter.py":
            return function(str(source))
        if name == "dataset_descriptor.py":
            return function(config, [str(source)], tmp_path / "report.txt", False)
        if name == "pca.py":
            return function(str(source), [1], False, 1, 7, True, True)
        return function(source, oom_artifact.file_sha256(source), 1, 1, "random_forest", 7)

    previous, current = [call(scope) for scope in scopes]
    assert current == previous
    source.write_text("a,label\n10,0\n20,1\n")
    assert call(scopes[1]) != current
