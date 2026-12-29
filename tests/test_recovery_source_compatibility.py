"""Exact reviewed operational revisions preserve established scientific identities."""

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
DELIVERY_SOURCE_EDITS = json.loads((ROOT / 'tests/fixtures/telegram_notification_source_edits.json').read_text())

# Target resolution, header validation and AutoML exports change the scientific AST.
# Retain the exact allocation escape counts and every fallback check.
ALLOCATION_GUARDS = {
    'stacking.py': ('1b3be76120311ddbe0410c84723193ce46424d9d22b4b017a58e2a11c66337c7', 5),
    'utils/stacking/artifact_context.py': ('983326f85cc1b4f43de610cb1cb8aac9d473c382cdd9ccde077bf27b3836a815', 1),
    'utils/stacking/automl_pipeline.py': ('6412bb6142aff3d24a5ae1d2d0e5b8db1ff9af7f2ca0abb7e0b208a631d832d9', 6),
    'utils/stacking/best_result_messages.py': ('06e756eaf84411927969bf7eafad5d08d6ab4bd3fc0c34c0948295c7a4cadc5e', 1),
    # Cache order reporting preserves all three allocation guards.
    'utils/stacking/cache_storage.py': ('f3c95b8627d214f175692259e58b7533d0fe6837fca2e90132e41169dd6e8723', 3),
    # Reviewed HPO routing/provenance changes; all allocation escapes remain required.
    'utils/stacking/classifier_hyperparameters.py': (
        'b07f68b8596c5a4b077e750e255bd344a41ad6f500744511a018292751e5ab6d',
        12,
    ),
    'utils/stacking/classifier_execution.py': ('6237277df51500a85d7506c79dae4070595237fc8ee189ca1530a63217cd70d5', 7),
    'utils/stacking/confusion_matrix_publication.py': (
        '3482776cf0341a118373d570f4e48153c5223d31538cbd456e9bd95071126615',
        1,
    ),
    'utils/stacking/dataset_discovery.py': ('a4c36f77e752f3627a7260d9c58720390fffd4e9f7f3517da7445f591f467b5f', 2),
    'utils/stacking/dataset_evaluation.py': ('eb2e56b97b06eb370926042bb931259ce5bc764b6273bcce47a2321ba05d90ad', 1),
    'utils/stacking/dataset_evaluation_plan.py': (
        'b0da3f1f60837d95005f2538518b0c5f46f0cec5543db2096076a2b84421aa96',
        1,
    ),
    'utils/stacking/explainability_pipeline.py': (
        'b455d22769db3bab81344a6f690ee01e5572c43279d01a42e37aa1e57902d27f',
        15,
    ),
    'utils/stacking/feature_artifact_loading.py': (
        'cdd797805fd2abc4f9ae200149a9664979462064a07d657b269f173d772ea470',
        6,
    ),
    'utils/stacking/feature_sets.py': ('7b0d8315f67900e6f72cfb91f321cd228cc07a4dae9d71e6320fc8a5fa813cfc', 1),
    'utils/stacking/feature_visualization.py': ('4e1849bbd3cf1716b930ac31541ed1b65aeb376623a9f26f96de0d109bdfa732', 4),
    'utils/stacking/historical_model_recovery.py': (
        '3215e371b96e79d3d184fef7009c1d8a777945139218fa36aa2e3f59328d0fe1',
        5,
    ),
    'utils/stacking/input_formats.py': ('a3a225b7af053c3e3434b23388136a6126cf72cb226685d18f3b4a0ede9d3039', 3),
    'utils/stacking/model_artifact_identity.py': (
        '052fdd095e0a9238f1ffc9f68b99ae4dd5a6fe56f28b7aaf06ad1e9032fd8c49',
        1,
    ),
    'utils/stacking/model_artifacts.py': ('7534f2116fa9aa5f54d3f1573e442df4d17073dce3e1ea4962890f3053e895b4', 9),
    'utils/stacking/path_orchestration.py': ('392f3585633ba8f55be4d90b7f5c589cadac18b363d587e1e0598bbcb8318afd', 2),
    'utils/stacking/preprocessing_pipeline.py': ('d5246cf806b3fcdaf0e095440e5c203a80116ec260ceb0c73b5eb2c4ca8e2984', 2),
    'utils/stacking/reporting_pipeline.py': ('2c2ed4f1a8cbdb0c767bb732508dde209b13e6a20aec95f2a79c581c3eacf9f5', 2),
    'utils/stacking/result_metadata.py': ('604b9c6555fba3390083219114ecb546dccadf420057495ffa1a91d79948937b', 3),
    'utils/stacking/result_serialization.py': ('074c61d1dfeac8a8a40e3bf21f7a2d69b660b11fa53862c492f8338ec2ede4e3', 8),
    'utils/stacking/run_storage.py': ('d49283085585325e0c6f00859342da3e721d18722c1a876497d4de64693bb616', 1),
    'utils/stacking/saved_evaluation_evidence.py': (
        '6ae92299c48467effd4cac00f7fd9b43fd3e3cdf220199426782d00aa32c93fc',
        4,
    ),
    'utils/stacking/statistics_cache.py': ('21498406bfe4a2f32eabc5b3fc7280304c29fc07e4a3126601678b094d75cb98', 0),
    'utils/stacking/worker_lifecycle.py': ('edf3f320db6ca36af109f088eb79d0c5a8c6a632486207970506f73d4cb2de37', 3),
}

SOURCE_BASELINES = {
    'main.py': {
        'raw': 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
        'ast': '9ee51eb10c1a490d67ad502d3ce12912d9c09e12fd5c864c1dac5dac69c3d8d4',
    },
    'dataset_converter.py': {
        'raw': '0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c',
        'ast': '21839a587bcb24d37d5dd6c033d2cd8dd79466386d3924761ccfb6e09fb7df93',
    },
    # Pin constrained sampling, live workspace checks and paired publication.
    # Keep the previous raw identity to verify scientific changes invalidate it.
    'dataset_descriptor.py': {
        'raw': '95c2c40daac5ad16dff4e484505c4d193c01062b4117f1622af0dac53886afbd',
        'ast': '527382239351c02d09ab3ab51a39d63b4a5c6dfa8bb9de21db62575a01bdba24',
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
        'ast': '436090afa24a151111053f1f097d768c00329d410cd544f21f490b0bcd3c4f2a',
    },
    'genetic_algorithm.py': {
        'raw': 'ff1dbc5cc47ba8b047ef667e6c1456ada43f5d322368a27e34c6b49eb6d234a2',
        'ast': '66b81f815a1d047a30362dc0406b4742e9151ff0faad812bad9ca86e1f593a99',
    },
    'wgangp.py': {
        'raw': '816ad1998c0a32e77de04b498c299cfb7a09ffcdfb1abeb41f063a3f71efc96d',
        'ast': '411e186f710a1192f65a1ac4c69ea3eb03198e9378b6e3289448eb3f87f1415d',
    },
    'utils/oom_artifact.py': {
        'raw': '7034d72323a7211b48feee246cfc52ffa7cc71b0888ae309811c7668cd0807e6',
        'ast': 'cb90fd85aeff466db8fb969238bd122ca6eac63938389cbc0ed9baeb2621cb4b',
    },
    'utils/hpo_progress.py': {
        'raw': 'ecea7e52ae79bf5f43695160bc5cac4e5f0f7ccffae442400967f71f4b63df2c',
        'ast': '55aadac5cf3865358f68b477a7346dbf7166b94e840abcf5e294e1dcc8205760',
    },
    'utils/wgangp_checkpoints.py': {
        'raw': 'fd987d9656314d49e324d745eb7f7fbf974d421c77c7b90ce7b431fabbc65485',
        'ast': '763cbb8d9b0b81301e940f5cb395c130e8ae0ccc32b3f0daeca611a130a5da05',
    },
}

# Includes reviewed winner reporting, Target labels, table layout pre-shutdown sound and null-target split lookup.
GA_LOCK_REVIEWED_SOURCE_AST = 'e1856b1186b2062d7d546c6d32086b26ae107740dc8c3c0b1cbf86ffe5fbe45f'
GA_LOCK_REVIEWED_DELIVERY_AST = '7676c549344781fd0b4712764a4ca897762b2586a0e029824e6e5544d9023a94'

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


class NotificationDeliveryEdits(ast.NodeTransformer):
    """Restore exact reviewed notification nodes to the verified integration base."""

    def __init__(self, entries):
        self.entries = {entry['candidate_ast_sha256']: entry for entry in entries}
        self.seen: Counter[str] = Counter()

    def visit(self, node):
        digest = _digest(node)
        if digest not in self.entries:
            return super().visit(node)
        entry = self.entries[digest]
        assert type(node).__name__ == entry['candidate_kind']
        self.seen[digest] += 1
        if entry['baseline_source'] is None:
            assert entry['baseline_kind'] is None and entry['baseline_ast_sha256'] is None
            return None
        mode = 'eval' if entry['baseline_kind'] == 'Call' else 'exec'
        parsed = ast.parse(entry['baseline_source'], mode=mode, type_comments=True)
        previous: ast.AST
        if isinstance(parsed, ast.Expression):
            previous = parsed.body
        else:
            assert isinstance(parsed, ast.Module)
            previous = parsed.body[0]
        assert type(previous).__name__ == entry['baseline_kind']
        assert _digest(previous) == entry['baseline_ast_sha256']
        return previous


def undo_reviewed_delivery_edits(name, tree):
    entries = DELIVERY_SOURCE_EDITS['modules'].get(name, {}).get('edits', [])
    visitor = NotificationDeliveryEdits(entries)
    previous = visitor.visit(tree)
    assert visitor.seen == Counter(
        {entry['candidate_ast_sha256']: 1 for entry in entries}
    ), 'unreviewed notification delivery edit'
    return previous


class CoordinatorAllocationEdits(ast.NodeTransformer):
    """Remove only reviewed, argument-free coordinator allocation escapes."""

    def __init__(self):
        self.calls = 0
        self.imports = 0

    def visit_ImportFrom(self, node):
        if node.module == 'utils.oom_supervisor' and any(
            alias.name == 'exit_if_coordinator_memory_exhaustion' for alias in node.names
        ):
            assert len(node.names) == 1
            assert node.names[0].asname == '_exit_if_coordinator_memory_exhaustion'
            self.imports += 1
            return None
        return node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id == '_exit_if_coordinator_memory_exhaustion':
                assert not node.value.args and not node.value.keywords
                self.calls += 1
                return None
        return self.generic_visit(node)


def strip_coordinator_allocation_edits(name, tree):
    tree = undo_reviewed_delivery_edits(name, tree)
    if name not in ALLOCATION_GUARDS:
        return tree
    edits = CoordinatorAllocationEdits()
    tree = edits.visit(tree)
    expected_calls = ALLOCATION_GUARDS[name][1]
    assert edits.imports == int(expected_calls > 0)
    assert edits.calls == expected_calls
    return tree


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
    tree = strip_coordinator_allocation_edits(name, tree)
    visitor = NotificationOnlyEdits(name)
    tree = visitor.visit(tree)
    assert visitor.calls == Counter(NOTIFICATION_CALLS.get(name, {}))
    assert visitor.guards == Counter(NOTIFICATION_GUARDS.get(name, {}))
    assert visitor.source_calls == Counter(SOURCE_HASH_CALLS.get(name, {}))
    return tree


@pytest.mark.parametrize("name", SOURCE_BASELINES)
def test_reviewed_entry_sources_match_expected_ast(name):
    expected = GA_LOCK_REVIEWED_SOURCE_AST if name == 'genetic_algorithm.py' else SOURCE_BASELINES[name]["ast"]
    assert _digest(original_tree(name)) == expected


def test_ga_lock_admission_preserves_other_module_nodes():
    tree = ast.parse((ROOT / 'genetic_algorithm.py').read_text(), type_comments=True)
    changed = {
        'SweepLockError',
        'SweepLockBusy',
        'SweepLockUnavailable',
        'SweepLock',
        'acquire_sweep_lock',
        'run_population_sweep',
        'run_genetic_algorithm',
        'main',
    }
    untouched = [node for node in tree.body[:-1] if getattr(node, 'name', None) not in changed]
    assert (
        _digest(ast.Module(body=untouched, type_ignores=[]))
        == '27a44464b5390bbe49bed8d01d19ccc40a4d53f3c395795e97d93fe7c432c7dd'
    )


@pytest.mark.parametrize("name", SOURCE_BASELINES)
def test_additional_executable_changes_are_not_treated_as_notification_edits(name):
    text = (ROOT / name).read_text() + "\n_unreviewed_scientific_setting = 1\n"
    expected = GA_LOCK_REVIEWED_SOURCE_AST if name == 'genetic_algorithm.py' else SOURCE_BASELINES[name]["ast"]
    assert _digest(original_tree(name, text)) != expected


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
    if name == "dataset_descriptor.py":
        # Constrained allocation changes the selected rows. Do not alias
        # this source to either predecessor, even for a notification-only retry.
        assert (
            oom_artifact.scientific_source_sha256(source)
            == "60bf64a70e81c3b700a40db7200f3b0296259cd9ba86ab328d92c222e83b10dc"
        )
        assert (
            oom_artifact.scientific_source_sha256(source)
            != "7d61c012538373f39f2d5a8bfeaf663c2e4cf2951d8c61147ff5078d94814134"
        )
        assert oom_artifact.scientific_source_sha256(source) != SOURCE_BASELINES[name]["raw"]
        assert oom_artifact.file_sha256(source) == "5d15d7ce4a934ddf391f2e7a5f6124732427fa05d0dbc784218f95dce7cc0203"
    else:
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
        functions: list[ast.stmt] = [node]
        if name == "dataset_descriptor.py":
            import dataset_descriptor as descriptor

            scope.update(
                {
                    key: vars(descriptor)[key]
                    for key in (
                        "sys",
                        "cast",
                        "FileCheckpoint",
                        "sample_stream",
                        "stream_statistics",
                        "np",
                        "pd",
                        "sklearn",
                        "get_augmented_sample_count",
                        "run_group",
                        "build_graph",
                        "restore_file",
                        "input_rules",
                    )
                }
            )
            functions.extend(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name in {"_descriptor_code_digest", "_input_stamp"}
            )
        exec(compile(ast.Module(body=copy.deepcopy(functions), type_ignores=[]), str(script), "exec"), scope)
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
    if name == "dataset_descriptor.py":
        # Reviewed sampling changes intentionally invalidate old reports.
        assert current != previous
    else:
        assert current == previous
    source.write_text("a,label\n10,0\n20,1\n")
    assert call(scopes[1]) != current


@pytest.mark.parametrize('name', ALLOCATION_GUARDS)
def test_coordinator_allocation_escapes_preserve_every_native_fallback_ast(name):
    tree = ast.parse((ROOT / name).read_text(), type_comments=True)
    assert _digest(strip_coordinator_allocation_edits(name, tree)) == ALLOCATION_GUARDS[name][0]


@pytest.mark.parametrize('name', DELIVERY_SOURCE_EDITS['modules'])
def test_delivery_edits_match_reviewed_source_ast(name):
    tree = ast.parse((ROOT / name).read_text(), type_comments=True)
    restored = undo_reviewed_delivery_edits(name, tree)
    expected = (
        GA_LOCK_REVIEWED_DELIVERY_AST
        if name == 'genetic_algorithm.py'
        else DELIVERY_SOURCE_EDITS['modules'][name]['baseline_ast_sha256']
    )
    if name == 'extratrees.py':
        # Pin target-key lookup separately from notification delivery.
        expected = 'ceb3e4c29026b0c98fa0f84af843d2be5f11f247795db8b49732c90ba715f2ab'
    if name == 'utils/stacking/classifier_execution.py':
        # Check fit grants after recovery and deliver results after verified cache publication.
        expected = '0329a1ba5663c5b5d345079c405c9a4a6dbf58577f6a5204bb4da1a257305a90'
    if name == 'dataset_descriptor.py':
        # Pin filtered discovery and verified projection reuse separately from whole reports.
        expected = '81a25d7fd8a27b3f31fea91c4c5373ff365418ba76fff3ced032836a9641d6be'
    assert _digest(restored) == expected


@pytest.mark.parametrize('name', DELIVERY_SOURCE_EDITS['modules'])
def test_additional_code_inside_a_reviewed_notification_node_is_rejected(name):
    tree = ast.parse((ROOT / name).read_text(), type_comments=True)
    expected = DELIVERY_SOURCE_EDITS['modules'][name]['edits'][0]['candidate_ast_sha256']
    node = next(node for node in ast.walk(tree) if _digest(node) == expected)
    extra = ast.parse('_unreviewed_scientific_side_effect()').body[0]
    assert isinstance(extra, ast.Expr)
    if isinstance(node, ast.FunctionDef):
        node.body.append(extra)
    else:
        assert isinstance(node, ast.Assign)
        node.value = extra.value
    with pytest.raises(AssertionError, match='unreviewed notification delivery edit'):
        undo_reviewed_delivery_edits(name, tree)


@pytest.mark.parametrize('name', ['stacking.py', 'utils/stacking/notifications.py'])
def test_legacy_cache_refactor_is_not_aliased_to_pre_refactor_source(name):
    path = ROOT / name
    assert oom_artifact.scientific_source_sha256(path) == oom_artifact.file_sha256(path)
