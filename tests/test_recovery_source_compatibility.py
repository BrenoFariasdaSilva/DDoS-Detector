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
from utils.ga_execution import (
    GA_SOURCE_NAMES,
    RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS,
    RAW_V3_SEMANTIC_DIGESTS,
    TYPING_SOURCE_SEMANTIC_DIGESTS,
    legacy_raw_v3_sources,
    semantic_sources,
)
from utils.oom_supervisor import SUPERVISED_ENV

ROOT = Path(__file__).resolve().parents[1]
DELIVERY_SOURCE_EDITS = json.loads((ROOT / 'tests/fixtures/telegram_notification_source_edits.json').read_text())

# Target resolution, header validation and AutoML exports change the scientific AST.
# Retain the exact allocation escape counts and every fallback check.
ALLOCATION_GUARDS = {
    'stacking.py': ('6dce6c1258959eb62c99fd4f5f6402a547985a6eb8abfa0edfb992fba00f4463', 5),
    'utils/stacking/artifact_context.py': ('983326f85cc1b4f43de610cb1cb8aac9d473c382cdd9ccde077bf27b3836a815', 1),
    'utils/stacking/automl_pipeline.py': ('74f14dcb8c07950be245c20f8948b7c81b41a7b25860fa82ade18f7181b88df2', 6),
    'utils/stacking/best_result_messages.py': ('06e756eaf84411927969bf7eafad5d08d6ab4bd3fc0c34c0948295c7a4cadc5e', 1),
    # Cache order reporting preserves all three allocation guards.
    'utils/stacking/cache_storage.py': ('a7ae0880bc0a7fc348f949cfe3d6ea55c74d7922ed1e376e477e1583e1fcc065', 3),
    # Reviewed HPO routing/provenance changes; all allocation escapes remain required.
    'utils/stacking/classifier_hyperparameters.py': (
        'b07f68b8596c5a4b077e750e255bd344a41ad6f500744511a018292751e5ab6d',
        12,
    ),
    'utils/stacking/classifier_execution.py': ('2ebbee6f7ec347e8b4607ce73f14227c75154a986414a1a133cd6b12e89ca1a3', 7),
    'utils/stacking/confusion_matrix_publication.py': (
        '3482776cf0341a118373d570f4e48153c5223d31538cbd456e9bd95071126615',
        1,
    ),
    'utils/stacking/dataset_discovery.py': ('a4c36f77e752f3627a7260d9c58720390fffd4e9f7f3517da7445f591f467b5f', 2),
    'utils/stacking/dataset_evaluation.py': ('96255a4576496f4de1cb00587b57b2e834079140439743c235683f5ddf5ec342', 1),
    'utils/stacking/dataset_evaluation_plan.py': (
        'b0da3f1f60837d95005f2538518b0c5f46f0cec5543db2096076a2b84421aa96',
        1,
    ),
    'utils/stacking/explainability_pipeline.py': (
        'b455d22769db3bab81344a6f690ee01e5572c43279d01a42e37aa1e57902d27f',
        15,
    ),
    'utils/stacking/feature_artifact_loading.py': (
        'c7b581241587db4797265577ad8dcf3d03b37c73c901291b7b8a772998055944',
        6,
    ),
    'utils/stacking/feature_sets.py': ('3586973ae66a8d646f33de15f295f98ac14f116c49f676a087a3893bdc741867', 1),
    'utils/stacking/feature_visualization.py': ('4e1849bbd3cf1716b930ac31541ed1b65aeb376623a9f26f96de0d109bdfa732', 4),
    'utils/stacking/historical_model_recovery.py': (
        '3215e371b96e79d3d184fef7009c1d8a777945139218fa36aa2e3f59328d0fe1',
        5,
    ),
    'utils/stacking/input_formats.py': ('8c4306dd6f495c9207af09ec246bf2fe856469e7420be0ae15bf464efc47ebc2', 3),
    'utils/stacking/model_artifact_identity.py': (
        '052fdd095e0a9238f1ffc9f68b99ae4dd5a6fe56f28b7aaf06ad1e9032fd8c49',
        1,
    ),
    'utils/stacking/model_artifacts.py': ('7534f2116fa9aa5f54d3f1573e442df4d17073dce3e1ea4962890f3053e895b4', 9),
    'utils/stacking/path_orchestration.py': ('392f3585633ba8f55be4d90b7f5c589cadac18b363d587e1e0598bbcb8318afd', 2),
    'utils/stacking/preprocessing_pipeline.py': ('087b675ebc3bd2fec1db71348a02f1ded53564ac490e2a1986851b503068ae63', 2),
    'utils/stacking/reporting_pipeline.py': ('2c2ed4f1a8cbdb0c767bb732508dde209b13e6a20aec95f2a79c581c3eacf9f5', 2),
    'utils/stacking/result_metadata.py': ('604b9c6555fba3390083219114ecb546dccadf420057495ffa1a91d79948937b', 3),
    'utils/stacking/result_serialization.py': ('074c61d1dfeac8a8a40e3bf21f7a2d69b660b11fa53862c492f8338ec2ede4e3', 8),
    'utils/stacking/run_storage.py': ('d49283085585325e0c6f00859342da3e721d18722c1a876497d4de64693bb616', 1),
    'utils/stacking/saved_evaluation_evidence.py': (
        '6ae92299c48467effd4cac00f7fd9b43fd3e3cdf220199426782d00aa32c93fc',
        4,
    ),
    'utils/stacking/statistics_cache.py': ('21498406bfe4a2f32eabc5b3fc7280304c29fc07e4a3126601678b094d75cb98', 0),
    'utils/stacking/worker_lifecycle.py': ('6e0066dbaa79ebdc403bbe264e6dc32b495081d740c80ac6db2a7f81071c0b69', 3),
}

SOURCE_BASELINES = {
    'main.py': {
        'raw': 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
        'ast': '8dc74dec2addafa8a3f4099b1b4eda948de0263a934fbb9d3ab6cd38fe16dec2',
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
        'ast': '8a99772788fedf92b49f884d9180fc64fc27ceacf4549e458be7dd87c8f6d276',
    },
    'rfe.py': {
        'raw': 'f028ce1c5219566ea7759498849a1a665b9a2887d0f307557b9973400f70f4b5',
        'ast': 'ed360e0c7cadbe717e4228f746163a0fe4992c981710ddaae4979d0fa1f996c4',
    },
    'extratrees.py': {
        'raw': 'ac181bb8ebcaeb2e4988660584bb515fc280b2b687d9e0a3f345ede10f2408e8',
        'ast': '564bcf3e8dac37e0d2b9ac0af7aecd76ae50d5e4c9b59a05bcda1cdf7c551c39',
    },
    'genetic_algorithm.py': {
        'raw': 'ff1dbc5cc47ba8b047ef667e6c1456ada43f5d322368a27e34c6b49eb6d234a2',
        'ast': '66b81f815a1d047a30362dc0406b4742e9151ff0faad812bad9ca86e1f593a99',
    },
    'wgangp.py': {
        'raw': '816ad1998c0a32e77de04b498c299cfb7a09ffcdfb1abeb41f063a3f71efc96d',
        'ast': '0639e9bee73c9d09d2f6b175963b2a429a491c6b596a7228edcb4b948eed93a0',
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
        'ast': 'a79409426c57178ae8fe1a6e562d1b25e5f8e0531ebf6cda480bfd72fc390e86',
    },
}

# The selector changes affect actual fits. Keep earlier recovery aliases exact and
# pin each current byte digest independently of notification and allocation guards.
SELECTOR_RAW = {
    'extratrees.py': 'fa1ec9aaccd237355fb14736cd8ac3dfbdb2c9d338bb9ff7f5cf0f43f6adc970',
    'pca.py': 'e4489fac1c1dff81a3033d99a57dd982168cd1640d0b6e379005a177e769201c',
    'rfe.py': '02f8c0d87ce34562b0ffb31faec83bf94586876969cf476aa860c614434e4a04',
    'genetic_algorithm.py': '1406225e5784062c97932ea53370cc416339eb561ba458bf2497515b11c4de3c',
}

PRIOR_SELECTOR_ALIASES = {
    'pca.py': (
        '427fe5b449dbff3673198c580624144e6a32faf40e1e09c1aaca211869a62dd7',
        '86cf5df0b82eaa25229d90212a52250f93c36db51b0985e9ca06c67ca733eba7',
    ),
    'rfe.py': (
        '49ba853d14e1228290de3e23f8945533053ee67d8a562025d941f239838f8538',
        '913330e8c94a155d3257f06ed2bbe16a45e2250af076feb110410a8afd60e230',
    ),
}

# Training-only fitness, split validation and reviewed GA lock behavior.
GA_LOCK_REVIEWED_SOURCE_AST = '481c277551e4c7ff5be1b5dc43d2c808bf34f4e82f688fb7bc211621b517a7d6'
GA_LOCK_REVIEWED_DELIVERY_AST = '58af2838829ae536255e345f6871e7d4cc7300f2b2b3d992b192d0105de04305'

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


def restore_baseline_parser(tree: ast.Module) -> None:
    """Reconstruct only the reviewed CLI extraction before checking historical notification edits.

    Verify both sides of the relocation. Any change to the early guard,
    argument factory or call site requires a fresh scientific review.
    The existing module digests still check the remaining tree in full.
    """
    body = tree.body
    assert _digest(body[1]) == "9257fa78cf24d7f147e825472a2af94d84acc9896a10ba9155730d6dabee1412"
    argparse_import, recovery_import, declarations = original_declarations(
        "baseline_cli", "93d19fb20a20e6c86385454595259e3a9e599a76ba19c6c0ad6808d1a2734ea0"
    )
    (configure,) = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "configure_baseline"]
    call = configure.body[2]
    assert ast.unparse(call) == "args = _baseline_cli.parser().parse_args(argv)"
    assert isinstance(call, ast.Assign) and isinstance(call.value, ast.Call)
    assert isinstance(call.value.func, ast.Attribute)
    call.value.func.value = ast.Name(id="parser", ctx=ast.Load())
    configure.body[2:2] = declarations

    assert ast.unparse(body[11]) == "from utils import baseline_cli as _baseline_cli"
    assert ast.unparse(body[54]) == "argparse = _baseline_cli.argparse"
    assert ast.unparse(body[55]) == "add_oom_recovery_arguments = _baseline_cli.add_oom_recovery_arguments"
    del body[54:56]
    body[11] = recovery_import
    body.insert(15, argparse_import)
    del body[1]


def undo_reviewed_delivery_edits(name, tree):
    if name == 'main.py':
        restore_baseline_parser(tree)
    elif name == 'dataset_converter.py':
        restore_converter_parser(tree)
    elif name == 'dataset_descriptor.py':
        restore_descriptor_parser(tree)
    elif name == 'wgangp.py':
        restore_wgangp_parser(tree)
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


def restore_stacking_parser(tree: ast.Module) -> None:
    """Restore the historical allocation AST in place after checking both parser moves."""

    restore_stacking_help(tree)

    factory, parse = tree.body[269:271]
    assert isinstance(factory, ast.FunctionDef) and isinstance(parse, ast.FunctionDef)
    assert _digest(factory) == "ad9fe1fd84add052a3cbe24a173681e681cde1efe24c486a59fd0d7cdb8a5689"
    assert _digest(parse) == "0ee7fae881d12c269de2669a39f3540ea13d6f787ff991219fac7f6eee2cf8ad"
    assert isinstance(parse.body[1], ast.Try)
    parse.body[1].body[:1] = factory.body[1:-1]
    original_doc = (
        "\n    Parse command-line arguments for stacking pipeline.\n\n"
        "    :return: Namespace object containing parsed arguments\n    "
    )
    parse.body[0] = ast.Expr(value=ast.Constant(original_doc))
    del tree.body[269]


def strip_coordinator_allocation_edits(name, tree):
    if name == "stacking.py":
        restore_stacking_parser(tree)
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
    if name == "pca.py":
        expected = "2b64e4098566137e9d5bab850e6141008033cd358aa9bbaf67b676cfa444da87"
    if name == "rfe.py":
        expected = "ea1c4471e440f828c9280d5c84d433a6b7e5f6f0eba3c5204d19bb1569594a32"
    assert _digest(original_tree(name)) == expected


def test_ga_lock_admission_preserves_other_module_nodes():
    """Pin the reviewed launcher and every module node outside the lock changes."""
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
        == '1d67ff73c268f84dae5e88ab017d7f2c7bb129de45e32d19285d3881a32dc727'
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


@pytest.mark.parametrize("name", SELECTOR_RAW)
def test_training_selector_uses_unaliased_source(name):
    """Require the original training source to resolve to itself, including after parser extraction."""
    path = ROOT / name
    raw = SELECTOR_RAW[name]
    if name == "pca.py":
        raw = "e9fa1fde268cd9eba35661484c7143d96d22042094bac8e6558607cb9bfa6bd3"
    if name == "rfe.py":
        raw = "54064256373be07ff2e2f4a7941f0112bc75e7fc9b903806008ab21baf9254be"
    assert oom_artifact.file_sha256(path) == raw
    assert oom_artifact.scientific_source_sha256(path) == SELECTOR_RAW[name]
    assert oom_artifact.compatible_source_digest(path, SELECTOR_RAW[name]) == SELECTOR_RAW[name]
    assert SELECTOR_RAW[name] != SOURCE_BASELINES[name]["raw"]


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
        assert oom_artifact.file_sha256(source) == "6a5a1f994e2e1026ee4fd20e3582ef3591af514b3540c5a63a0dbfa533bc27e4"
    elif name in PRIOR_SELECTOR_ALIASES:
        for previous in PRIOR_SELECTOR_ALIASES[name]:
            assert oom_artifact.compatible_source_digest(source, previous) == SOURCE_BASELINES[name]["raw"]
            assert previous != oom_artifact.file_sha256(source)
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


def test_ga_training_fitness_is_distinct_from_reviewed_operational_revisions(monkeypatch):
    """Keep the exact parser relocation compatible with Training-v1 while rejecting legacy and changed fits."""
    sources = tuple((ROOT / name).read_text() for name in GA_SOURCE_NAMES)
    assert semantic_sources(legacy_raw_v3_sources()) == RAW_V3_SEMANTIC_DIGESTS
    previous = ('genetic_algorithm.py', 'd8fdba8d6056b84a6bf59343519ad9e39e09948a98888d4b19b7aa91bbedc253')
    assert TYPING_SOURCE_SEMANTIC_DIGESTS[previous] == RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS[1]
    current = semantic_sources(sources)
    assert current == (
        'ga-ast-v1',
        'd950a329bfc0338001d4e694736bba27fe18587544f7d69790175eb552cb2e26',
        *RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS[2:],
    )
    assert current != RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS
    assert ('genetic_algorithm.py', current[1]) not in TYPING_SOURCE_SEMANTIC_DIGESTS
    reviewed = 'genetic_algorithm.py', 'cbc777da0e6a68466b33e6beb65cd89e0e2cd025d7ed8e76e83900cd1706b54c'
    assert TYPING_SOURCE_SEMANTIC_DIGESTS[reviewed] == current[1]
    for alias in tuple(TYPING_SOURCE_SEMANTIC_DIGESTS):
        if alias[0] == "genetic_algorithm.py" and alias != reviewed:
            monkeypatch.delitem(TYPING_SOURCE_SEMANTIC_DIGESTS, alias)
    assert semantic_sources(sources) == current
    monkeypatch.delitem(TYPING_SOURCE_SEMANTIC_DIGESTS, reviewed)
    assert semantic_sources(sources) == (current[0], reviewed[1], *current[2:])
    monkeypatch.setitem(TYPING_SOURCE_SEMANTIC_DIGESTS, reviewed, current[1])
    changed = list(sources)
    changed[0] = changed[0].replace("configured == 0", "configured == 1", 1)
    assert changed[0] != sources[0]
    assert semantic_sources(changed) not in (current, RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS)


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

    script_digest = SOURCE_BASELINES[name]["raw"]

    def legacy_hash(path):
        return script_digest if path.resolve() == script else oom_artifact.file_sha256(path)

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
    if name in PRIOR_SELECTOR_ALIASES:
        assert current != previous
        # Removing just the notification hooks still gives the exact current identity.
        script_digest = SELECTOR_RAW[name]
        assert call(scopes[0]) == current
    elif name == "dataset_descriptor.py":
        # Reviewed sampling changes intentionally invalidate old reports.
        assert current != previous
    else:
        assert current == previous
    source.write_text("a,label\n10,0\n20,1\n")
    assert call(scopes[1]) != current


@pytest.mark.parametrize("function", ["_build_cli_parser", "parse_cli_args"])
def test_stacking_parser_reconstruction_rejects_unreviewed_edits(function):
    """Reject an extra operation in either the factory return or its caller before reconstruction."""
    tree = ast.parse((ROOT / "stacking.py").read_text(), type_comments=True)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    if function == "_build_cli_parser":
        node.body[-1] = ast.parse("return unexpected(parser)").body[0]
    else:
        assert isinstance(node.body[1], ast.Try)
        node.body[1].body[0] = ast.parse("parser = unexpected(_build_cli_parser())").body[0]
    with pytest.raises(AssertionError):
        strip_coordinator_allocation_edits("stacking.py", tree)


@pytest.mark.parametrize('name', ALLOCATION_GUARDS)
def test_coordinator_allocation_escapes_preserve_every_native_fallback_ast(name):
    tree = ast.parse((ROOT / name).read_text(), type_comments=True)
    assert _digest(strip_coordinator_allocation_edits(name, tree)) == ALLOCATION_GUARDS[name][0]


@pytest.mark.parametrize('name', DELIVERY_SOURCE_EDITS['modules'])
def test_delivery_edits_match_reviewed_source_ast(name):
    """Pin the reviewed entry point after undoing only known delivery edits."""
    tree = ast.parse((ROOT / name).read_text(), type_comments=True)
    restored = undo_reviewed_delivery_edits(name, tree)
    expected = (
        GA_LOCK_REVIEWED_DELIVERY_AST
        if name == 'genetic_algorithm.py'
        else DELIVERY_SOURCE_EDITS['modules'][name]['baseline_ast_sha256']
    )
    if name == 'main.py':
        expected = '9038de1a270687c06330d02b662c72425ab2fe6f49e2b8a725bbb3e48792a3d1'
    if name == 'pca.py':
        expected = '7b83c771187ca1a2c6d518048b1458ff62232ff8892a28e1ba15f20c4991801c'
    if name == 'rfe.py':
        expected = 'f8c12d569625289a167246c1cb02451354096d94b3d6946c3a15c16cc0971ae2'
    if name == 'extratrees.py':
        # Pin training-only rankings separately from notification delivery.
        expected = 'd99e8618b777fe2a80ebbf123be4c7133bbeb01f792c4b34785c23577be1c385'
    if name == 'utils/stacking/classifier_execution.py':
        # Preserve the single fit grant while routing inner projections by training position.
        expected = 'b106fd62cb3ba1e696f770fad803b79b492eb76bc664863d6b20c8f5aa48c05f'
    if name == 'dataset_descriptor.py':
        # Pin filtered discovery and verified projection reuse separately from whole reports.
        expected = '81a25d7fd8a27b3f31fea91c4c5373ff365418ba76fff3ced032836a9641d6be'
    if name == 'wgangp.py':
        # Isolated generator inputs and publication checks preserve notification delivery.
        expected = 'af39f34759e928eb0d2154c5290ede3ebc36b17c4f4318d33fe1b0d8d6e03854'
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


def original_declarations(module: str, digest: str) -> tuple:
    """Reverse only the pinned display-name and local binding edits in a shared parser."""
    raw = (ROOT / f"utils/{module}.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    _, argparse_import, recovery_import, factory = ast.parse(raw).body
    assert isinstance(factory, ast.FunctionDef)
    _, constructor, *registrations, _ = factory.body
    assert isinstance(constructor, ast.Assign) and isinstance(constructor.value, ast.Call)
    program = constructor.value.keywords.pop(0)
    assert program.arg == "prog"
    for stmt in (constructor, *registrations):
        for symbol in ast.walk(stmt):
            if isinstance(symbol, ast.Name) and symbol.id == "cli":
                symbol.id = "parser"
    return argparse_import, recovery_import, [constructor, *registrations]


def restore_converter_parser(tree: ast.Module) -> None:
    """Reconstruct the exact historical converter declarations before checking the full tree."""
    body = tree.body
    assert _digest(body[1]) == "c6473b712a14d97e514354ed0f2f3ac71dbf3300f25481a08e9d4c02de987f5f"
    _, recovery_import, declarations = original_declarations(
        "converter_cli", "24cf60bd081898b28b117664b78d988c815f4d6b4c778ea7ddbc4e7cd8e9dae5"
    )
    original = {
        "-i": "Input path (file or directory). If not provided, uses ./Input",
        "-o": "Output directory. If not provided, uses ./Converted",
        "-f": (
            "Comma-separated output formats to produce (arff,csv,parquet,txt). "
            "If not provided, all formats are produced"
        ),
        "--input-file-formats": (
            "Comma-separated input formats to discover (arff,csv,parquet,txt). If not provided, uses config"
        ),
        "--output-file-formats": (
            "Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, uses config"
        ),
    }
    for stmt in declarations[1:]:
        call = stmt.value
        flag = ast.literal_eval(call.args[0]) if isinstance(call.args[0], ast.Constant) else None
        if flag in original:
            (help_text,) = [kw for kw in call.keywords if kw.arg == "help"]
            help_text.value = ast.Constant(original.pop(flag))
    assert not original
    (parse,) = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "parse_cli_arguments"]
    assert isinstance(parse.body[1], ast.Try)
    assert ast.unparse(parse.body[1].body[1]) == "parser = _converter_cli.parser()"
    parse.body[1].body[1:2] = declarations
    assert ast.unparse(body[32]) == "from utils import converter_cli as _converter_cli"
    assert ast.unparse(body[43]) == "add_oom_recovery_arguments = _converter_cli.add_oom_recovery_arguments"
    del body[43]
    body[32] = recovery_import
    del body[1]


def restore_descriptor_parser(tree: ast.Module) -> None:
    """Reverse the reviewed discovery guard, shared declarations and exact prior projection retry."""
    body = tree.body
    assert _digest(body[1]) == "69139fbc097f5f70bd66bb73131a526edb06ca40815829ce15fc9438781643be"
    _, recovery_import, declarations = original_declarations(
        "descriptor_cli", "2c3d99073d1a384f07a3cfa19b7c0516b8a124baf7c2ad0a4ac42b9e42cddb7a"
    )
    constructor = declarations[0].value
    assert ast.unparse(constructor) == "argparse.ArgumentParser(add_help=help_enabled)"
    constructor.keywords[0].value = ast.Constant(False)
    functions = {n.name: n for n in body if isinstance(n, ast.FunctionDef)}
    parse = functions["parse_cli_args"]
    assert ast.unparse(parse.body[1]) == "parser = _descriptor_cli.parser()"
    parse.body[1:2] = declarations
    assert ast.unparse(body[11]) == "from utils import descriptor_cli as _descriptor_cli"
    assert ast.unparse(body[65]) == "add_oom_recovery_arguments = _descriptor_cli.add_oom_recovery_arguments"
    del body[65]
    body[11] = recovery_import
    del body[1]

    restore = functions["_restore_verified_projection"]
    assert _digest(restore) == "50924d4b80f02aa52bb968f6994db7693cea3d514873e7d285daebfefec05e5c"
    missing = restore.body[2]
    assert isinstance(missing, ast.If)
    compatible = missing.body[2]
    assert isinstance(compatible, ast.If)
    del compatible.body[-2:]


def restore_stacking_help(tree: ast.Module) -> None:
    """Undo the exact help guard and shared parser move in place before checking the original factory."""
    assert _digest(tree.body[1]) == "beae982e8c384d4ff57449c4d09e77cb2a119b43d657e0167e689b882bed2905"
    wrapper = tree.body[270]
    assert isinstance(wrapper, ast.FunctionDef)
    assert _digest(wrapper) == "df79a94109e1c03bb1514a1590e197baffb116e7acc7b1310e8e661d39347303"
    raw = (ROOT / "utils/stacking/cli_config.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "6e258d39ea3d1f521401de8e382ffe8c80e7f0861124379d60b61893d51a2e6e"
    shared = ast.parse(raw, type_comments=True).body[18]
    assert isinstance(shared, ast.FunctionDef) and shared.name == "build_cli_parser"
    call = wrapper.body[-1]
    assert isinstance(call, ast.Return) and isinstance(call.value, ast.Call)
    assert [arg.arg for arg in shared.args.args[1:]] == [ast.unparse(arg) for arg in call.value.args[1:]]

    constructor, registration = shared.body[1], shared.body[-2]
    assert isinstance(constructor, ast.Assign) and isinstance(constructor.value, ast.Call)
    assert isinstance(registration, ast.Expr) and isinstance(registration.value, ast.Call)
    constructor.value.func = call.value.args[0]
    registration.value.func = ast.Attribute(
        value=ast.Name(id="cli_config", ctx=ast.Load()), attr="register_pipeline_options", ctx=ast.Load()
    )
    original_doc = (
        "Build a fresh Stacking argument parser with the active validators without consuming the command line."
    )
    wrapper.body = [ast.Expr(value=ast.Constant(original_doc)), *shared.body[1:]]
    del tree.body[1]


def restore_wgangp_parser(tree: ast.Module) -> None:
    """Reassemble the original worker AST only for the reviewed help guard and shared parser transfer."""
    module = ast.parse((ROOT / "utils/wgangp_cli.py").read_bytes(), type_comments=True)
    assert _digest(module) == "ba3adfece748bdb67fec615b96e11a7e436f9fb21ea17192c7b73d10a3b41828"
    _, _, recovery_import, objectives, factory = module.body
    assert isinstance(factory, ast.FunctionDef)
    declarations = factory.body[1:-1]
    create = declarations[0]
    assert isinstance(create, ast.Assign) and isinstance(create.value, ast.Call)
    assert ast.unparse(create.value.keywords.pop(0)) == "prog=prog"

    body = tree.body
    assert _digest(body[1]) == "9131eadd4519834dd621904c244cd671d66e4e3798301b70b7fcc0451191b3ae"
    del body[1]
    (index,) = [
        i for i, node in enumerate(body) if isinstance(node, ast.ImportFrom) and node.module == "utils.wgangp_cli"
    ]
    assert _digest(body[index]) == "e66c841c22470e7d5ebdc3797518ca0904ce6b1bfd36b062f7c955ea8e2a8bd7"
    body[index] = recovery_import
    functions = {node.name: node for node in body if isinstance(node, ast.FunctionDef)}
    body.insert(body.index(functions["resolve_fidelity_batch_size"]) + 1, objectives)
    parse = functions["parse_args"]
    assert _digest(parse) == "a47c1f0a4246ef7b631d8ee8927adb2376c6a7b76a9069fa308c40a2c245b935"
    assert isinstance(parse.body[1], ast.Try)
    parse.body[1].body = [*declarations, *ast.parse("return p.parse_args()").body]


@pytest.mark.parametrize("expression", ["show_help(sys.argv[1:])", "build_cli_parser()"])
def test_wgangp_reconstruction_rejects_altered_calls(expression: str) -> None:
    """Reject an added operation at either offline dispatch or normal parsing before historical comparison."""
    worker_text = (ROOT / "wgangp.py").read_text()
    assert worker_text.count(expression) == 1
    with pytest.raises(AssertionError):
        restore_wgangp_parser(ast.parse(worker_text.replace(expression, "unreviewed_operation()")))
