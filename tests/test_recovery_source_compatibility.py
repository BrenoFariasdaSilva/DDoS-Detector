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

ALLOCATION_GUARDS = {
    'stacking.py': ('07a94779a675f06bfe2ab3cb7120b72a1c583e875b0a7686a16c58444272d7fb', 5),
    'utils/stacking/artifact_context.py': ('983326f85cc1b4f43de610cb1cb8aac9d473c382cdd9ccde077bf27b3836a815', 1),
    'utils/stacking/automl_pipeline.py': ('834e5116c7313059126f40205fa3bfb6d2b8bd236ef2c78625ba78de5f50e2e3', 6),
    'utils/stacking/best_result_messages.py': ('06e756eaf84411927969bf7eafad5d08d6ab4bd3fc0c34c0948295c7a4cadc5e', 1),
    # Reviewed optional HPO cache metadata; allocation escapes remain unchanged.
    'utils/stacking/cache_storage.py': ('9dfc824f2857e69f69e0fac85c55c4e6ab7c6b066480f06d4835a98d409f6af6', 10),
    # Reviewed HPO routing/provenance changes; all allocation escapes remain required.
    'utils/stacking/classifier_hyperparameters.py': (
        'b07f68b8596c5a4b077e750e255bd344a41ad6f500744511a018292751e5ab6d',
        12,
    ),
    'utils/stacking/classifier_execution.py': ('e2e8fab3cbe8bf135d70b2e3747b6a586f3250adf5a2d7b95254631778915d7c', 7),
    'utils/stacking/confusion_matrix_publication.py': (
        '3482776cf0341a118373d570f4e48153c5223d31538cbd456e9bd95071126615',
        1,
    ),
    'utils/stacking/dataset_discovery.py': ('a4c36f77e752f3627a7260d9c58720390fffd4e9f7f3517da7445f591f467b5f', 2),
    'utils/stacking/dataset_evaluation.py': ('3a16202d93a130abbca500f76710defa863dbc721206f6f8d2ac8dc24684ed0c', 1),
    'utils/stacking/dataset_evaluation_plan.py': (
        'b0da3f1f60837d95005f2538518b0c5f46f0cec5543db2096076a2b84421aa96',
        1,
    ),
    'utils/stacking/explainability_pipeline.py': (
        'eae88096e7645a448ca3aec51daece2d3b60b3701b4fca82a2a591ca586aee81',
        15,
    ),
    'utils/stacking/feature_artifact_loading.py': (
        '39488634fc2285bf38d749d2d354d07be379f0cc93ad0fc111a16768d5433998',
        6,
    ),
    'utils/stacking/feature_sets.py': ('8c3686303b28b828be9f351f6feaf5e1ffd1a08e79b6cb5a4fd731ed387481a7', 1),
    'utils/stacking/feature_visualization.py': ('4e1849bbd3cf1716b930ac31541ed1b65aeb376623a9f26f96de0d109bdfa732', 4),
    'utils/stacking/historical_model_recovery.py': (
        '3215e371b96e79d3d184fef7009c1d8a777945139218fa36aa2e3f59328d0fe1',
        5,
    ),
    'utils/stacking/input_formats.py': ('9a852f093801f4df34f5c543754bab227bc1dac824eb5b18090f92b4b706ea26', 3),
    'utils/stacking/model_artifact_identity.py': (
        '052fdd095e0a9238f1ffc9f68b99ae4dd5a6fe56f28b7aaf06ad1e9032fd8c49',
        1,
    ),
    'utils/stacking/model_artifacts.py': ('15ef10f2b99b612c39222a98fff6d8eec5801d6c88508d73b5c6026e89953b75', 9),
    'utils/stacking/path_orchestration.py': ('a93e8b6e63eaa260f3462108a77096abe936e0d45b520ccfe548727a68ee42ad', 2),
    'utils/stacking/preprocessing_pipeline.py': ('41e539935bd6d5ada5820c9cec94eb12ca3eee91f651cb1b677d1e68ab3ef6e1', 2),
    'utils/stacking/reporting_pipeline.py': ('4c4896f5ece978d8e151b83423a4cf55b291ef682290bfacee490e14edb2bcd6', 4),
    'utils/stacking/result_metadata.py': ('22a012357624f89da0938c5b359349bd7470a434746c91b80d5ea5beffabcd9b', 3),
    'utils/stacking/result_serialization.py': ('3c5c0289889dc3be926c5cc24d4598705bdbc396b89b04e0190d81eebeb91bba', 8),
    'utils/stacking/run_storage.py': ('2eb0601311104ae469ee9e75d1edd38b5e1adeda7845121ebe6fc684e7541c8e', 2),
    'utils/stacking/saved_evaluation_evidence.py': (
        '6ae92299c48467effd4cac00f7fd9b43fd3e3cdf220199426782d00aa32c93fc',
        4,
    ),
    'utils/stacking/statistics_cache.py': ('26603bd0bdd233b9250e76424b45977424b66bb99147cac42ac56eb7bd099f6d', 1),
    'utils/stacking/worker_lifecycle.py': ('dd7a0f3f7af0b30874d27e1d7536efa72eaeed37d0d327c2eba1f36e7edcbde4', 3),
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

GA_LOCK_REVIEWED_SOURCE_AST = '634a0b6982228dec4b7353696d4e3abd225eca0a3ea04b800c2709cbf52f95d8'
GA_LOCK_REVIEWED_DELIVERY_AST = 'd11268f77e5e57952683d4271f90db2da4cf5e3842f1f0590e22e8236aeef8f4'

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


# Exact inverses for reviewed cache routing, pure diagnostics and notification labels.
_CANONICAL_OPERATIONAL_EDITS = {
    'stacking.py': {
        '79a6ff7fc92961bb3d58c1bd028deba7f2ffb9aabf69838dfa7adbcbb6f2a125': (
            'def normalize_result_feature_metadata(row: dict) -> dict:\n    """Exclude reserved sequence metadata from'
            ' verified classifier feature descriptions.\n\n    :param row: Existing result or cache row containing'
            ' feature metadata.\n    :return: A normalized copy without modifying historical model measurements.\n   '
            ' """\n\n    normalized = dict(row)  # Keep the input record unchanged.\n    for column in'
            ' ("features_list", "top_features"):  # Normalize both canonical and duplicate feature metadata.\n       '
            ' raw = normalized.get(column)  # Read the existing serialized or materialized feature list.\n        if'
            ' not isinstance(raw, (list, tuple, str)):  # Preserve absent and unsupported legacy values.\n           '
            ' continue  # Leave unrelated metadata unchanged.\n        try:  # Decode JSON feature lists without'
            ' interpreting arbitrary strings as code.\n            parsed = json.loads(raw) if isinstance(raw, str)'
            ' else list(raw)  # Preserve feature order.\n        except (TypeError, ValueError):  # Preserve'
            ' unrecognized legacy serialization.\n            continue  # Avoid destructive reconstruction of'
            ' unfamiliar feature data.\n        if not isinstance(parsed, list) or not all(\n           '
            ' isinstance(name, str) for name in parsed\n        ):  # Require a genuine ordered name list.\n           '
            ' continue  # Retain unrelated serialized values unchanged.\n        features ='
            ' feature_columns_without_lstm_metadata(parsed)  # Exclude only the two reserved LSTM metadata names.\n    '
            '    if len(features) == len(parsed):  # Avoid rewriting unaffected historical feature fields.\n           '
            ' continue  # Preserve original field representation.\n        reported_count: Any ='
            ' normalized.get("n_features")  # Read the historical measured feature count.\n        try:  # Require a'
            ' trustworthy count before rewriting an existing completed result.\n            numeric_count ='
            ' int(reported_count)  # Interpret the count without changing it.\n        except (ValueError, TypeError,'
            ' OverflowError):  # Leave ambiguous historical rows unchanged.\n            continue  # Do not fabricate a'
            ' feature count.\n        if numeric_count != len(features):  # A model may actually have consumed the'
            ' metadata columns.\n            continue  # Preserve incompatible historical results for explicit'
            ' investigation.\n        normalized[column] = (\n            json.dumps(features) if isinstance(raw, str)'
            ' else features\n        )  # Preserve the serialized field type.\n    return normalized  # Return safely'
            ' corrected metadata with metrics and counts unchanged.\n'
        ),
        'ac5a37c7bc0c11818da638dfa6db6f70eb6f2f342a15b206e82968da8ff426fd': None,
        '26bcf35a38675e640157781ecee03bb6a08640c3dca02b22cfb6101a0f43f27e': None,
        'cf1aad339a4705dfaffb70e5f110812bcd2355e47cd7de0b328264a0798bafe9': None,
        '18c04446ab6243abd17a5139b09c00e4c83df3c1867483da3379900184f19840': (
            "models = classifier_catalog.stacking_prototypes(config)\nclassifiers_list = config.get('stacking',"
            " {}).get('enabled_classifiers', None)\nif classifiers_list is None:\n    return {name: model for name,"
            " model in models.items() if name not in ('FT-Transformer', 'Tabular ResNet', 'ResNet18', 'AutoEncoder',"
            " 'LSTM')}\nunique_classifiers = list(dict.fromkeys(classifiers_list))\nfiltered_models = {k: v for k, v in"
            " models.items() if k in unique_classifiers}\nreturn filtered_models"
        ),
        '79c1a84d8bda06e844303c3dc7a1db57d949c7c921bc63dd9c78e39176d57c50': None,
        '1f203fab77b26e803c56b2d4cf4549adc9d64dad52927cfa9a16a141ca237ff9': (
            'stacking_output_dir = get_stacking_output_dir(csv_path, config)'
        ),
        'eb1042c3691e7fc1057c0dbbc40ffca5b72caf8985c4aba87720721c53f99bae': None,
        '889bc636746a318975fc7dbab2ccf95b44aca9c8ddfe350d35e18fabb494a8c2': None,
    },
    'utils/stacking/notifications.py': {
        'be4fced84c32a05426d36d043437bfece5a294b6ce1df6f208b68b01a6745914': None,
        '22446f8012879d006be36e10b7a11cf9f74d0aaae09b05dc30ff3cc753871a10': None,
        'eea38ce592108ed0b001760438676b9cccba9a699f0bed9e2a7a02ede74a0ba9': None,
        'bbfdc6a4c2c6d9c84e67435cde6b2a920b7ae7ea4acd24c6d1506bbabfb9408f': None,
        '44b28257ce5d6196d18943b098fdf762c7ef88bd9f3a97ad08d691c1cbf4a105': 'return cached_msg, telegram_msg',
    },
}


class CanonicalOperationalEdits(ast.NodeTransformer):
    """Restore only the exact reviewed operational nodes to the verified base."""

    def __init__(self, entries):
        self.entries = entries
        self.seen: Counter[str] = Counter()

    def visit(self, node):
        key = _digest(node)
        if key not in self.entries:
            return super().visit(node)
        self.seen[key] += 1
        source = self.entries[key]
        return None if source is None else ast.parse(source, type_comments=True).body


def undo_canonical_operational_edits(name, tree):
    entries = _CANONICAL_OPERATIONAL_EDITS.get(name, {})
    visitor = CanonicalOperationalEdits(entries)
    result = visitor.visit(tree)
    assert visitor.seen == Counter({key: 1 for key in entries}), 'unreviewed canonical recovery edit'
    return result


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
    tree = undo_canonical_operational_edits(name, tree)
    if name == 'stacking.py':
        # The coordinator now binds estimator inputs immediately before partitioning.
        function = next(node for node in tree.body if getattr(node, 'name', None) == 'partition_feature_process_tasks')
        binding = ast.parse(
            'cache_identity.bind_task_models(tasks, model_maps, serialize_effective_estimator_parameters)'
        ).body[0]
        assert _digest(function.body[-2]) == _digest(binding)
        del function.body[-2]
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
    assert edits.imports == 1
    assert edits.calls == ALLOCATION_GUARDS[name][1]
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
        == '9b12036e092829a16550b708ce41c85b82302cf9b8f79fb45f834c3f610a3f41'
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
    if name == 'utils/stacking/classifier_execution.py':
        # Result delivery now follows verified cache publication.
        expected = '8ccce21e28db134d2a58bf35bea47d1e582827d51bb411ec798c480d6a6b2a51'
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
