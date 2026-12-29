"""Immutable replay inputs, exact invocations and private environment handling."""

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from utils import boot_context
from utils.selection_evidence import receipt, training_directory


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / 'research checkout ü; literal'
    repo.mkdir()
    data = repo / 'data'
    data.mkdir()
    (data / 'input.csv').write_text('feature,label\n1,0\n2,1\n', encoding='utf-8')
    (data / 'features.txt').write_text('feature\n', encoding='utf-8')
    for name in boot_context.SCRIPT_NAMES:
        filename = 'extratrees.py' if name == 'extra_trees' else f'{name}.py'
        source = "raise RuntimeError('context capture must never execute experiment code')\n"
        if name == 'main':
            source += (
                "DATASETS = {'fixture': {'train': 'data/input.csv', 'test': 'data/input.csv', 'features':"
                " ['data/features.txt']}}\n"
            )
        if name == 'genetic_algorithm':
            source += (
                "def initialize_run_ga_config(config=None, csv_path=None):\n    if csv_path is None:\n        csv_path"
                " = 'data/input.csv'\n    return csv_path\n"
            )
        (repo / filename).write_text(source, encoding='utf-8')
    config = repo / 'config.yaml'
    config.write_text('execution: {}\n', encoding='utf-8')
    (repo / 'requirements.txt').write_text('numpy==1.0\n', encoding='utf-8')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True, capture_output=True)
    subprocess.run(
        [
            'git',
            '-C',
            str(repo),
            '-c',
            'user.name=Recovery Test',
            '-c',
            'user.email=test@example.invalid',
            '-c',
            'commit.gpgsign=false',
            '-c',
            'core.hooksPath=/dev/null',
            'commit',
            '-qm',
            'test: initialize recovery fixture',
        ],
        check=True,
        capture_output=True,
    )
    for key in (
        'PYTHONPATH',
        'PYTHONHOME',
        'PYTHONSTARTUP',
        'PYTHONINSPECT',
        'LD_PRELOAD',
        'LD_LIBRARY_PATH',
        'DYLD_INSERT_LIBRARIES',
        'DYLD_LIBRARY_PATH',
    ):
        monkeypatch.delenv(key, raising=False)
    for key in list(os.environ):
        if key == 'CHAT_ID' or key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')):
            monkeypatch.delenv(key)
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: [])
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: {'cuda_available': False, 'device_count': 0})
    return repo


def capture(repo, name='pca', config=None, arguments=(), module=False):
    filename = 'extratrees.py' if name == 'extra_trees' else f'{name}.py'
    if config is None:
        config = {name: {'execution': {'dataset_path': 'data/input.csv'}}}
    command = [sys.executable, '-u']
    command += ['-m', Path(filename).stem] if module else [str(repo / filename)]
    return boot_context.capture_context(
        repo, repo / filename, name, repo / 'config.yaml', config, command + list(arguments), repo
    )


@pytest.mark.parametrize('key', ['LD_PRELOAD', 'LD_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH'])
def test_unfingerprinted_native_library_environment_blocks_replay(checkout, monkeypatch, key):
    # Inject the captured environment without loading libraries into fixture subprocesses.
    environment = {**os.environ, key: '/unverified/native-libraries'}
    monkeypatch.setattr(boot_context, 'os', SimpleNamespace(**{**vars(os), 'environ': environment}))
    context = capture(checkout)
    assert context['unsafe_reason'] == 'unfingerprinted inherited native-library environment'
    with pytest.raises(boot_context.ContextError, match='unfingerprinted inherited native-library environment'):
        boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('module', [False, True])
def test_exact_invocation_survives_minimal_boot_environment(checkout, monkeypatch, module):
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    monkeypatch.setenv('TELEGRAM_API_KEY', 'private-credential-not-for-the-registry')
    monkeypatch.setenv('CHAT_ID', 'private-chat')
    arguments = ['--dataset_path', 'data/input.csv', '--process-name', 'study ü; $(literal)']
    context = capture(checkout, arguments=arguments, module=module)
    assert context['unsafe_reason'] is None
    assert context['argv'][-4:] == arguments
    assert context['cwd'] == str(checkout)
    assert context['environment']['OMP_NUM_THREADS'] == '3'
    serialized = json.dumps(context)
    assert 'private-credential' not in serialized
    assert 'private-chat' not in serialized
    monkeypatch.delenv('OMP_NUM_THREADS')
    boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('name', sorted(boot_context.SCRIPT_NAMES))
def test_all_entrypoint_input_and_output_layouts(checkout, name):
    config: dict
    if name in {'pca', 'rfe', 'extra_trees'}:
        config = {name: {'execution': {'dataset_path': 'data/input.csv'}}}
    elif name == 'genetic_algorithm':
        config = {'paths': {'csv_path': 'data/input.csv'}}
    elif name in {'dataset_converter', 'dataset_descriptor', 'hyperparameters_optimization'}:
        config = {name: {'datasets': {'fixture': ['data']}}}
    elif name in {'stacking', 'wgangp'}:
        config = {'dataset': {'datasets': {'fixture': ['data']}}}
    else:
        config = {}
    context = capture(checkout, name, config)
    assert context['unsafe_reason'] is None
    assert str(checkout / 'data/input.csv') in context['input_manifest']
    assert context['output_claims']
    boot_context.validate_context(context, checkout)


def test_main_dataset_discovery_uses_ast_without_importing(checkout):
    context = capture(checkout, 'main', {})
    assert str(checkout / 'data/features.txt') in context['input_manifest']
    assert set(context['output_claims']) == {str(checkout / 'data/Results'), str(checkout / 'Results')}


def test_ga_default_path_is_read_from_current_source(checkout):
    context = capture(checkout, 'genetic_algorithm', {})
    assert context['unsafe_reason'] is None
    assert context['data_roots'][0]['path'] == str(checkout / 'data/input.csv')


@pytest.mark.parametrize('change', ['code', 'requirements', 'config', 'data', 'dependency', 'provider'])
def test_changed_inputs_block_before_native_checkpoint_loading(checkout, monkeypatch, change):
    context = capture(checkout)
    if change == 'code':
        (checkout / 'pca.py').write_text('changed = True\n', encoding='utf-8')
    elif change == 'requirements':
        (checkout / 'requirements.txt').write_text('numpy==2.0\n', encoding='utf-8')
    elif change == 'config':
        (checkout / 'config.yaml').write_text('execution: {seed: 99}\n', encoding='utf-8')
    elif change == 'data':
        (checkout / 'data/input.csv').write_text('feature,label\n9,0\n8,1\n', encoding='utf-8')
    elif change == 'provider':
        (checkout / '.env').write_text('SOME_SETTING=changed\n', encoding='utf-8')
    else:
        monkeypatch.setattr(boot_context, '_dependencies', lambda: {'changed-library': '9.9'})
    with pytest.raises(boot_context.ContextError):
        boot_context.validate_context(context, checkout)


def test_directory_discovery_detects_new_source_without_fingerprinting_outputs(checkout):
    config = {'hyperparameters_optimization': {'datasets': {'fixture': ['data']}}}
    context = capture(checkout, 'hyperparameters_optimization', config)
    output = checkout / 'data/Hyperparameter_Optimization'
    output.mkdir()
    (output / 'results.csv').write_text('results\n', encoding='utf-8')
    (checkout / 'data/Feature_Analysis').mkdir()
    (checkout / 'data/Feature_Analysis/cache.csv').write_text('mutable\n', encoding='utf-8')
    boot_context.validate_context(context, checkout)
    (checkout / 'data/new.csv').write_text('feature,label\n7,0\n', encoding='utf-8')
    with pytest.raises(boot_context.ContextError, match='discovered input'):
        boot_context.validate_context(context, checkout)


def test_missing_input_is_readiness_not_different_scientific_data(checkout):
    context = capture(checkout)
    (checkout / 'data/input.csv').unlink()
    with pytest.raises(boot_context.ContextNotReady, match='unavailable'):
        boot_context.validate_context(context, checkout)


@pytest.mark.parametrize(
    'arguments',
    [
        ['--no-resume'],
        ['--from_scratch'],
        ['--force-regenerate-samples'],
        ['--rebuild'],
        ['--rerun-cached-experiments=2'],
        ['--no-resume-unique-generation'],
    ],
)
def test_destructive_or_nonresumable_modes_remain_requested_but_unsafe(checkout, arguments):
    context = capture(checkout, arguments=arguments)
    assert context['argv'][-len(arguments) :] == arguments
    assert context['unsafe_reason']
    with pytest.raises(boot_context.ContextError, match='unsafe'):
        boot_context.validate_context(context, checkout)


def test_converter_in_place_is_truthfully_blocked(checkout):
    context = capture(
        checkout,
        'dataset_converter',
        {'dataset_converter': {'datasets': {'fixture': ['data']}}},
        ['--output', 'in-place'],
    )
    assert 'in-place' in context['unsafe_reason']


def test_sensitive_cli_values_are_never_returned_for_persistence(checkout):
    with pytest.raises(boot_context.ContextError, match='sensitive CLI') as error:
        capture(checkout, arguments=['--password', 'private-do-not-persist'])
    assert 'private-do-not-persist' not in str(error.value)


@pytest.mark.parametrize('python_flags', [['-c', 'print(1)'], ['-X', 'presite=other'], ['-m', 'other']])
def test_arbitrary_python_launcher_is_rejected(checkout, python_flags):
    with pytest.raises(boot_context.ContextError):
        boot_context.capture_context(
            checkout,
            checkout / 'pca.py',
            'pca',
            checkout / 'config.yaml',
            {},
            [sys.executable, *python_flags],
            checkout,
        )


def test_explicit_cli_data_and_output_precedence(checkout):
    alternative = checkout / 'other input.csv'
    alternative.write_text('a,label\n1,0\n', encoding='utf-8')
    context = capture(checkout, arguments=['--dataset_path', str(alternative), '--results_dir', 'chosen output'])
    assert list(context['input_manifest']) == [str(alternative)]
    assert context['output_claims'] == [str(checkout / 'chosen output')]


def test_auxiliary_feature_artifacts_are_immutable_inputs(checkout):
    artifact = checkout / 'data/selector.joblib'
    artifact.write_bytes(b'opaque trusted artifact is hashed, never deserialized')
    config = {
        'hyperparameters_optimization': {'datasets': {'fixture': ['data']}, 'artifact_paths': {'pca': str(artifact)}}
    }
    context = capture(checkout, 'hyperparameters_optimization', config)
    assert str(artifact) in context['input_manifest']
    artifact.write_bytes(b'changed selector')
    with pytest.raises(boot_context.ContextError, match='input bytes'):
        boot_context.validate_context(context, checkout)


def test_gpu_missing_defers_and_gpu_substitution_blocks(checkout, monkeypatch):
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: ['GPU-original'])
    context = capture(checkout, 'wgangp', {'wgangp': {'csv_path': 'data/input.csv'}})
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: [])
    with pytest.raises(boot_context.ContextNotReady, match='not ready'):
        boot_context.validate_context(context, checkout)
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: ['GPU-different'])
    with pytest.raises(boot_context.ContextError, match='substitution'):
        boot_context.validate_context(context, checkout)


def test_manifest_and_schema_tampering_fail_closed(checkout):
    context = capture(checkout)
    for key, value in [
        ('schema_version', 999),
        ('environment', {'API_TOKEN': 'secret'}),
        ('argv', [sys.executable, '-c', 'print(1)']),
        ('entry', str(checkout / 'main.py')),
        ('repo', str(checkout.parent)),
        ('data_roots', [{}]),
        ('output_claims', ['relative/path']),
    ]:
        changed = deepcopy(context)
        changed[key] = value
        with pytest.raises(boot_context.ContextError):
            boot_context.validate_context(changed, checkout)


def test_symlink_target_change_does_not_reuse_another_dataset(checkout):
    original = checkout / 'data/input.csv'
    alias = checkout / 'alias.csv'
    alias.symlink_to(original)
    context = capture(checkout, arguments=['--dataset_path', str(alias)])
    alternative = checkout / 'other.csv'
    alternative.write_bytes(original.read_bytes())
    alias.unlink()
    alias.symlink_to(alternative)
    # Canonical scientific input is persisted, so the original argv's resolution
    # must also remain bound to the enrolled input rather than the new alias.
    with pytest.raises(boot_context.ContextError):
        boot_context.validate_context(context, checkout)


def test_config_changed_blocks_before_discovering_new_configured_paths(checkout, monkeypatch):
    context = capture(checkout)
    (checkout / 'config.yaml').write_text('pca: {execution: {dataset_path: /untrusted/new/path}}\n')
    monkeypatch.setattr(boot_context, '_input_manifest', lambda *_: pytest.fail('data inspected after config changed'))
    with pytest.raises(boot_context.ContextError, match='configuration'):
        boot_context.validate_context(context, checkout)


def test_cuda_runtime_loss_defers_instead_of_allowing_cpu_fallback(checkout, monkeypatch):
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: {'cuda_available': True, 'device_count': 1})
    context = capture(checkout, 'wgangp', {'wgangp': {'csv_path': 'data/input.csv'}})
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: {'cuda_available': False, 'device_count': 0})
    with pytest.raises(boot_context.ContextNotReady, match='CPU fallback is forbidden'):
        boot_context.validate_context(context, checkout)


def test_real_interpreter_runtime_probe_isolated_and_without_cuda_visibility():
    runtime = boot_context._gpu_runtime(
        sys.executable, {'HOME': str(Path.home()), 'PATH': os.defpath, 'CUDA_VISIBLE_DEVICES': ''}
    )
    assert runtime['cuda_available'] is False
    assert runtime['device_count'] == 0


def test_stacking_selector_change_and_new_candidate_block_replay(checkout):
    config = {'dataset': {'datasets': {'fixture': ['data']}}}
    selector = checkout / 'data/Feature_Analysis/Genetic_Algorithm/Genetic_Algorithm_Results.csv'
    selector.parent.mkdir(parents=True)
    selector.write_text('best_features\nfeature\n', encoding='utf-8')
    context = capture(checkout, 'stacking', config)
    assert context['provider_manifest'][str(selector)]
    selector.write_text('best_features\nother_feature\n', encoding='utf-8')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)
    selector.unlink()
    context = capture(checkout, 'stacking', config)
    selector.write_text('best_features\nfeature\n', encoding='utf-8')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)


def test_stacking_dataset_wide_selector_search_detects_new_candidates(checkout):
    dataset = checkout / 'Datasets/Fixture'
    source_dir = dataset / 'Traffic'
    source_dir.mkdir(parents=True)
    (source_dir / 'input.csv').write_text('feature,label\n1,0\n2,1\n', encoding='utf-8')
    config = {'dataset': {'datasets': {'fixture': [str(source_dir)]}}}
    context = capture(checkout, 'stacking', config)
    assert any(spec['kind'] == 'selector-search' for spec in context['data_roots'])
    selector = dataset / 'Other/Feature_Analysis/RFE/RFE_Run_Results.csv'
    selector.parent.mkdir(parents=True)
    selector.write_text('top_features\nfeature\n', encoding='utf-8')
    with pytest.raises(boot_context.ContextError, match='discovered input'):
        boot_context.validate_context(context, checkout)


def test_wgan_config_and_boolean_cli_precedence(checkout):
    config = {
        'wgangp': {'csv_path': 'data/input.csv'},
        'generation': {'resume_unique_generation': False, 'force_regenerate_samples': True},
    }
    blocked = capture(checkout, 'wgangp', config)
    assert blocked['unsafe_reason']
    safe = capture(checkout, 'wgangp', config, ['--resume-unique-generation', '--no-force-regenerate-samples'])
    assert safe['unsafe_reason'] is None
    boot_context.validate_context(safe, checkout)


def test_wgan_output_cli_underscore_alias_and_directory_children_are_claimed(checkout):
    subdir = checkout / 'data/subdir'
    subdir.mkdir()
    (subdir / 'second.csv').write_text('a,label\n2,1\n', encoding='utf-8')
    config = {'dataset': {'datasets': {'fixture': ['data']}}}
    context = capture(checkout, 'wgangp', config, ['--out_dir', 'custom models'])
    assert str(checkout / 'custom models') in context['output_claims']
    assert str(subdir / 'Data_Augmentation') in context['output_claims']


def test_untracked_code_is_unprotected_and_never_silently_replayed(checkout):
    (checkout / 'untracked_model.py').write_text('value = 1\n', encoding='utf-8')
    context = capture(checkout)
    assert 'untracked Python' in context['unsafe_reason']
    with pytest.raises(boot_context.ContextError):
        boot_context.validate_context(context, checkout)


def test_original_environment_base_paths_are_preserved_without_secret_values(checkout, monkeypatch):
    monkeypatch.setenv('HOME', str(checkout / 'private home'))
    monkeypatch.setenv('PATH', '/custom/tools:' + os.environ.get('PATH', os.defpath))
    context = capture(checkout)
    assert context['environment']['HOME'] == str(checkout / 'private home')
    assert context['environment']['PATH'].startswith('/custom/tools:')


def test_module_invocation_from_external_cwd_preserves_original_resolution(checkout, tmp_path, monkeypatch):
    cwd = tmp_path / 'working directory'
    cwd.mkdir()
    monkeypatch.setenv('PYTHONPATH', str(checkout))
    context = boot_context.capture_context(
        checkout,
        checkout / 'pca.py',
        'pca',
        checkout / 'config.yaml',
        {'pca': {'execution': {'dataset_path': str(checkout / 'data/input.csv')}}},
        [sys.executable, '-m', 'pca'],
        cwd,
    )
    assert context['unsafe_reason'] is None
    monkeypatch.delenv('PYTHONPATH')
    boot_context.validate_context(context, checkout)
    (cwd / 'pca.py').write_text('shadow_module = True\n')
    with pytest.raises(boot_context.ContextError, match='module resolution'):
        boot_context.validate_context(context, checkout)


@pytest.fixture
def native_wgan_recovery_gate():
    """Load the real native eligibility predicate without importing training code."""
    source = Path(__file__).resolve().parents[1] / 'wgangp.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    predicate = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == '_wgangp_oom_recovery_allowed'
    )
    namespace: dict = {}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace[predicate.name]


@pytest.mark.parametrize('mode', ['train', 'gen', 'both'])
@pytest.mark.parametrize('source', ['config', 'cli'])
@pytest.mark.parametrize('from_scratch', [False, True])
@pytest.mark.parametrize('resume_generation', [False, True])
def test_wgan_mode_scoped_native_resume_gate_matches_boot_safety(
    checkout, native_wgan_recovery_gate, mode, source, from_scratch, resume_generation
):
    config = {
        'wgangp': {'csv_path': 'data/input.csv', 'mode': mode, 'from_scratch': from_scratch},
        'generation': {'resume_unique_generation': resume_generation},
    }
    arguments = []
    if source == 'cli':
        config['wgangp']['mode'] = 'gen' if mode == 'train' else 'train'
        config['wgangp']['from_scratch'] = False
        config['generation']['resume_unique_generation'] = not resume_generation
        arguments.extend(['--mode', mode])
        if from_scratch:
            arguments.append('--from_scratch')
        arguments.append('--resume-unique-generation' if resume_generation else '--no-resume-unique-generation')
    context = capture(checkout, 'wgangp', config, arguments)
    native_eligible = native_wgan_recovery_gate(config, arguments)
    assert (context['unsafe_reason'] is None) == native_eligible
    if native_eligible:
        boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('mode', ['train', 'gen', 'both'])
@pytest.mark.parametrize('source', ['config', 'flag', 'legacy-alias', 'explicit-disable'])
def test_wgan_force_generation_only_blocks_generation_modes(checkout, mode, source):
    config = {
        'wgangp': {'csv_path': 'data/input.csv', 'mode': mode},
        'generation': {'force_regenerate_samples': source == 'config'},
    }
    arguments = []
    if source == 'flag':
        arguments.append('--force-regenerate-samples')
    elif source in {'legacy-alias', 'explicit-disable'}:
        arguments.append('--force_new_samples')
    if source == 'explicit-disable':
        arguments.append('--no-force-regenerate-samples')
    context = capture(checkout, 'wgangp', config, arguments)
    safe = mode == 'train' or source == 'explicit-disable'
    assert (context['unsafe_reason'] is None) == safe
    if safe:
        boot_context.validate_context(context, checkout)


def test_wgan_missing_mode_defaults_to_both_and_training_scratch_stays_blocked(checkout):
    config = {'wgangp': {'csv_path': 'data/input.csv', 'from_scratch': True}}
    context = capture(checkout, 'wgangp', config)
    assert 'training from scratch' in context['unsafe_reason']


@pytest.mark.parametrize('name', sorted(boot_context.CPU_ONLY_SCRIPTS))
def test_cpu_only_workload_never_depends_on_cuda_readiness(checkout, monkeypatch, name):
    config: dict
    if name in {'dataset_converter', 'dataset_descriptor'}:
        config = {name: {'datasets': {'fixture': ['data']}}}
    elif name == 'genetic_algorithm':
        config = {'paths': {'csv_path': 'data/input.csv'}}
    else:
        config = {name: {'execution': {'dataset_path': 'data/input.csv'}}}
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: pytest.fail('irrelevant GPU inventory probe'))
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: pytest.fail('irrelevant CUDA runtime probe'))
    context = capture(checkout, name, config)
    assert context['unsafe_reason'] is None
    assert context['gpu_runtime'] == {'required': False}
    assert context['gpu_uuids'] == []
    boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('source', ['config', 'cli', 'both'])
def test_wgan_explicit_cpu_selection_ignores_unavailable_gpus(checkout, monkeypatch, source):
    config = {'wgangp': {'csv_path': 'data/input.csv', 'force_cpu': source in {'config', 'both'}}}
    arguments = ['--force_cpu'] if source in {'cli', 'both'} else []
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: pytest.fail('force_cpu requires no GPU inventory'))
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: pytest.fail('force_cpu requires no CUDA runtime'))
    context = capture(checkout, 'wgangp', config, arguments)
    assert context['unsafe_reason'] is None
    assert context['gpu_runtime'] == {'required': False}
    boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('name', ['main', 'stacking', 'hyperparameters_optimization', 'wgangp'])
def test_gpu_capable_workloads_keep_conservative_device_guards(checkout, monkeypatch, name):
    config: dict
    if name == 'main':
        config = {}
    elif name == 'hyperparameters_optimization':
        config = {name: {'datasets': {'fixture': ['data']}}}
    elif name == 'stacking':
        config = {'dataset': {'datasets': {'fixture': ['data']}}}
    else:
        config = {'wgangp': {'csv_path': 'data/input.csv', 'force_cpu': False}}
    runtime = {'cuda_available': True, 'device_count': 1}
    monkeypatch.setattr(boot_context, '_gpu_runtime', lambda *_: dict(runtime))
    monkeypatch.setattr(boot_context, '_gpu_inventory', lambda *_: ['GPU-original'])
    context = capture(checkout, name, config)
    assert context['gpu_runtime']['cuda_available'] is True
    runtime.update(cuda_available=False, device_count=0)
    with pytest.raises(boot_context.ContextNotReady, match='CPU fallback'):
        boot_context.validate_context(context, checkout)


@pytest.mark.skipif(os.name == 'nt', reason='GPU inventory backend requires POSIX executable commands')
def test_gpu_inventory_uses_captured_path_without_login_environment(tmp_path, monkeypatch):
    tools = tmp_path / 'captured tools'
    tools.mkdir()
    executable = tools / 'nvidia-smi'
    executable.write_text("#!/bin/sh\nprintf '%s\\n' GPU-captured-path\n", encoding='utf-8')
    executable.chmod(0o700)
    monkeypatch.setenv('PATH', '/unrelated-daemon-path')
    assert boot_context._gpu_inventory({'PATH': str(tools)}) == ['GPU-captured-path']


def private_notification_provider(tmp_path):
    provider = tmp_path / 'producer.env'
    secret = tmp_path / 'producer.secret'
    ca = tmp_path / 'relay.ca'
    secret.write_text('isolated-private-secret-' + 'x' * 40, encoding='utf-8')
    ca.write_text('isolated-ca-manifest-bytes', encoding='utf-8')
    for path in (secret, ca):
        path.chmod(0o600)
    provider.write_text(
        'TELEGRAM_API_KEY=123456:private-provider-token\nCHAT_ID=private-provider-chat\n'
        f'XDG_STATE_HOME={tmp_path / "telegram-state"}\n'
        'DDOS_TELEGRAM_RELAY_URL=https://relay.example.invalid\n'
        'DDOS_TELEGRAM_RELAY_PRODUCER=host-one\nDDOS_TELEGRAM_RELAY_BOT=research\n'
        f'DDOS_TELEGRAM_RELAY_SECRET_FILE={secret}\nDDOS_TELEGRAM_RELAY_CA_FILE={ca}\n'
        'OMP_NUM_THREADS=99\n',
        encoding='utf-8',
    )
    provider.chmod(0o600)
    return provider, secret, ca


def test_private_provider_replay_restores_routing_without_persisting_credentials(checkout, tmp_path, monkeypatch):
    from utils.service_setup import load_provider_environment

    provider, secret, ca = private_notification_provider(tmp_path)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    launched = load_provider_environment(provider, base=dict(os.environ))
    for key, value in launched.items():
        monkeypatch.setenv(key, value)
    context = capture(checkout, arguments=('--dataset_path', 'data/input.csv'))
    assert context['environment']['OMP_NUM_THREADS'] == '3'
    assert context['environment']['XDG_STATE_HOME'] == str(tmp_path / 'telegram-state')
    assert context['environment'][boot_context.TELEGRAM_PROVIDER_ENV] == str(provider)
    assert all(str(path) in context['provider_manifest'] for path in (provider, secret, ca))
    serialized = json.dumps(context)
    assert 'private-provider-token' not in serialized
    assert 'private-provider-chat' not in serialized
    assert 'isolated-private-secret' not in serialized
    original_argv = context['argv'][:]
    for key in list(os.environ):
        if key == 'CHAT_ID' or key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')):
            monkeypatch.delenv(key)
    replayed = boot_context.replay_environment(context)
    assert replayed['DDOS_TELEGRAM_RELAY_PRODUCER'] == 'host-one'
    assert replayed['TELEGRAM_API_KEY'] == '123456:private-provider-token'
    assert replayed['OMP_NUM_THREADS'] == '3'
    assert context['argv'] == original_argv
    assert 'TELEGRAM_API_KEY' not in os.environ
    boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('changed', ['provider', 'secret', 'ca', 'permissions', 'missing_manifest'])
def test_changed_private_provider_blocks_replay_before_scientific_start(checkout, tmp_path, monkeypatch, changed):
    from utils.service_setup import load_provider_environment

    provider, secret, ca = private_notification_provider(tmp_path)
    for key, value in load_provider_environment(provider, base=dict(os.environ)).items():
        monkeypatch.setenv(key, value)
    context = capture(checkout)
    if changed == 'permissions':
        provider.chmod(0o644)
    elif changed == 'missing_manifest':
        del context['provider_manifest'][str(provider)]
    else:
        {'provider': provider, 'secret': secret, 'ca': ca}[changed].write_text(
            'changed private input', encoding='utf-8'
        )
    with pytest.raises(boot_context.ContextError, match='private notification provider'):
        boot_context.validate_context(context, checkout)


def test_private_provider_must_match_the_original_process(checkout, tmp_path, monkeypatch):
    from utils.service_setup import load_provider_environment

    provider, _, _ = private_notification_provider(tmp_path)
    for key, value in load_provider_environment(provider, base=dict(os.environ)).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'another-host')
    with pytest.raises(boot_context.ContextError, match='private notification provider'):
        capture(checkout)


@pytest.mark.parametrize('changed', ['selection', 'synthetic', 'provenance', 'quality', 'selector'])
def test_selected_stacking_replay_authenticates_inputs_and_preserves_output_ownership(checkout, changed):
    config = {'evaluation': {'experiment_run_workers': {2: 1}}}
    config_file = checkout / 'config.yaml'
    config_file.write_text('evaluation: {experiment_run_workers: {2: 1}}\n')
    arguments = ['--dataset-path', 'data', '--test-augmentation', '--feature-sets', 'full']
    sample = checkout / 'data/Data_Augmentation/Samples/input_data_augmented.csv'
    sample.parent.mkdir(parents=True)
    sample.write_text('feature,label\n1,0\n2,1\n')
    provenance = sample.with_suffix('.provenance.json')
    selector = checkout / 'data/Feature_Analysis/PCA/PCA_Results.csv.hpo-provenance.json'
    first = capture(checkout, 'stacking', config, arguments)
    override = arguments + ['--experiment-run-workers', '1=1,6=1']
    second = capture(checkout, 'stacking', config, override)
    assert second['argv'][-2:] == override[-2:]
    assert first['output_claims'] == second['output_claims']
    cleared = capture(checkout, 'stacking', config, arguments + ['--experiment-run-workers', '2=0'])
    assert str(sample) not in cleared['provider_manifest']
    for context in (first, second):
        assert context['provider_manifest'][str(sample)]
        assert context['provider_manifest'][str(provenance)] is None
        assert context['provider_manifest'][str(selector)] is None
        boot_context.validate_context(context, checkout)
    path = {
        'selection': config_file,
        'synthetic': sample,
        'provenance': provenance,
        'quality': sample.with_suffix('.quality.json'),
        'selector': selector,
    }[changed]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('changed\n')
    for context in (first, second):
        with pytest.raises(boot_context.ContextError, match='provider changed'):
            boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('setting', ['CONTROL_MODE', 'RELAY_URL', 'CONTROL_API_KEY'])
def test_transient_control_selection_blocks_unsafe_replay(checkout, monkeypatch, setting):
    """Losing even a partial routing configuration must not enable a local poller after reboot."""
    monkeypatch.delenv(boot_context.TELEGRAM_PROVIDER_ENV, raising=False)
    monkeypatch.setenv('DDOS_TELEGRAM_' + setting, 'synthetic-routing-value')
    context = capture(checkout)
    assert 'synthetic-routing-value' not in json.dumps(context)
    assert context['unsafe_reason'] == 'Telegram routing requires a private provider for boot replay'
    with pytest.raises(boot_context.ContextError, match='private provider'):
        boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('fallback', [False, True])
def test_descriptor_partial_installation_snapshot(checkout, fallback):
    from utils import boot_recovery

    missing = checkout / 'Datasets/KDD-Dataset/Converted'
    section = {'datasets': {'available': ['data'], 'optional': [str(missing)]}}
    config = section if fallback else {'dataset_descriptor': section}
    args = ('--process-name', 'AllAvailable', '--config', 'config.yaml', '--dataset-tsne', '--tsne-drop-empty-columns')
    context = capture(checkout, 'dataset_descriptor', config, arguments=args)
    assert context['unsafe_reason'] is None
    assert context['argv'][-len(args) :] == list(args)
    assert str(checkout / 'data/input.csv') in context['input_manifest']
    assert str(missing / 'Dataset_Description') in context['output_claims']
    assert not any(boot_recovery._overlap(path, str(checkout / 'Stacking')) for path in context['output_claims'])
    boot_context.validate_context(context, checkout)
    missing.mkdir(parents=True)
    with pytest.raises(boot_context.ContextError, match='previously absent'):
        boot_context.validate_context(context, checkout)
    missing.rmdir()
    (checkout / 'data/input.csv').unlink()
    with pytest.raises(boot_context.ContextError, match='no immutable'):
        boot_context.validate_context(context, checkout)


def test_descriptor_replay_ignores_mutable_artifacts_but_binds_source_csvs(checkout, monkeypatch):
    data = checkout / 'data'
    converted = data / 'Converted/source.csv'
    converted.parent.mkdir()
    converted.write_text('feature,label\n5,0\n')
    cache = data / 'Stacking/Cache_Results/run.csv'
    custom = data / 'experiments/exports/results.csv'
    generated = [cache, custom, data / 'input_data_augmented.csv', data / 'input_synthetic.csv']
    for path in generated:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('old')
    config = {
        'dataset_descriptor': {'datasets': {'set': ['data', str(cache), 'data/input_synthetic.csv']}},
        'execution': {'ignore_dirs': []},
        'stacking': {'results_dir': 'experiments/exports'},
        'wgangp': {'results_suffix': '_synthetic'},
    }
    context = json.loads(json.dumps(capture(checkout, 'dataset_descriptor', config)))
    assert set(context['input_manifest']) == {str(data / 'input.csv'), str(converted)}
    assert [item['path'] for item in context['data_roots']] == [str(data)]
    for path in generated:
        path.write_text('new')
    cache.unlink()
    (cache.parent / 'new.csv').write_text('new')
    monkeypatch.chdir(checkout.parent)
    boot_context.validate_context(context, checkout)
    added = data / 'added.csv'
    added.write_text('feature,label\n1,1\n')
    with pytest.raises(boot_context.ContextError, match='changed'):
        boot_context.validate_context(context, checkout)
    added.unlink()
    converted.write_text('feature,label\n6,0\n')
    with pytest.raises(boot_context.ContextError, match='changed'):
        boot_context.validate_context(context, checkout)
    converted.unlink()
    with pytest.raises(boot_context.ContextError, match='changed'):
        boot_context.validate_context(context, checkout)


def test_descriptor_replay_filters_restricted_to_descriptor_inputs(checkout):
    config = {'dataset_descriptor': {'datasets': {'set': ['data/input.csv']}}}
    context = capture(checkout, 'dataset_descriptor', config)
    boot_context.validate_context(context, checkout)
    malformed = deepcopy(context)
    malformed['data_roots'][0]['dirs'] = [None]
    with pytest.raises(boot_context.ContextError, match='discovery filter'):
        boot_context.validate_context(malformed, checkout)
    other = capture(checkout)
    other['data_roots'] = context['data_roots']
    with pytest.raises(boot_context.ContextError, match='discovery path'):
        boot_context.validate_context(other, checkout)


def test_descriptor_absence_is_not_a_general_input_bypass(checkout):
    missing = {'datasets': {'optional': ['missing']}}
    with pytest.raises(boot_context.ContextError, match='no immutable'):
        capture(checkout, 'dataset_descriptor', {'dataset_descriptor': missing})
    with pytest.raises(boot_context.ContextNotReady, match='unavailable'):
        capture(checkout, 'dataset_converter', {'dataset_converter': missing})
    (checkout / 'broken').symlink_to(checkout / 'absent')
    with pytest.raises(boot_context.ContextNotReady, match='unavailable'):
        capture(checkout, 'dataset_descriptor', {'dataset_descriptor': {'datasets': {'set': ['data', 'broken']}}})


def test_hpo_replay_preserves_scheduler_ceilings(checkout, monkeypatch):
    """Reboot without scheduler environment must retain the original resource constraints."""
    name = 'hyperparameters_optimization'
    keys = ('LOKY_MAX_CPU_COUNT', 'SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE', 'NSLOTS', 'PBS_NP')
    for key in keys:
        monkeypatch.setenv(key, '2')
    arguments = ['--classifier-workers', '-1', '--classifier-cpu-budget=-2']
    context = capture(checkout, name, {name: {'datasets': {'fixture': ['data']}}}, arguments=arguments)
    for key in keys:
        monkeypatch.delenv(key)
    boot_context.validate_context(context, checkout)
    assert context['argv'][-3:] == arguments
    assert all(boot_context.replay_environment(context)[key] == '2' for key in keys)


@pytest.mark.parametrize(
    'method,folder,filename',
    [
        ('pca', 'PCA', 'PCA_Results.csv'),
        ('rfe', 'RFE', 'RFE_Run_Results.csv'),
        ('ga', 'Genetic_Algorithm', 'Genetic_Algorithm_Results.csv'),
        ('extra_trees', 'Extra_Trees', 'Extra_Trees_Results.csv'),
    ],
)
def test_scoped_selector_and_evidence_are_bound_across_replay(checkout, method, folder, filename):
    source = checkout / 'data/input.csv'
    base = source.parent / 'Feature_Analysis' / folder
    scoped = training_directory(base, source) / ('RFE_Results.csv' if method == 'rfe' else filename)
    scoped.parent.mkdir(parents=True)
    legacy = base / filename
    legacy.write_text('legacy')
    args = ['--dataset-path', str(source), '--feature-sets', 'full, ' + method.upper()]
    context = capture(checkout, 'stacking', {}, args)
    assert context['provider_manifest'][str(receipt(legacy))] is None
    assert context['provider_manifest'][str(scoped)] is None
    boot_context.validate_context(context, checkout)
    receipt(scoped).write_text('orphan')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)
    scoped.write_text('train')
    context = capture(checkout, 'stacking', {}, args)
    boot_context.validate_context(context, checkout)
    receipt(scoped).write_text('replaced')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)
    receipt(scoped).write_text('orphan')
    scoped.unlink()
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)


def test_combined_and_emerging_sibling_rankings_are_bound(checkout):
    partition = checkout / 'data'
    export = checkout / 'rankings'
    config = {'extra_trees': {'export': {'results_dir': str(export), 'results_filename': 'rank.csv'}}}
    args = ['--dataset-path', 'data/input.csv', '--feature-sets', 'extra_trees']
    combined = training_directory(export, partition) / 'rank.csv'
    combined.parent.mkdir(parents=True)
    combined.write_text('combined')
    context = capture(checkout, 'stacking', config, args)
    assert context['provider_manifest'][str(combined)]
    assert context['provider_manifest'][str(receipt(combined))] is None
    boot_context.validate_context(context, checkout)
    sibling = partition / 'new.csv'
    sibling.write_text('feature,label\n1,0')
    ranked = training_directory(export, sibling) / 'rank.csv'
    ranked.parent.mkdir(parents=True)
    ranked.write_text('new ranking')
    with pytest.raises(boot_context.ContextError, match='discovered input'):
        boot_context.validate_context(context, checkout)
    context = capture(checkout, 'stacking', config, args)
    sibling.unlink()
    with pytest.raises(boot_context.ContextError, match='discovered input'):
        boot_context.validate_context(context, checkout)


def test_selector_inputs_cannot_collide_with_owned_output(checkout):
    config = {'extra_trees': {'export': {'results_dir': 'Stacking/custom'}}}
    with pytest.raises(boot_context.ContextError, match='overlaps a mutable output claim'):
        capture(checkout, 'stacking', config, ['--dataset-path', 'data/input.csv'])


def test_extra_trees_owns_scoped_outputs_under_legacy_base(checkout):
    config = {'execution': {'dataset_path': 'data'}, 'extra_trees': {'export': {'results_dir': 'custom'}}}
    context = capture(checkout, 'extra_trees', config)
    base = checkout / 'data/custom'
    assert context['output_claims'] == [str(base)]
    ranking = training_directory(base, checkout / 'data') / 'Extra_Trees_Results.csv'
    ranking.parent.mkdir(parents=True)
    ranking.write_text('new output')
    receipt(ranking).write_text('companion')
    boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('method,section', [('ga', 'genetic_algorithm'), ('pca', 'pca'), ('rfe', 'rfe')])
def test_configured_selector_overrides_bind_corrected_export(checkout, method, section):
    config = {section: {'export': {'results_dir': 'Custom', 'results_filename': 'custom.csv'}}}
    context = capture(checkout, 'stacking', config, ['--dataset-path', 'data/input.csv', '--feature-sets', method])
    scoped = training_directory(checkout / 'data/Custom', 'input.csv') / 'custom.csv'
    assert context['provider_manifest'][str(scoped)] is None
    scoped.parent.mkdir(parents=True)
    scoped.write_text('selected')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)


@pytest.mark.parametrize('custom', [True, False])
def test_stacking_boot_tracks_hpo_winner_receipts_without_rereading_inputs(tmp_path, monkeypatch, custom):
    source = tmp_path / 'data.csv'
    source.write_text('x,label\n1,a\n')
    stack = {'hpo_results_path': 'choice.csv'} if custom else {}
    table = tmp_path / stack.get(
        'hpo_results_path', 'Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv'
    )
    table.parent.mkdir(exist_ok=True)
    table.write_text('experiment_id\n' + 'a' * 64 + '\n')
    config = {'stacking': stack}
    enrolled = {str(source): boot_context._sha256(source)}
    fingerprint = boot_context._sha256

    def only_auxiliary(path):
        assert path != source
        return fingerprint(path)

    monkeypatch.setattr(boot_context, '_sha256', only_auxiliary)
    _, specs = boot_context._selector_sources('stacking', config, [source], enrolled, {}, tmp_path)
    assert boot_context._input_manifest(specs, [], enrolled) == enrolled
    directory = table.with_name(table.name + '.selection')
    directory.mkdir()
    (directory / 'model.joblib').write_bytes(b'never load a model')
    receipt_path = directory / ('a' * 64 + '.json')
    receipt_path.write_text('winner')
    captured = boot_context._input_manifest(specs, [], enrolled)
    assert captured == {**enrolled, str(receipt_path): fingerprint(receipt_path)}
    receipt_path.write_text('changed')
    assert captured != boot_context._input_manifest(specs, [], enrolled)
    receipt_path.unlink()
    assert boot_context._input_manifest(specs, [], enrolled) == enrolled
    receipt_path.symlink_to(source)
    with pytest.raises(boot_context.ContextError, match='unsafe HPO'):
        boot_context._input_manifest(specs, [], enrolled)


def test_adaptive_generation_replay_checks_external_validation_bytes(checkout):
    validation = checkout / 'validation.csv'
    validation.write_text('x,y\n3,a\n')
    config = {
        'wgangp': {'csv_path': 'data/input.csv'},
        'generation': {
            'selection_validation': {
                'policy': 'utility_v1',
                'real_training': 'data/input.csv',
                'real_validation': 'validation.csv',
            }
        },
    }
    context = capture(checkout, 'wgangp', config)
    training = capture(checkout, 'wgangp', config, ['--mode', 'train'])
    assert context['provider_manifest'][str(validation)]
    assert str(validation) not in training['provider_manifest']
    boot_context.validate_context(context, checkout)
    validation.write_text('x,y\n3,b\n')
    with pytest.raises(boot_context.ContextError, match='provider changed'):
        boot_context.validate_context(context, checkout)
    boot_context.validate_context(training, checkout)
