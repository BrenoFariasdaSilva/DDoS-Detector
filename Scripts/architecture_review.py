"""Compare experimental boundaries in committed trees without importing PR code."""

import ast
import json
import re
import subprocess
import sys

DIRECTORY = "docs/architecture/experimental-path"
SOURCE = f"{DIRECTORY}/experimental-path.architecture.json"
HTML = f"{DIRECTORY}/index.html"

# Order matters for split/fit/augmentation. Ignore unrelated calls and line churn.
HANDOFFS = set("""
process_dataset_paths execute_both_mode_pipeline execute_combined_files_mode_pipeline
execute_binary_mode_pipeline separate_runs combined_runs execute_runs load_and_preprocess_dataset
preprocess_dataframe prepare_evaluation_data_splits scale_and_split train_test_split
load_feature_selection_results prepare_feature_plan apply_pca_transformation
prepare_dataset_training_data select_disk_synthetic_training_rows process_augmented_data_evaluation
find_data_augmentation_file evaluate_on_dataset run_individual_classifiers_for_feature_set
run_stacking_evaluation_for_feature_set fit_classifier_with_progress evaluate_stacking_classifier
schedule_explainability_job run_explainability_pipeline run_automl_pipeline
load_cache_results persist_cache_result_entry save_stacking_results generate_ratio_comparison_report
start_memory_watcher set_threads_limit_based_on_ram train_and_evaluate_models
process_single_dataset_entry combined_inventory
""".split())
GUARDS = {"original_only", "original_training_augmented_training", "test_data_augmentation",
          "automl_only", "explainability", "cache_recovery_only"}


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def changed(base, head):
    return git("diff", "--no-renames", "--name-only", "-z", base, head).split("\0")[:-1]


def signature(ref, path):
    if not git("ls-tree", ref, "--", path):
        return {}
    tree = ast.parse(git("show", f"{ref}:{path}"), filename=path)
    result = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            result["entry"] = True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        events = []
        for item in ast.walk(node):
            if isinstance(item, ast.Call):
                name = getattr(item.func, "attr", getattr(item.func, "id", None))
                if name in HANDOFFS:
                    events.append((item.lineno, name))
            if isinstance(item, ast.If) and any(
                isinstance(part, ast.Constant) and part.value in GUARDS for part in ast.walk(item.test)
            ):
                events.append((item.lineno, ast.dump(item.test)))
        if events and (node.name in HANDOFFS or node.name == "main" or any(name in HANDOFFS for _, name in events)):
            result.setdefault(node.name, []).append([event for _, event in sorted(events)])
    return result


def major(base, head):
    for path in changed(base, head):
        if path.endswith(".py") and ("/" not in path or path.startswith(("utils/", "classifiers/", "Dashboards/"))):
            if signature(base, path) != signature(head, path):
                print(f"Experimental entry point, handoff or guard changed in {path}", file=sys.stderr)
                return True
    return False


def claims(spec):
    return [[{k: v for k, v in obj.items() if k not in ("sources", "citations")}
             for obj in spec[key]] for key in ("components", "connections")]


def verify(base, head):
    old, new = [json.loads(git("show", f"{ref}:{SOURCE}")) for ref in (base, head)]
    pin = new["meta"]["repository"]["revision"]
    if not re.fullmatch("[0-9a-f]{40}", pin) or git("merge-base", pin, head).strip() != pin:
        sys.exit("Pin the reviewed source commit on this PR.")
    if any(
        p == "Makefile" or (p.endswith((".py", ".yaml", ".yml")) and not p.startswith(("tests/", ".github/")))
        for p in changed(pin, head)
    ):
        sys.exit("Retrace the latest source commit before committing the diagram.")
    if claims(old) == claims(new) or HTML not in changed(base, head):
        sys.exit("Major change requires updated architecture claims and regenerated HTML.")
    if new["meta"]["output"] != HTML or new["meta"]["repository"]["url"] != old["meta"]["repository"]["url"]:
        sys.exit("Unexpected diagram destination or repository.")
    for path in (SOURCE, HTML):
        if not git("ls-tree", head, "--", path).startswith("100644 "):
            sys.exit(f"Expected a regular file at {path}")


if __name__ == "__main__":
    command, base_ref, head_ref = sys.argv[1:]
    base_ref = git("merge-base", base_ref, head_ref).strip()
    if command == "detect":
        print("major" if major(base_ref, head_ref) else "minor")
    elif command == "verify":
        verify(base_ref, head_ref)
    else:
        sys.exit("Expected detect or verify and two Git revisions.")
