"""Process-name CLI coverage for executable pipeline scripts."""

import ast  # Inspect parser wiring without importing expensive pipeline dependencies.
from pathlib import Path  # Resolve repository script paths.
import unittest  # Provide the repository-standard focused test runner.

SCRIPT_NAMES = (
    "main.py",
    "genetic_algorithm.py",
    "pca.py",
    "dataset_converter.py",
    "hyperparameters_optimization.py",
    "dataset_descriptor.py",
    "rfe.py",
    "extratrees.py",
    "stacking.py",
    "wgangp.py",
)  # Define every process-name-enabled entry point.


class ProcessNameCliCoverageTests(unittest.TestCase):
    """Verify every executable entry point exposes and applies process naming."""

    def test_all_entry_points_expose_and_apply_process_name(self):
        """
        Verify every supported script parses and applies the process-name option.

        :return: None.
        """

        repository_root = (
            Path(__file__).resolve().parents[1]
        )  # Resolve the shared repository root from this focused test.
        for script_name in SCRIPT_NAMES:  # Validate every requested executable consistently.
            source = (repository_root / script_name).read_text(
                encoding="utf-8"
            )  # Load source without triggering pipeline imports or global side effects.
            syntax_tree = ast.parse(
                source, filename=script_name
            )  # Require syntactically valid Python before inspecting calls.
            declarations = syntax_tree
            if script_name == "main.py":
                # Follow the extracted factory and require the worker to consume its result.
                imports = [ast.unparse(n) for n in syntax_tree.body if isinstance(n, ast.ImportFrom)]
                self.assertIn("from utils import baseline_cli as _baseline_cli", imports)
                bindings = [ast.unparse(n) for n in ast.walk(syntax_tree) if isinstance(n, ast.Assign)]
                self.assertIn("runtime_args = configure_baseline(sys.argv[1:])", bindings)
                (configure,) = [
                    node
                    for node in syntax_tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "configure_baseline"
                ]
                self.assertIn(
                    "args = _baseline_cli.parser().parse_args(argv)", [ast.unparse(n) for n in configure.body]
                )
                self.assertIn("return args", [ast.unparse(n) for n in configure.body])
                self.assertTrue(
                    any(
                        isinstance(n, ast.Call)
                        and ast.unparse(n.func) == "set_runtime_process_name"
                        and n.args
                        and ast.unparse(n.args[0]) == "runtime_args.process_name"
                        for n in ast.walk(syntax_tree)
                    )
                )
                path = repository_root / "utils/baseline_cli.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            elif script_name == "dataset_converter.py":
                self.assertIn("from utils import converter_cli as _converter_cli", source)
                self.assertIn("parser = _converter_cli.parser()", source)
                self.assertIn("cli_args.process_name", source)
                path = repository_root / "utils/converter_cli.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            elif script_name == "dataset_descriptor.py":
                self.assertIn("from utils import descriptor_cli as _descriptor_cli", source)
                self.assertIn("parser = _descriptor_cli.parser()", source)
                self.assertIn("args.process_name", source)
                path = repository_root / "utils/descriptor_cli.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            elif script_name in {"genetic_algorithm.py", "extratrees.py", "pca.py", "rfe.py", "wgangp.py"}:
                module = "ga_cli" if script_name == "genetic_algorithm.py" else f"{Path(script_name).stem}_cli"
                self.assertIn(f"from utils.{module} import build_cli_parser", source)
                self.assertIn("parser: argparse.ArgumentParser = build_cli_parser()", source)
                name = "args" if script_name in {"pca.py", "rfe.py", "wgangp.py"} else "cli_args"
                self.assertIn(f"{name}.process_name", source)
                path = repository_root / "utils" / f"{module}.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            elif script_name == "hyperparameters_optimization.py":
                self.assertIn("from utils.hpo_cli import build_cli_parser as parser", source)
                self.assertIn("return parser()", source)
                self.assertIn("parser = build_cli_parser()", source)
                self.assertIn("cli_args.process_name", source)
                path = repository_root / "utils/hpo_cli.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            elif script_name == "stacking.py":
                self.assertIn("return cli_config.build_cli_parser(", source)
                self.assertIn("parser = _build_cli_parser()", source)
                path = repository_root / "utils/stacking/cli_config.py"
                declarations = ast.parse(path.read_bytes(), filename=str(path))
            process_option_found = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                and any(
                    isinstance(argument, ast.Constant) and argument.value == "--process-name" for argument in node.args
                )
                for node in ast.walk(declarations)
            )  # Locate the exact CLI option declaration.
            process_setter_found = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "set_runtime_process_name"
                for node in ast.walk(syntax_tree)
            )  # Locate the shared runtime naming call.
            self.assertTrue(
                process_option_found, f"{script_name} does not expose --process-name"
            )  # Require the public CLI option.
            self.assertTrue(
                process_setter_found, f"{script_name} does not apply --process-name"
            )  # Require the parsed value to affect the process title.


if __name__ == "__main__":
    unittest.main()  # Run the focused cross-script contract directly.
