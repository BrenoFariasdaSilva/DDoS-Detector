"""Clean installs must include the converter reader and honor the existing SVM fallback."""

from pathlib import Path

from packaging.requirements import Requirement


def test_converter_and_optional_native_wheel():
    lines = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text().splitlines()
    packages = [Requirement(line) for line in lines if line.strip() and not line.lstrip().startswith("#")]
    (scapy,) = [item for item in packages if item.name.lower() == "scapy"]
    assert scapy.marker is None and str(scapy.specifier) == "==2.7.0"
    (native,) = [item for item in packages if item.name.lower() == "thundersvm"]
    assert str(native.specifier) == "==0.3.12" and native.marker is not None
    for system, machine, selected in [
        ("darwin", "arm64", False),
        ("darwin", "x86_64", True),
        ("linux", "x86_64", True),
        ("linux", "arm64", True),
        ("win32", "AMD64", True),
    ]:
        assert native.marker.evaluate({"sys_platform": system, "platform_machine": machine}) is selected
