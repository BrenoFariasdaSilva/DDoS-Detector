"""Exercise interruption at each selector publication boundary."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from utils import selection_evidence as evidence


@pytest.fixture
def pair(tmp_path):
    source = tmp_path / "source"
    source.write_text("measurements")
    return tmp_path / "report.csv", evidence.build("rfe", source, "label", ["x"], [1, 2], [3], 42)


def write(path, record, text):
    with evidence.publication(path, record):
        path.write_text(text)
        evidence.publish(path, record)


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("finish", [True, False])
def test_recover_only_verified_pair(pair, prior, finish):
    path, record = pair
    if prior:
        write(path, record, "initial")
    with pytest.raises(RuntimeError):
        with evidence.publication(path, record):
            path.write_text("replacement")
            if finish:
                evidence.publish(path, record)
            raise RuntimeError("interrupted")
    with pytest.raises(evidence.SelectionConflict):
        evidence.recover_publication(path, dict(record, seed=7))
    assert evidence.matches(path, record) == (prior or finish)
    if finish or prior:
        assert path.read_text() == ("replacement" if finish else "initial")
    else:
        assert not path.exists()
    if not finish:
        assert any(p.read_text() == "replacement" for p in path.parent.glob("*.interrupted"))
    write(path, record, "fresh")
    assert evidence.matches(path, record)


def test_never_adopt_unknown_data(pair):
    path, record = pair
    path.write_text("historical")
    with pytest.raises(evidence.SelectionConflict):
        write(path, record, "replacement")
    assert path.read_text() == "historical"
    assert not evidence.receipt(path).exists()


def test_concurrent_writers_serialize(pair):
    path, record = pair
    started = Event()

    def second():
        started.set()
        write(path, record, "second")

    with ThreadPoolExecutor(1) as pool:
        with evidence.publication(path, record):
            path.write_text("first")
            job = pool.submit(second)
            assert started.wait(5)
            assert not job.done()
            evidence.publish(path, record)
        job.result(timeout=5)
    assert evidence.matches(path, record)
    assert Path(path).read_text() == "second"
