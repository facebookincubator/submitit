import pytest

from . import slurm


@pytest.mark.parametrize("state", ["SUSPENDED", "RESIZING", "CONFIGURING", "REQUEUE_HOLD"])
def test_unfinished_states_are_not_done(state: str) -> None:
    watcher = slurm.SlurmInfoWatcher()
    watcher.register_job("123")
    watcher._info_dict = {"123": {"State": state}}
    assert not watcher.is_done("123", mode="cache")
