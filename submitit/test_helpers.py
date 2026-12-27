# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import subprocess
import time
import typing as tp
import warnings
from pathlib import Path

import pytest

from . import helpers
from .core import core, utils


def _three_time(x: int) -> int:
    return 3 * x


def test_checkpoint_deprecation() -> None:
    class Legacy:
        def __call__(self) -> None:
            pass

        def checkpoint(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:  # pylint: disable=unused-argument
            return "legacy"

    class LegacyOverride(Legacy, helpers.Checkpointable):
        pass

    for cls in (Legacy, LegacyOverride):
        with pytest.warns(FutureWarning, match="__submitit_checkpoint__"):
            assert utils.DelayedSubmission(cls())._checkpoint_function() == "legacy"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert utils.DelayedSubmission(helpers.FunctionSequence())._checkpoint_function() is not None


requires_rsync = pytest.mark.skipif(
    not helpers.RsyncSnapshot.available(), reason="Rsync is required for snapshotting"
)


def test_function_sequence_checkpoint(tmp_path: Path) -> None:
    file = tmp_path / "test_funcseq.pkl"
    fs0 = helpers.FunctionSequence(verbose=True)
    fs0.add(_three_time, 4)
    fs0.add(_three_time, 5)
    assert len(fs0) == 2
    assert sum(x.done() for x in fs0) == 0
    utils.cloudpickle_dump(fs0, file)
    fs1 = utils.pickle_load(file)
    assert sum(x.done() for x in fs1) == 0
    assert fs1() == [12, 15]
    assert sum(x.done() for x in fs1) == 2


def test_as_completed(executor) -> None:
    def f(x: float) -> float:
        time.sleep(x)
        return x

    slow, fast = 1.5, 0.1  # slow >= 1.5s, else it may finish before polling starts
    jobs = executor.map_array(f, [slow, fast, fast])
    start = time.time()
    finished_jobs = []
    for n, j in enumerate(helpers.as_completed(jobs, poll_frequency=0.1)):
        elapsed = time.time() - start
        if n < 2:
            assert elapsed < slow, "results come before the slow job finishes"
        finished_jobs.append(j)
    assert [fast, fast, slow] == [j.result() for j in finished_jobs], "fast jobs first"
    assert jobs[0] is finished_jobs[-1]


@requires_rsync
def test_snapshot(tmp_path: Path) -> None:
    cwd = Path.cwd()
    with helpers.RsyncSnapshot(tmp_path):
        assert Path.cwd() == tmp_path
        assert (tmp_path / "submitit/test_helpers.py").exists()
    assert Path.cwd() == cwd


@requires_rsync
def test_snapshot_excludes(tmp_path: Path) -> None:
    exclude = ["submitit/test_*"]
    with helpers.RsyncSnapshot(snapshot_dir=tmp_path, exclude=exclude):
        assert (tmp_path / "submitit/helpers.py").exists()
        assert not (tmp_path / "submitit/test_helpers.py").exists()


@requires_rsync
@pytest.mark.parametrize("with_submodules", (True, False))
@pytest.mark.parametrize("name", ("café.py", "16bit.py"))
def test_snapshot_file_names(tmp_path: Path, name: str, with_submodules: bool) -> None:
    root = tmp_path / "root"
    subprocess.check_call(["git", "init", "-q", str(root)])
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@test"]
    (root / name).write_text("committed")
    subprocess.check_call([*git, "add", "."])
    subprocess.check_call([*git, "commit", "-q", "-m", "init"])
    (root / name).write_text("modified")
    snapshot = tmp_path / "snapshot"
    with helpers.RsyncSnapshot(snapshot, root_dir=root, with_submodules=with_submodules):
        assert (snapshot / name).read_text() == "modified"


@requires_rsync
def test_job_use_snapshot_cwd(executor, tmp_path: Path) -> None:
    with helpers.RsyncSnapshot(snapshot_dir=tmp_path):
        job = executor.submit(os.getcwd)
    assert Path(job.result()) == tmp_path


@requires_rsync
def test_job_use_snapshot_modules(executor, tmp_path: Path) -> None:
    with helpers.RsyncSnapshot(snapshot_dir=tmp_path):

        def submitit_file() -> Path:
            # pylint: disable=import-outside-toplevel
            import submitit

            return Path(submitit.__file__)

        job = executor.submit(submitit_file)
    assert submitit_file() == Path(__file__).parent / "__init__.py", "outside the job: the installed submitit"
    assert job.result() == tmp_path / "submitit/__init__.py", "in the job: submitit from the snapshot"


class FakeInfoWatcherWithTimer(core.InfoWatcher):
    # pylint: disable=abstract-method
    def __init__(self, delay_s: int = 60, time_change: float = 0.02):
        super().__init__(delay_s)
        self.start_timer = time.time()
        self.time_change = time_change

    def get_state(self, job_id: str, mode: str = "standard") -> str:
        duration = time.time() - self.start_timer
        if duration < self.time_change:
            return "pending"
        elif 2 * self.time_change > duration > self.time_change:
            return "running"
        if job_id == "failed":
            return "failed"
        return "done"


class FakeJobWithTimer(core.Job[core.R]):
    watcher = FakeInfoWatcherWithTimer()


def test_monitor_jobs(tmp_path: Path) -> None:
    job: FakeJobWithTimer[int] = FakeJobWithTimer(job_id="failed", folder=tmp_path)
    job2: FakeJobWithTimer[int] = FakeJobWithTimer(job_id="succeeded", folder=tmp_path)
    jobs = [job, job2]
    helpers.monitor_jobs(jobs, 0.02, test_mode=True)
    assert all(j for j in jobs if j.done())
    assert set(j for j in jobs if j.state.upper() == "FAILED") == {job}


def _get_env() -> dict[str, str]:
    return {x: y for x, y in os.environ.items() if x.startswith(("SLURM_", "SUBMITIT_"))}


def test_clean_env() -> None:
    base = _get_env()
    with utils.environment_variables(SLURM_BLUBLU=12, SUBMITIT_BLUBLU=12, SLURM_CONF="blublu.conf"):
        env = _get_env()
        with helpers.clean_env():
            assert _get_env() == {"SLURM_CONF": "blublu.conf"}
            with helpers.clean_env(extra_names=("SLURM_CONF",)):
                assert not _get_env()
        assert _get_env() == env
    assert _get_env() == base

    with utils.environment_variables(MASTER_PORT=42, BLABLA=314):
        with helpers.clean_env(extra_names=("BLABLA",)):
            assert "MASTER_PORT" not in os.environ
            assert "BLABLA" not in os.environ
