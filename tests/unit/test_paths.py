"""data/paths: results root, run ids, latest resolution, the model-identification layout, metadata."""

import json
import os
from datetime import datetime

import pytest
from sound_categorisation.data import paths
from sound_categorisation.data.paths import (
    REPORTS,
    build_metadata,
    latest_run,
    mark_latest,
    model_id_dir,
    new_run_id,
    read_split,
    record_split,
    resolve_run,
    results_root,
    run_dir,
    start_run,
)


def test_results_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_RESULTS_ROOT', str(tmp_path))
    assert results_root() == tmp_path
    monkeypatch.delenv('SC_RESULTS_ROOT')
    assert results_root().name == 'results'           # <repo>/results locally, <data root>/results on the cluster


def test_snapshot_dir_follows_the_data_root(tmp_path, monkeypatch):
    """The snapshot lives under data_root(): SC_DATA_ROOT wins on any machine (it used to be ignored on Linux)."""
    from sound_categorisation.data.snapshot import default_output_path, snapshot_dir
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path))
    assert snapshot_dir() == tmp_path / 'behaviour' / 'snapshots'
    assert default_output_path() == tmp_path / 'behaviour' / 'snapshots' / 'sound_cat_store'
    monkeypatch.delenv('SC_DATA_ROOT')
    monkeypatch.setattr(paths, '_on_cluster', lambda: False)        # a non-cluster machine, whatever its OS
    assert snapshot_dir() == paths.REPO_ROOT.parent.parent / 'data' / 'behaviour' / 'snapshots'


def test_cluster_paths_hang_off_behav_data_dir(tmp_path, monkeypatch):
    """On the cluster, BEHAV_DATA_DIR is the one setting: data under <it>/Processed, results under .../results."""
    monkeypatch.delenv('SC_DATA_ROOT', raising=False)
    monkeypatch.delenv('SC_RESULTS_ROOT', raising=False)
    monkeypatch.setattr(paths, '_on_cluster', lambda: True)
    monkeypatch.setenv('BEHAV_DATA_DIR', str(tmp_path))
    assert paths.data_root() == tmp_path / 'Processed'
    assert results_root() == tmp_path / 'Processed' / 'results'


def test_the_cluster_is_where_ceph_is_mounted(tmp_path, monkeypatch):
    """Not the host name, which counted any machine with 'enc' in its name (Lawrence, Spencer) as the cluster."""
    monkeypatch.delenv('SC_ON_CLUSTER', raising=False)
    monkeypatch.setattr(paths.socket, 'gethostname', lambda: 'Lawrences-MacBook-Pro')
    monkeypatch.setattr(paths, '_CLUSTER_MOUNT', tmp_path / 'ceph')
    assert not paths._on_cluster()
    (tmp_path / 'ceph').mkdir()
    assert paths._on_cluster()
    monkeypatch.setenv('SC_ON_CLUSTER', '0')
    assert not paths._on_cluster()
    monkeypatch.setattr(paths, '_CLUSTER_MOUNT', tmp_path / 'nowhere')
    monkeypatch.setenv('SC_ON_CLUSTER', '1')
    assert paths._on_cluster()


def test_cluster_stops_without_behav_data_dir(monkeypatch):
    """No fallback to someone else's folder: an unset BEHAV_DATA_DIR stops with a message."""
    monkeypatch.delenv('SC_DATA_ROOT', raising=False)
    monkeypatch.setattr(paths, '_on_cluster', lambda: True)
    monkeypatch.delenv('BEHAV_DATA_DIR', raising=False)
    with pytest.raises(RuntimeError, match='BEHAV_DATA_DIR is not set'):
        paths.data_root()


def test_run_id_shape():
    now = datetime(2026, 10, 1, 14, 32)
    rid = new_run_id(now=now)
    sha = rid.split('_')[2]
    assert rid.startswith('2026-10-01_1432_') and (len(sha) == 7 or sha == 'nogit')   # 'nogit' from a tarball
    assert new_run_id(fast=True, now=now).endswith('_fast')
    assert new_run_id(label='hard a / b', now=now).endswith('_hard-a-b')
    assert new_run_id(now=now) != new_run_id(now=datetime(2026, 10, 1, 14, 33))   # same day, same sha: distinct


def test_unknown_report_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_dir('nonsense', 'c', 'r', root=tmp_path)
    assert set(REPORTS) >= {'opto_contrasts', 'switch_adaptation', 'model_identification'}


def test_start_run_creates_logs_and_latest(tmp_path):
    run = start_run('opto_contrasts', 'coh', root=tmp_path)
    assert (run / 'logs').is_dir()
    parent = run.parent
    assert (parent / 'latest.txt').read_text().strip() == run.name
    assert latest_run('opto_contrasts', 'coh', root=tmp_path) == run
    assert resolve_run('opto_contrasts', 'coh', 'latest', root=tmp_path) == run
    assert resolve_run('opto_contrasts', 'coh', run.name, root=tmp_path) == run
    assert resolve_run('opto_contrasts', 'coh', str(run), root=tmp_path) == run


def test_start_run_records_the_environment_once(tmp_path, named_run):
    """A new run lists every installed package with its version; reopening the run keeps the first list."""
    import numpy

    run = named_run('opto_contrasts', 'coh', '2026-01-01_0000000', root=tmp_path)
    lines = (run / 'environment.txt').read_text().splitlines()
    assert lines[0].startswith('# python ') and f'numpy=={numpy.__version__}' in lines
    packages = [line for line in lines if not line.startswith('#')]
    assert all('==' in line for line in packages)
    names = [line.split('==')[0].lower() for line in packages]
    assert names == sorted(names)
    (run / 'environment.txt').write_text('as first written\n')
    start_run('opto_contrasts', 'coh', '2026-01-01_0000000', root=tmp_path)
    assert (run / 'environment.txt').read_text() == 'as first written\n'


def test_latest_moves_with_each_start(tmp_path, named_run):
    a = named_run('opto_contrasts', 'coh', '2026-01-01_0000000', root=tmp_path)
    b = named_run('opto_contrasts', 'coh', '2026-01-02_0000000', root=tmp_path)
    assert latest_run('opto_contrasts', 'coh', root=tmp_path) == b
    mark_latest(a)
    assert latest_run('opto_contrasts', 'coh', root=tmp_path) == a


def test_reopening_a_run_leaves_latest_alone(tmp_path, named_run):
    """Only a new run becomes `latest`: a Slurm array task, --gather or a later step that reopens an earlier run
    does not move it."""
    a = named_run('opto_contrasts', 'coh', '2026-01-01_0000000', root=tmp_path)
    b = named_run('opto_contrasts', 'coh', '2026-01-02_0000000', root=tmp_path)
    assert start_run('opto_contrasts', 'coh', a.name, root=tmp_path) == a
    assert latest_run('opto_contrasts', 'coh', root=tmp_path) == b
    assert (b.parent / 'latest.txt').read_text().strip() == b.name


def test_a_run_id_that_is_not_there_makes_no_run(tmp_path, named_run):
    """A mistyped --run-id is refused with the runs that are there; 'latest' reopens the newest run."""
    with pytest.raises(FileNotFoundError, match='no run'):
        start_run('opto_contrasts', 'coh', 'latest', root=tmp_path)                        # none yet
    a = named_run('opto_contrasts', 'coh', '2026-01-01_0000000', root=tmp_path)
    with pytest.raises(FileNotFoundError, match="no run '2026-01-01_000000'.*runs there: .*2026-01-01_0000000"):
        start_run('opto_contrasts', 'coh', '2026-01-01_000000', root=tmp_path)
    assert start_run('opto_contrasts', 'coh', 'latest', root=tmp_path) == a
    assert sorted(p.name for p in a.parent.iterdir()) == ['2026-01-01_0000000', 'latest', 'latest.txt']


def test_latest_falls_back_to_txt_then_newest_dir(tmp_path, named_run):
    a = named_run('switch_adaptation', 'coh', '2026-01-01_0000000', root=tmp_path)
    b = named_run('switch_adaptation', 'coh', '2026-01-03_0000000', root=tmp_path)
    link = a.parent / 'latest'
    if link.is_symlink():
        link.unlink()
    assert latest_run('switch_adaptation', 'coh', root=tmp_path) == b        # latest.txt
    (a.parent / 'latest.txt').unlink()
    assert latest_run('switch_adaptation', 'coh', root=tmp_path) == b        # newest run-id-shaped dir
    (a.parent / 'not_a_run').mkdir()
    assert latest_run('switch_adaptation', 'coh', root=tmp_path) == b
    named_run('switch_adaptation', 'coh', '2026-01-04_0915_0000000', root=tmp_path)   # the timed form sorts after
    (a.parent / 'latest').unlink(missing_ok=True)
    (a.parent / 'latest.txt').unlink()
    assert latest_run('switch_adaptation', 'coh', root=tmp_path).name == '2026-01-04_0915_0000000'


def test_latest_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_run('opto_contrasts', 'nobody', root=tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_run('opto_contrasts', 'nobody', '2026-01-01_0000000', root=tmp_path)


def test_model_id_layout(tmp_path):
    run = start_run('model_identification', 'synthetic_uniform', root=tmp_path)
    gs = model_id_dir(run, 'grid_search', 'update_matrix', 'uniform')
    sbi = model_id_dir(run, 'sbi', 'update_matrix', 'uniform', 'pooled')
    assert gs == run / 'grid_search' / 'update_matrix' / 'uniform'
    assert sbi == run / 'sbi' / 'update_matrix' / 'uniform' / 'pooled'
    assert sbi.parent.parent == run / 'sbi' / 'update_matrix'      # same run, same fit-target level as gs


def test_build_metadata_is_json_and_stamped():
    m = build_metadata('x', {'a': 1}, run_id='2026-01-01_0000000')
    s = json.dumps(m, default=str)
    assert '2026-01-01_0000000' in s
    assert {'argv', 'run_id', 'git_sha', 'git_dirty', 'settings', 'versions', 'timestamp_utc'} <= set(m)
    assert isinstance(m['git_dirty'], bool)
    assert m['versions']['sound_categorisation'] != 'not installed'
    assert all(type(v) is str for v in m['versions'].values())     # torch's own version type needs torch to unpickle


def test_data_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path))
    assert paths.data_root() == tmp_path
    assert paths.cohort_path('c') == tmp_path / 'synthetic_cohorts' / 'c.pkl'
    assert os.path.commonpath([paths.snpe_networks_dir(), tmp_path]) == str(tmp_path)


def test_normalise_site_reads_old_and_new_tables():
    import numpy as np
    import pandas as pd
    from sound_categorisation.reports.tables import normalise_site
    old = pd.DataFrame({'design': ['ppc', 'alm', 'alm'], 'site': [np.nan, 'uni', 'bi'], 'x': [1, 2, 3]})
    assert normalise_site(old)['site'].tolist() == ['ppc', 'alm_uni', 'alm_bi'] and 'design' not in normalise_site(old)
    mid = pd.DataFrame({'site': [np.nan, '', 'alm_bi', 'ppc']})
    assert normalise_site(mid)['site'].tolist() == ['ppc', 'ppc', 'alm_bi', 'ppc']
    assert normalise_site(pd.DataFrame({'x': [1]}))['site'].tolist() == ['ppc']


def test_a_run_holds_one_split(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    assert read_split(run) is None
    record_split(run, 'last')
    record_split(run, 'last')                                                   # every stage gives the same
    assert read_split(run) == 'last' and not list(run.glob('*.tmp'))
    with pytest.raises(ValueError, match="holds the 'last' split"):
        record_split(run, 'session')
    old = tmp_path / 'old'
    (old / 'grid_search').mkdir(parents=True)                                   # a run from before the record
    assert read_split(old) == 'session'
    with pytest.raises(ValueError, match="holds the 'session' split"):
        record_split(old, 'last')
