"""Review P2-3b: reproducible, noisy demos and actionable Node preflight."""
import numpy as np
import pandas as pd
import pytest


def test_daily_demo_has_seeded_noise_and_stays_deterministic():
    from photontest.data_sources.public_demo import daily_demo
    first = daily_demo('2024-01-02', '2024-12-31')
    second = daily_demo('2024-01-02', '2024-12-31')
    pd.testing.assert_frame_equal(first, second)
    close = first.xs('SPY', level='symbol')['C'].to_numpy()
    step = np.arange(len(close), dtype=float)
    smooth = 80. + 0.08 * step + 2.5 * np.sin(step * 0.08)
    assert np.std(close - smooth) > 0.25
    assert (first['H'] >= first[['O', 'C']].max(axis=1)).all()
    assert (first['L'] <= first[['O', 'C']].min(axis=1)).all()
    assert (first[['O', 'H', 'L', 'C', 'V']] > 0).all().all()


@pytest.mark.parametrize('version,accepted', [('v18.20.8', False), ('v20.18.0', False),
    ('v20.19.0', True), ('v22.11.0', False), ('v22.22.3', True), ('v24.0.0', True)])
def test_node_preflight_gives_actionable_version_error(monkeypatch, version, accepted):
    from scripts import photondesk_dev as launcher
    from types import SimpleNamespace
    monkeypatch.setattr(launcher.shutil, 'which', lambda *_args, **_kwargs: '/fake/node')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *_args, **_kwargs: SimpleNamespace(stdout=version))
    if accepted:
        launcher.validate_node_version({})
    else:
        with pytest.raises(RuntimeError, match=r'Node.js.*20.19.*22.12'):
            launcher.validate_node_version({})


def test_old_node_is_rejected_before_either_dev_process_starts(monkeypatch):
    from scripts import photondesk_dev as launcher
    monkeypatch.setattr(launcher, 'validate_node_version',
        lambda _env: (_ for _ in ()).throw(RuntimeError('Node.js 20.19+ or 22.12+ required')))
    monkeypatch.setattr(launcher, 'start_processes', lambda _specs: pytest.fail('process started'))
    with pytest.raises(SystemExit, match='Node.js'):
        launcher.main([])
