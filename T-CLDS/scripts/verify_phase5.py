"""CPU graph regression against an archived MR run. No model or checkpoint loading."""
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader import SocialGraphDataset


def describe(x):
    return dict(zip(('min', 'p25', 'median', 'p75', 'p95', 'max', 'mean'),
                    [*np.percentile(x, [0, 25, 50, 75, 95, 100]), float(x.mean())]))


def verify(data, archive, cache):
    def read(name):
        matches = [p for p in archive.namelist() if '/artifacts/' in p and p.endswith('/' + name)]
        if not matches:
            matches = [p for p in archive.namelist() if p.endswith('/' + name)]
        assert len(matches) == 1, matches
        return archive.read(matches[0])

    saved = json.loads(read('config.json'))
    control = json.loads((ROOT / 'configs/fast_tclds_mr.json').read_text())
    assert all(saved[k] == v for k, v in control.items())
    refs = [sp.load_npz(io.BytesIO(read(f'social{i}.npz'))).tocsr() for i in (1, 2)]
    interaction = sp.load_npz(io.BytesIO(read('interaction.npz')))
    x = np.random.default_rng(2020).standard_normal((refs[0].shape[0], 64))
    report = {}
    caches = set()
    local_refs = {}
    for tag in ('disabled', 'beta0', 'sp', 'sr'):
        config = control.copy()
        if tag in ('sp', 'sr'):
            config = json.loads((ROOT / f'configs/fast_tclds_mr_{tag}.json').read_text())
            assert {k: v for k, v in config.items() if not k.startswith('social_')} == control
            assert config['social_weighting'] == {'sp': 'pure', 'sr': 'residual'}[tag]
        if tag == 'beta0':
            config.update(social_weighting='pure', social_beta=0.)
        ds = SocialGraphDataset(data, cache_root=cache, **{
            k: v for k, v in config.items() if k.startswith(('interaction_', 'social_'))})
        assert ds.split_id == saved['split_id'] == '0579c7e2eefb68cc'
        ds.getInteractionGraph()
        ds.getSocialGraph1()
        ds.getSocialGraph2()
        path = ds._cache_dir()
        caches.add(path)
        assert (sp.load_npz(path / 'interaction.npz') != interaction).nnz == 0
        s, q = ds.social_scores()
        edges = ds.friendNet
        assert np.all(ds.social_time_factors == 1)
        assert not edges.duplicated(['user', 'friend']).any()
        assert not (edges.user == edges.friend).any()
        if tag == 'disabled':
            support = ds.UserItemNet.sign().astype(np.float64)
            n = support.getnnz(axis=1)
            binary = np.array([support[u].multiply(support[v]).sum() / np.sqrt(float(n[u])*n[v])
                               if n[u] and n[v] else 0 for u, v in zip(edges.user, edges.friend)])
            report.update(edges=len(s), zero_overlap=int((binary == 0).sum()), similarity=describe(s))
        assert np.array_equal(s == 0, binary == 0)
        assert np.all((s >= .25*binary-1e-12) & (s <= binary+1e-12))
        beta = {'disabled': 0, 'beta0': 0, 'sp': 1, 'sr': .5}[tag]
        np.testing.assert_allclose(q, 1-beta+beta*s, rtol=0, atol=1e-14)
        Q = sp.csr_matrix((q, (edges.user, edges.friend)), shape=refs[0].shape)
        row = report[tag] = {'multiplier': describe(q)}
        for stage, ref in enumerate(refs, 1):
            actual = sp.load_npz(path / f'social{stage}.npz').tocsr()
            if tag == 'disabled':
                local_refs[stage] = actual
            identity = sp.eye(ref.shape[0], format='csr') if stage == 1 else sp.csr_matrix(ref.shape)
            local_expected = (local_refs[stage] - identity).multiply(Q) + identity
            assert (actual != local_expected).nnz == 0
            if not beta:
                assert (actual != local_refs[stage]).nnz == 0
            expected = (ref - identity).multiply(Q) + identity
            actual_c = actual.copy()
            actual_c.eliminate_zeros()
            actual_c.sort_indices()
            exp_c = expected.copy()
            exp_c.eliminate_zeros()
            exp_c.sort_indices()
            assert np.array_equal(actual_c.indptr, exp_c.indptr)
            assert np.array_equal(actual_c.indices, exp_c.indices)
            np.testing.assert_allclose(actual_c.data, exp_c.data, rtol=1e-6, atol=0)
            abs_err = np.abs(actual_c.data - exp_c.data)
            rel_err = np.divide(abs_err, np.abs(exp_c.data),
                                out=np.zeros_like(abs_err, dtype=np.float64),
                                where=exp_c.data != 0)
            assert np.array_equal(actual.diagonal(), ref.diagonal())
            if not beta:
                ref_c = ref.copy()
                ref_c.eliminate_zeros()
                ref_c.sort_indices()
                assert np.array_equal(actual_c.indptr, ref_c.indptr)
                assert np.array_equal(actual_c.indices, ref_c.indices)
                np.testing.assert_allclose(actual_c.data, ref_c.data, rtol=1e-6, atol=0)
            norm = np.linalg.norm
            row[str(stage)] = dict(nnz=actual.count_nonzero(), magnitude=norm(actual@x),
                                   ratio=norm(actual@x)/norm(ref@x),
                                   offdiag_ratio=norm((actual-identity)@x)/norm((ref-identity)@x),
                                   max_abs_err_vs_archive=float(abs_err.max()) if abs_err.size else 0.0,
                                   max_rel_err_vs_archive=float(rel_err.max()) if rel_err.size else 0.0)
    assert len(caches) == 4
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as cache, zipfile.ZipFile(sys.argv[2]) as archive:
        verify(Path(sys.argv[1]), archive, Path(cache))
