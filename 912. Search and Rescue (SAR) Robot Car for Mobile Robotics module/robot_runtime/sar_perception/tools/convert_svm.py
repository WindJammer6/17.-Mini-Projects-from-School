#!/usr/bin/env python3
"""Convert the team's svm_final.pkl (sklearn SVC) to a version-independent .npz.

  python tools/convert_svm.py svm_final.pkl models/svm_final.npz [--verify]

The pickle is opened with a restricted unpickler that only allows numpy arrays and the
sklearn SVC class, so a tampered file cannot run arbitrary code. scikit-learn itself is NOT
needed (a stand-in class captures the SVC's state); --verify additionally compares against
real scikit-learn if it is installed.
"""
import argparse
import os
import pickle
import sys

import numpy as np

ALLOWED = {
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('numpy._core.multiarray', '_reconstruct'), ('numpy.core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', 'scalar'), ('numpy.core.multiarray', 'scalar'),
    ('sklearn.svm._classes', 'SVC'),
    ('sklearn.svm', 'SVC'),          # v2 pickle (made with the team laptop's numpy sklearn stand-in)
}


class _SVCState(object):
    """Stand-in for sklearn.svm.SVC: just keeps the pickled attributes."""
    def __setstate__(self, state):
        self.__dict__.update(state)


class SafeUnpickler(pickle.Unpickler):
    def __init__(self, f, use_sklearn=False):
        super().__init__(f)
        self.use_sklearn = use_sklearn

    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError('blocked global %s.%s' % (module, name))
        if module.startswith('sklearn'):
            if self.use_sklearn:
                from sklearn.svm import SVC
                return SVC
            return _SVCState
        if module.startswith('numpy._core') and not hasattr(np, '_core'):
            module = module.replace('numpy._core', 'numpy.core')   # numpy 1.x
        mod = __import__(module, fromlist=[name])
        return getattr(mod, name)


def load(path, use_sklearn=False):
    with open(path, 'rb') as f:
        return SafeUnpickler(f, use_sklearn).load()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pkl')
    ap.add_argument('out')
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()

    obj = load(a.pkl)
    svm = obj['svm'] if isinstance(obj, dict) else obj
    meta = obj if isinstance(obj, dict) else {}
    s = svm.__dict__
    if s.get('kernel') not in ('linear', 'rbf'):
        sys.exit('only kernel=linear or rbf is supported, got %r' % s.get('kernel'))
    gamma = s.get('_gamma', s.get('gamma'))
    if s.get('kernel') == 'rbf' and not isinstance(gamma, (float, int, np.floating)):
        sys.exit('rbf SVM without a numeric _gamma: %r' % (gamma,))
    class_names = meta.get('classes') or [str(c) for c in s['classes_']]
    # classes_ holds the label values the SVM was fitted on; map them to names
    labels = np.asarray(s['classes_'])
    if labels.dtype.kind in 'iu' and len(class_names) > int(labels.max()):
        names = [class_names[int(v)] for v in labels]
    else:
        names = [str(v) for v in labels]
    np.savez(a.out,
             class_names=np.array(names),
             support_vectors=s['support_vectors_'],
             dual_coef=s['_dual_coef_'],
             n_support=s['_n_support'],
             intercept=s['_intercept_'],
             probA=s['_probA'],
             probB=s['_probB'],
             kernel=np.array(str(s.get('kernel'))),
             gamma=np.array(float(gamma) if s.get('kernel') == 'rbf' else 0.0),
             model_id=np.array(str(meta.get('model_id', 'facebook/dinov2-small'))))
    print('classes (SVM order):', names)
    print('kernel:', s.get('kernel'), 'gamma:', gamma)
    print('features:', s['support_vectors_'].shape[1], 'support vectors:', s['support_vectors_'].shape[0])
    print('other keys in the pickle:', [k for k in meta if k not in ('svm',)])
    print('wrote', a.out)

    if a.verify:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
        from sar_perception.svm_numpy import LinearSVC_OvO
        ours = LinearSVC_OvO(a.out)
        sk = load(a.pkl, use_sklearn=True)
        sk = sk['svm'] if isinstance(sk, dict) else sk
        rng = np.random.default_rng(0)
        # random unit vectors plus the support vectors themselves (realistic inputs)
        X = rng.normal(size=(300, ours.n_features))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        X = np.vstack([X, s['support_vectors_']])
        p1, p2 = ours.predict_proba(X), sk.predict_proba(X)
        c1, c2 = ours.predict_index(X), np.searchsorted(sk.classes_, sk.predict(X))
        print('verify: max |proba diff| = %.2e, predict agreement = %.1f%% on %d inputs' % (
            np.abs(p1 - p2).max(), 100.0 * np.mean(c1 == c2), len(X)))


if __name__ == '__main__':
    main()
