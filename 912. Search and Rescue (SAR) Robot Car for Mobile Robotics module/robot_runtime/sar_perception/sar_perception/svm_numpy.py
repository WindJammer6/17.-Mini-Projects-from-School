"""SVC (scikit-learn / libsvm, one-vs-one, kernel linear or rbf) inference in plain numpy.

The team's classifier is sklearn.svm.SVC(kernel=..., probability=True, class_weight='balanced'):
v1 (Nov) used kernel='linear', v2 (Dec 3, phone + ZED arena) uses kernel='rbf', C=10, gamma='scale'.
It was pickled with scikit-learn 1.9.1 / numpy 2.x, which cannot be loaded on the Jetson (Python 3.8).
tools/convert_svm.py turns the pickle into an .npz; this module reproduces predict() and
predict_proba() exactly (libsvm's pairwise Platt sigmoids + Wu-Lin-Weng pairwise coupling).
"""
import numpy as np


class LinearSVC_OvO(object):
    """Name kept for compatibility: handles kernel 'linear' and 'rbf' (read from the .npz)."""
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=False)
        self.kernel = str(d['kernel']) if 'kernel' in d.files else 'linear'
        self.gamma = float(d['gamma']) if 'gamma' in d.files else 0.0
        if self.kernel not in ('linear', 'rbf'):
            raise ValueError('unsupported SVM kernel %r' % self.kernel)
        self.classes = [str(c) for c in d['class_names']]
        sv = d['support_vectors'].astype(np.float64)        # (n_sv, n_features)
        dual = d['dual_coef'].astype(np.float64)            # (n_class-1, n_sv)
        n_support = d['n_support'].astype(np.int64)         # (n_class,)
        self.intercept = d['intercept'].astype(np.float64)  # (n_pairs,)  = -rho
        self.probA = d['probA'].astype(np.float64)          # (n_pairs,)
        self.probB = d['probB'].astype(np.float64)
        self.n_features = sv.shape[1]
        k = len(n_support)
        self.k = k
        start = np.concatenate([[0], np.cumsum(n_support)])
        self.sv, self.dual, self.start = sv, dual, start
        if self.kernel == 'rbf':
            self.sv_sq = np.einsum('ij,ij->i', sv, sv)
            self.pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
            return
        # For a linear kernel each pairwise decision function collapses to w_p . x + b_p
        W, pairs = [], []
        for i in range(k):
            for j in range(i + 1, k):
                si, ei = start[i], start[i + 1]
                sj, ej = start[j], start[j + 1]
                w = dual[j - 1, si:ei] @ sv[si:ei] + dual[i, sj:ej] @ sv[sj:ej]
                W.append(w)
                pairs.append((i, j))
        self.W = np.stack(W)            # (n_pairs, n_features)
        self.pairs = pairs

    def decision_pairs(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.kernel == 'linear':
            return X @ self.W.T + self.intercept
        # rbf: K(x, sv) = exp(-gamma * |x - sv|^2); pairwise sums exactly as libsvm svm_predict_values
        d2 = np.einsum('ij,ij->i', X, X)[:, None] + self.sv_sq[None, :] - 2.0 * (X @ self.sv.T)
        Kx = np.exp(-self.gamma * np.maximum(d2, 0.0))            # (n, n_sv)
        st, dual = self.start, self.dual
        out = np.empty((X.shape[0], len(self.pairs)))
        for p, (i, j) in enumerate(self.pairs):
            si, ei, sj, ej = st[i], st[i + 1], st[j], st[j + 1]
            out[:, p] = Kx[:, si:ei] @ dual[j - 1, si:ei] + Kx[:, sj:ej] @ dual[i, sj:ej] + self.intercept[p]
        return out   # (n, n_pairs), libsvm order (0,1),(0,2)..(k-2,k-1)

    def predict_index(self, X):
        """sklearn SVC.predict: one-vs-one voting, ties -> lowest class index."""
        dec = self.decision_pairs(X)
        votes = np.zeros((dec.shape[0], self.k), dtype=np.int64)
        for p, (i, j) in enumerate(self.pairs):
            win_i = dec[:, p] > 0
            votes[win_i, i] += 1
            votes[~win_i, j] += 1
        return np.argmax(votes, axis=1)

    def predict(self, X):
        return [self.classes[i] for i in self.predict_index(X)]

    def predict_proba(self, X):
        dec = self.decision_pairs(X)
        out = np.zeros((dec.shape[0], self.k))
        min_prob = 1e-7
        for n in range(dec.shape[0]):
            r = np.zeros((self.k, self.k))
            for p, (i, j) in enumerate(self.pairs):
                fApB = dec[n, p] * self.probA[p] + self.probB[p]
                if fApB >= 0:
                    s = np.exp(-fApB) / (1.0 + np.exp(-fApB))
                else:
                    s = 1.0 / (1.0 + np.exp(fApB))
                s = min(max(s, min_prob), 1 - min_prob)
                r[i, j] = s
                r[j, i] = 1 - s
            out[n] = _multiclass_probability(self.k, r)
        return out


def _multiclass_probability(k, r):
    """libsvm multiclass_probability (pairwise coupling, Wu, Lin & Weng 2004)."""
    p = np.full(k, 1.0 / k)
    Q = np.zeros((k, k))
    for t in range(k):
        for j in range(t):
            Q[t, t] += r[j, t] * r[j, t]
            Q[t, j] = Q[j, t]
        for j in range(t + 1, k):
            Q[t, t] += r[j, t] * r[j, t]
            Q[t, j] = -r[j, t] * r[t, j]
    eps = 0.005 / k
    for _ in range(max(100, k)):
        Qp = Q @ p
        pQp = float(p @ Qp)
        if np.max(np.abs(Qp - pQp)) < eps:
            break
        for t in range(k):
            diff = (-Qp[t] + pQp) / Q[t, t]
            p[t] += diff
            pQp = (pQp + diff * (diff * Q[t, t] + 2 * Qp[t])) / (1 + diff) / (1 + diff)
            Qp = (Qp + diff * Q[t]) / (1 + diff)
            p /= (1 + diff)
    return p
