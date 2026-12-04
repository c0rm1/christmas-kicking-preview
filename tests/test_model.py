import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from preview.model import Logit


def test_irls_matches_sklearn():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    y = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 1.2 * X.a - 0.7 * X.b)))).astype(int)
    m = Logit().fit(X, y, l2=0)
    sk = LogisticRegression(C=1e9).fit(X, y)
    assert np.allclose(m.coef.iloc[1:], sk.coef_[0], atol=1e-4) and abs(m.coef.iloc[0] - sk.intercept_[0]) < 1e-4
    assert (m.se > 0).all()
