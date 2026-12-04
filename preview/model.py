"""Field-goal make probability with weather: logistic regression fitted by Newton's method (IRLS), with standard errors."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["dist", "dist2", "wind", "wind_x_dist", "cold", "precip", "snow", "altitude", "outdoors"]


def design(fg: pd.DataFrame) -> pd.DataFrame:
    d = (fg.kick_distance - 40) / 10
    out = pd.DataFrame({"dist": d, "dist2": d ** 2,
                        "wind": fg.wind.fillna(fg.wind.median()) / 10,
                        "cold": np.maximum(0, 50 - fg.temp.fillna(60)) / 10,
                        "precip": fg.precip, "snow": fg.snow, "altitude": fg.altitude,
                        "outdoors": (~fg.roof.isin(["dome", "closed"])).astype(int)}, index=fg.index)
    out["wind_x_dist"] = out.wind * out.dist
    return out[FEATURES]


class Logit:
    def fit(self, X: pd.DataFrame, y, l2=1e-3, iters=50):
        A = np.c_[np.ones(len(X)), X.to_numpy(float)]; y = np.asarray(y, float)
        b = np.zeros(A.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-A @ b))
            W = p * (1 - p)
            H = A.T @ (A * W[:, None]) + l2 * np.eye(len(b))
            step = np.linalg.solve(H, A.T @ (y - p) - l2 * b)
            b += step
            if np.abs(step).max() < 1e-10:
                break
        self.coef = pd.Series(b, index=["intercept"] + list(X.columns))
        self.se = pd.Series(np.sqrt(np.diag(np.linalg.inv(H))), index=self.coef.index)
        return self

    def predict(self, X: pd.DataFrame):
        A = np.c_[np.ones(len(X)), X[self.coef.index[1:]].to_numpy(float)]
        return 1 / (1 + np.exp(-A @ self.coef.to_numpy()))


def scenario(model, distance, temp=70.0, wind=0.0, precip=0, snow=0, altitude=0, outdoors=1):
    fg = pd.DataFrame({"kick_distance": np.atleast_1d(distance).astype(float)})
    n = len(fg)
    fg["wind"] = wind; fg["temp"] = temp; fg["precip"] = precip; fg["snow"] = snow; fg["altitude"] = altitude
    fg["roof"] = "outdoors" if outdoors else "dome"
    return model.predict(design(fg))
