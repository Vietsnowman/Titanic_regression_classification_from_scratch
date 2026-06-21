import numpy as np


def add_bias(X: np.ndarray) -> np.ndarray:
    """Thêm cột bias = 1 vào ma trận đặc trưng."""
    return np.c_[np.ones((X.shape[0], 1)), X]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid ổn định số học, tránh overflow khi z quá lớn/quá nhỏ."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


class StandardScalerScratch:
    """Chuẩn hoá z-score tự viết: X_scaled = (X - mean) / std."""

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class LinearRegressionScratch:
    """
    Linear Regression / Ridge Regression from scratch.

    Hàm mất mát:
        MSE + alpha * ||w||^2

    alpha = 0 tương đương Linear Regression thường.
    alpha > 0 là Ridge, giúp giảm overfit khi có nhiều feature one-hot.
    """

    def __init__(self, alpha: float = 0.0):
        self.alpha = float(alpha)

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xb = add_bias(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)

        n_features = Xb.shape[1]
        reg = self.alpha * np.eye(n_features)
        reg[0, 0] = 0.0  # không regularize bias

        a = Xb.T @ Xb + reg
        b = Xb.T @ y

        try:
            self.weights_ = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            self.weights_ = np.linalg.pinv(a) @ b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return add_bias(np.asarray(X, dtype=float)) @ self.weights_


class LogisticRegressionScratch:
    """
    Logistic Regression from scratch, tối ưu bằng Newton/IRLS.

    So với gradient descent thuần, Newton/IRLS thường hội tụ nhanh và ổn định hơn
    trên dữ liệu nhỏ nhưng nhiều đặc trưng one-hot như Titanic.

    Hàm mất mát:
        Binary cross entropy + 0.5 * alpha * ||w||^2
    """

    def __init__(self, alpha: float = 1.0, max_iter: int = 50, tol: float = 1e-8):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _loss(self, Xb: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        p = np.clip(sigmoid(Xb @ w), 1e-15, 1.0 - 1e-15)
        data_loss = -np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg_loss = 0.5 * self.alpha * np.sum(w[1:] ** 2)
        return float(data_loss + reg_loss)

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xb = add_bias(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)

        n_features = Xb.shape[1]
        w = np.zeros(n_features, dtype=float)

        reg = np.eye(n_features)
        reg[0, 0] = 0.0  # không regularize bias

        last_loss = np.inf

        for iteration in range(1, self.max_iter + 1):
            z = Xb @ w
            p = sigmoid(z)

            gradient = Xb.T @ (p - y) + self.alpha * (reg @ w)

            r = np.clip(p * (1.0 - p), 1e-8, None)
            hessian = (Xb.T * r) @ Xb + self.alpha * reg

            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.pinv(hessian) @ gradient

            # Backtracking line search giúp tránh bước Newton quá lớn.
            current_loss = self._loss(Xb, y, w)
            step_size = 1.0
            while step_size > 1e-4:
                candidate = w - step_size * step
                candidate_loss = self._loss(Xb, y, candidate)
                if candidate_loss <= current_loss:
                    break
                step_size *= 0.5

            w = w - step_size * step
            new_loss = self._loss(Xb, y, w)

            if abs(last_loss - new_loss) < self.tol:
                break
            last_loss = new_loss

        self.weights_ = w
        self.n_iter_ = iteration
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(add_bias(np.asarray(X, dtype=float)) @ self.weights_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)
