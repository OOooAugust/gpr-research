from sklearn.gaussian_process.kernels import Kernel, Hyperparameter
import numpy as np

class FBMKernel(Kernel):

    def __init__(self, hurst = 0.5, variance = 1.0, hurst_bounds = (0.1, 0.99), variance_bounds = (1e-5, 1e3)):

        self.hurst = hurst
        self.variance = variance
        self.hurst_bounds = hurst_bounds
        self.variance_bounds = variance_bounds


    
    @property
    def hyperparameter_hurst(self):
        return Hyperparameter('hurst', 'numeric', self.hurst_bounds)
    
    @property
    def hyperparameter_variance(self):
        return Hyperparameter('variance', 'numeric', self.variance_bounds)
    
    def __call__(self, X, Y=None, eval_gradient=False):
        """
        Compute fBM covariance matrix.
        
        X: shape (n_samples_X, 1)   — 1D input locations
        Y: shape (n_samples_Y, 1)   — if None, compute K(X, X)
        
        Returns K of shape (n_samples_X, n_samples_Y)
        """
        if eval_gradient:
            raise NotImplementedError("Gradient not implemented")

        X = np.atleast_2d(X)
        s = np.abs(X).ravel()         

        if Y is None:
            t = s                       
        else:
            Y = np.atleast_2d(Y)
            t = np.abs(Y).ravel()       

        H = self.hurst
        s_2H = s[:, None] ** (2 * H)    
        t_2H = t[None, :] ** (2 * H)   
        diff_2H = np.abs(s[:, None] - t[None, :]) ** (2 * H)

        K = 0.5 * self.variance * (s_2H + t_2H - diff_2H)

        if Y is None:
            K = (K + K.T) / 2.0       

        return K
    
    def diag(self, X):
        return np.abs(X).ravel() ** (2 * self.hurst)
    

    def is_stationary(self):
        return False
    
