"""
ASTRA-Q Universal Nonlinear Scaling Model

This module implements the universal scaling law analysis
that can measure (not assume) the scaling exponent for any dynamical system.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path
import json


@dataclass
class ScalingLawFit:
    """Results from scaling law fitting"""
    exponent: float
    amplitude: float
    exponent_error: float
    amplitude_error: float
    r_squared: float
    residuals: np.ndarray = field(default_factory=lambda: np.array([]))
    confidence_interval: Optional[Tuple[float, float]] = None


@dataclass
class UniversalScalingMetrics:
    """Universal scaling metrics"""
    kernel: float
    kernel_error: float
    linearity_test: float  # c1 coefficient
    quadratic_dominance: float  # c2/c1 ratio
    perturbative_regime: Tuple[float, float]  # (epsilon_min, epsilon_max)
    breakdown_epsilon: float


class UniversalNonlinearScaling:
    """
    Universal nonlinear scaling law model.
    
    This model does NOT assume the exponent is 2 - it MEASURES it.
    This makes ASTRA-Q a general dynamic response analyzer.
    """
    
    def __init__(self, order: int = 2):
        """
        Initialize the scaling law model.
        
        Parameters:
        -----------
        order : int
            Expected order for initial guess (default 2 for quadratic)
        """
        self.order = order
        self.fit_result: Optional[ScalingLawFit] = None
        self.metrics: Optional[UniversalScalingMetrics] = None
        
    def power_law(self, epsilon: np.ndarray, p: float, K: float) -> np.ndarray:
        """
        Power law model: I = K * |ε|^p
        
        Parameters:
        -----------
        epsilon : array
            Perturbation amplitudes
        p : float
            Scaling exponent
        K : float
            Amplitude constant (kernel)
            
        Returns:
        --------
        array : Predicted observable values
        """
        return K * np.abs(epsilon) ** p
    
    def kernel(self, I: float, epsilon: float, order: Optional[int] = None) -> float:
        """
        Compute the universal kernel K for given order.
        
        Parameters:
        -----------
        I : float
            Observable value
        epsilon : float
            Perturbation amplitude
        order : int, optional
            Order to use (defaults to self.order)
            
        Returns:
        --------
        float : Kernel K = I/|ε|^order
        """
        if order is None:
            order = self.order
            
        if abs(epsilon) < 1e-15:
            raise ValueError("epsilon too small for kernel computation")
        
        return I / (np.abs(epsilon) ** order)
    
    def fit(self, epsilons: List[float], I: List[float]) -> ScalingLawFit:
        """
        Fit the scaling law to data.
        
        Parameters:
        -----------
        epsilons : list
            Perturbation amplitudes
        I : list
            Observable values
            
        Returns:
        --------
        ScalingLawFit : Fitting results
        """
        epsilons = np.asarray(epsilons)
        I = np.asarray(I)
        
        # Filter valid data
        mask = (
            np.isfinite(I) & 
            (I > 0) & 
            (np.abs(epsilons) > 0)
        )
        
        if not np.any(mask):
            raise ValueError("No valid data points for fitting")
        
        x = np.log(np.abs(epsilons[mask]))
        y = np.log(I[mask])
        
        # Linear fit in log-log space: log(I) = log(K) + p * log(ε)
        coeffs, cov_matrix = np.polyfit(x, y, 1, cov=True)
        
        p_fit = coeffs[0]
        logK_fit = coeffs[1]
        K_fit = np.exp(logK_fit)
        
        # Compute errors
        p_error = np.sqrt(cov_matrix[0, 0])
        logK_error = np.sqrt(cov_matrix[1, 1])
        K_error = K_fit * logK_error  # Error propagation
        
        # Compute R²
        I_pred = self.power_law(epsilons[mask], p_fit, K_fit)
        ss_res = np.sum((I[mask] - I_pred) ** 2)
        ss_tot = np.sum((I[mask] - np.mean(I[mask])) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Residuals
        residuals = I[mask] - I_pred
        
        # Confidence interval for exponent (approximate)
        confidence_interval = (p_fit - 2*p_error, p_fit + 2*p_error)
        
        self.fit_result = ScalingLawFit(
            exponent=p_fit,
            amplitude=K_fit,
            exponent_error=p_error,
            amplitude_error=K_error,
            r_squared=r_squared,
            residuals=residuals,
            confidence_interval=confidence_interval
        )
        
        return self.fit_result
    
    def predict(self, epsilon: float, fit_result: Optional[ScalingLawFit] = None) -> float:
        """
        Predict observable for given epsilon using fitted law.
        
        Parameters:
        -----------
        epsilon : float
            Perturbation amplitude
        fit_result : ScalingLawFit, optional
            Fitting results (uses self.fit_result if None)
            
        Returns:
        --------
        float : Predicted observable
        """
        if fit_result is None:
            fit_result = self.fit_result
            
        if fit_result is None:
            raise ValueError("No fit result available. Run fit() first.")
        
        return self.power_law(np.array([epsilon]), fit_result.exponent, fit_result.amplitude)[0]
    
    def compute_metrics(self, epsilons: List[float], I: List[float]) -> UniversalScalingMetrics:
        """
        Compute universal scaling metrics.
        
        Parameters:
        -----------
        epsilons : list
            Perturbation amplitudes
        I : list
            Observable values
            
        Returns:
        --------
        UniversalScalingMetrics : Scaling metrics
        """
        # First fit the scaling law
        fit_result = self.fit(epsilons, I)
        
        # Compute kernel values
        epsilons = np.asarray(epsilons)
        I = np.asarray(I)
        K_values = I / (np.abs(epsilons) ** fit_result.exponent)
        
        # Fit polynomial expansion to get linear vs quadratic contributions
        try:
            def poly_model(eps, c0, c1, c2):
                return c0 + c1*eps + c2*eps**2
            
            mask = np.abs(epsilons) > 0
            poly_coeffs, _ = curve_fit(poly_model, epsilons[mask], I[mask])
            c1 = poly_coeffs[1]
            c2 = poly_coeffs[2]
            
            linearity_test = abs(c1)
            quadratic_dominance = abs(c2) / (abs(c1) + 1e-10)
        except:
            linearity_test = 0.0
            quadratic_dominance = np.inf
        
        # Determine perturbative regime (where higher-order terms are small)
        # Find where residuals become significant
        residuals_norm = np.abs(fit_result.residuals) / (np.mean(I) + 1e-10)
        breakdown_idx = np.where(residuals_norm > 0.1)[0]
        if len(breakdown_idx) > 0:
            breakdown_epsilon = epsilons[mask][breakdown_idx[0]]
        else:
            breakdown_epsilon = epsilons[mask][-1]
        
        self.metrics = UniversalScalingMetrics(
            kernel=np.mean(K_values),
            kernel_error=np.std(K_values),
            linearity_test=linearity_test,
            quadratic_dominance=quadratic_dominance,
            perturbative_regime=(epsilons[mask][0], breakdown_epsilon),
            breakdown_epsilon=breakdown_epsilon
        )
        
        return self.metrics
    
    def test_hypothesis(self, theoretical_exponent: float = 2.0, 
                      significance_level: float = 0.05) -> Dict:
        """
        Test if the fitted exponent matches a theoretical hypothesis.
        
        Parameters:
        -----------
        theoretical_exponent : float
            Theoretical exponent to test (default 2.0)
        significance_level : float
            Significance level for hypothesis test
            
        Returns:
        --------
        dict : Hypothesis test results
        """
        if self.fit_result is None:
            raise ValueError("No fit result available. Run fit() first.")
        
        p_fit = self.fit_result.exponent
        p_error = self.fit_result.exponent_error
        
        # Z-score
        z_score = (p_fit - theoretical_exponent) / p_error
        
        # P-value (two-tailed, assuming normal distribution)
        from scipy.stats import norm
        p_value = 2 * (1 - norm.cdf(abs(z_score)))
        
        # Hypothesis test
        hypothesis_supported = p_value > significance_level
        
        return {
            'theoretical_exponent': theoretical_exponent,
            'fitted_exponent': p_fit,
            'exponent_error': p_error,
            'z_score': z_score,
            'p_value': p_value,
            'significance_level': significance_level,
            'hypothesis_supported': hypothesis_supported,
            'conclusion': 'SUPPORTED' if hypothesis_supported else 'REJECTED'
        }
    
    def classify_response(self, tolerance: float = 0.1) -> str:
        """
        Classify the response type based on fitted exponent.
        
        Parameters:
        -----------
        tolerance : float
            Tolerance for classification
            
        Returns:
        --------
        str : Response classification
        """
        if self.fit_result is None:
            raise ValueError("No fit result available. Run fit() first.")
        
        p = self.fit_result.exponent
        
        if abs(p - 1.0) < tolerance:
            return "LINEAR"
        elif abs(p - 2.0) < tolerance:
            return "QUADRATIC"
        elif abs(p - 3.0) < tolerance:
            return "CUBIC"
        elif abs(p - 4.0) < tolerance:
            return "QUARTIC"
        else:
            return f"NON-STANDARD (p={p:.3f})"
    
    def export_fit(self, output_path: Path) -> None:
        """
        Export fitting results to file.
        
        Parameters:
        -----------
        output_path : Path
            Path to save results
        """
        if self.fit_result is None:
            raise ValueError("No fit result available. Run fit() first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        results = {
            'exponent': float(self.fit_result.exponent),
            'amplitude': float(self.fit_result.amplitude),
            'exponent_error': float(self.fit_result.exponent_error),
            'amplitude_error': float(self.fit_result.amplitude_error),
            'r_squared': float(self.fit_result.r_squared),
            'confidence_interval': [
                float(self.fit_result.confidence_interval[0]),
                float(self.fit_result.confidence_interval[1])
            ],
            'classification': self.classify_response()
        }
        
        if self.metrics is not None:
            results['metrics'] = {
                'kernel': float(self.metrics.kernel),
                'kernel_error': float(self.metrics.kernel_error),
                'linearity_test': float(self.metrics.linearity_test),
                'quadratic_dominance': float(self.metrics.quadratic_dominance),
                'perturbative_regime': [
                    float(self.metrics.perturbative_regime[0]),
                    float(self.metrics.perturbative_regime[1])
                ],
                'breakdown_epsilon': float(self.metrics.breakdown_epsilon)
            }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)