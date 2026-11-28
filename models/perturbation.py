"""
ASTRA-Q Perturbation Model

This module implements frequency models for perturbation analysis.
ASTRA-Q remains agnostic about which frequency model is "correct" -
it can test multiple hypotheses.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Callable, Optional
from enum import Enum


class FrequencyModelType(Enum):
    """Types of frequency models"""
    GOLDEN_RATIO = "golden_ratio"
    RANDOM = "random"
    USER_DEFINED = "user_defined"
    EMPIRICAL = "empirical"
    HARMONIC = "harmonic"
    FIBONACCI = "fibonacci"


@dataclass
class FrequencyModel:
    """Frequency model configuration"""
    name: str
    model_type: FrequencyModelType
    omega: float
    description: str = ""
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class FrequencyModelFactory:
    """
    Factory for creating frequency models.
    
    This keeps ASTRA-Q agnostic about which frequency model is "correct".
    """
    
    @staticmethod
    def golden_ratio() -> FrequencyModel:
        """Create golden-ratio frequency model"""
        phi = (1 + np.sqrt(5)) / 2
        omega = 2 * np.pi / np.log(phi)
        
        return FrequencyModel(
            name="Golden Ratio",
            model_type=FrequencyModelType.GOLDEN_RATIO,
            omega=omega,
            description="ω = 2π/ln(φ) where φ = (1+√5)/2",
            metadata={
                'phi': float(phi),
                'log_phi': float(np.log(phi)),
                'theoretical_significance': 'Proposed golden-ratio resonance'
            }
        )
    
    @staticmethod
    def random(seed: Optional[int] = None) -> FrequencyModel:
        """Create random frequency model"""
        if seed is not None:
            np.random.seed(seed)
        
        omega = np.random.uniform(0.1, 20.0)
        
        return FrequencyModel(
            name="Random",
            model_type=FrequencyModelType.RANDOM,
            omega=omega,
            description="Random frequency for null hypothesis testing",
            metadata={
                'seed': seed,
                'range': (0.1, 20.0)
            }
        )
    
    @staticmethod
    def user_defined(omega: float, name: str = "Custom") -> FrequencyModel:
        """Create user-defined frequency model"""
        return FrequencyModel(
            name=name,
            model_type=FrequencyModelType.USER_DEFINED,
            omega=omega,
            description=f"User-defined frequency ω = {omega}",
            metadata={
                'user_specified': True
            }
        )
    
    @staticmethod
    def empirical(max_response_frequency: float, data_range: Tuple[float, float]) -> FrequencyModel:
        """Create empirical frequency model from data"""
        return FrequencyModel(
            name="Empirical",
            model_type=FrequencyModelType.EMPIRICAL,
            omega=max_response_frequency,
            description="Frequency corresponding to maximum observed response",
            metadata={
                'data_range': data_range,
                'observed_maximum': True
            }
        )
    
    @staticmethod
    def harmonic(base: float, n: int = 1) -> FrequencyModel:
        """Create harmonic frequency model"""
        omega = base * n
        
        return FrequencyModel(
            name=f"Harmonic n={n}",
            model_type=FrequencyModelType.HARMONIC,
            omega=omega,
            description=f"Harmonic of base frequency: ω = {base} × {n}",
            metadata={
                'base_frequency': base,
                'harmonic_number': n
            }
        )
    
    @staticmethod
    def fibonacci(n: int = 1) -> FrequencyModel:
        """Create Fibonacci-based frequency model"""
        # Fibonacci sequence
        fib = [1, 1]
        for i in range(2, n + 2):
            fib.append(fib[i-1] + fib[i-2])
        
        # Ratio of consecutive Fibonacci numbers approaches φ
        ratio = fib[n+1] / fib[n]
        omega = 2 * np.pi / np.log(ratio)
        
        return FrequencyModel(
            name=f"Fibonacci n={n}",
            model_type=FrequencyModelType.FIBONACCI,
            omega=omega,
            description=f"Frequency based on Fibonacci ratio F_{n+1}/F_n",
            metadata={
                'fibonacci_index': n,
                'fibonacci_ratio': float(ratio),
                'approximates_phi': abs(ratio - ((1 + np.sqrt(5)) / 2)) < 0.01
            }
        )


class PerturbationFunction:
    """
    Perturbation function for system dynamics.
    
    Implements: δ(t) = ε cos(ω t + φ₀)
    """
    
    def __init__(self, epsilon: float, omega: float, phi0: float = 0.0):
        """
        Initialize perturbation function.
        
        Parameters:
        -----------
        epsilon : float
            Perturbation amplitude
        omega : float
            Perturbation frequency
        phi0 : float
            Initial phase
        """
        self.epsilon = epsilon
        self.omega = omega
        self.phi0 = phi0
    
    def __call__(self, t: float) -> float:
        """
        Evaluate perturbation at time t.
        
        Parameters:
        -----------
        t : float
            Time parameter
            
        Returns:
        --------
        float : Perturbation value
        """
        return self.epsilon * np.cos(self.omega * t + self.phi0)
    
    def derivative(self, t: float) -> float:
        """
        Compute time derivative of perturbation.
        
        Parameters:
        -----------
        t : float
            Time parameter
            
        Returns:
        --------
        float : Derivative value
        """
        return -self.epsilon * self.omega * np.sin(self.omega * t + self.phi0)
    
    def integral(self, t_start: float, t_end: float) -> float:
        """
        Compute definite integral of perturbation.
        
        Parameters:
        -----------
        t_start : float
            Start time
        t_end : float
            End time
            
        Returns:
        --------
        float : Integral value
        """
        return (self.epsilon / self.omega) * (
            np.sin(self.omega * t_end + self.phi0) - 
            np.sin(self.omega * t_start + self.phi0)
        )
    
    def frequency_response(self, t: np.ndarray) -> np.ndarray:
        """
        Compute perturbation over time array.
        
        Parameters:
        -----------
        t : array
            Time values
            
        Returns:
        --------
        array : Perturbation values
        """
        return self.epsilon * np.cos(self.omega * t + self.phi0)
    
    def set_parameters(self, epsilon: Optional[float] = None, 
                     omega: Optional[float] = None, 
                     phi0: Optional[float] = None) -> None:
        """
        Update perturbation parameters.
        
        Parameters:
        -----------
        epsilon : float, optional
            New amplitude
        omega : float, optional
            New frequency
        phi0 : float, optional
            New phase
        """
        if epsilon is not None:
            self.epsilon = epsilon
        if omega is not None:
            self.omega = omega
        if phi0 is not None:
            self.phi0 = phi0
    
    def copy(self) -> 'PerturbationFunction':
        """Create a copy of this perturbation function."""
        return PerturbationFunction(self.epsilon, self.omega, self.phi0)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            'epsilon': self.epsilon,
            'omega': self.omega,
            'phi0': self.phi0,
            'period': 2 * np.pi / self.omega if self.omega > 0 else np.inf,
            'frequency_hz': self.omega / (2 * np.pi)
        }


class FrequencyModelComparator:
    """
    Compare different frequency models against empirical data.
    
    This allows ASTRA-Q to test multiple hypotheses without committing
    to any specific frequency selection mechanism.
    """
    
    def __init__(self):
        self.models: Dict[str, FrequencyModel] = {}
        self.comparison_results: Dict = {}
    
    def add_model(self, model: FrequencyModel) -> None:
        """Add a frequency model for comparison."""
        self.models[model.name] = model
    
    def compare(self, empirical_omega: float, empirical_response: float,
               tolerance: float = 0.01) -> Dict:
        """
        Compare all models against empirical data.
        
        Parameters:
        -----------
        empirical_omega : float
            Empirically observed frequency
        empirical_response : float
            Response at empirical frequency
        tolerance : float
            Tolerance for frequency matching
            
        Returns:
        --------
        dict : Comparison results
        """
        results = {}
        
        for name, model in self.models.items():
            omega_diff = abs(model.omega - empirical_omega)
            relative_diff = omega_diff / empirical_omega if empirical_omega > 0 else np.inf
            
            results[name] = {
                'model_omega': model.omega,
                'empirical_omega': empirical_omega,
                'absolute_difference': omega_diff,
                'relative_difference': relative_diff,
                'within_tolerance': relative_diff < tolerance,
                'response_magnitude': empirical_response,
                'model_type': model.model_type.value,
                'description': model.description
            }
        
        self.comparison_results = results
        return results
    
    def find_best_match(self, tolerance: float = 0.01) -> Optional[str]:
        """
        Find the model that best matches empirical data.
        
        Parameters:
        -----------
        tolerance : float
            Tolerance for matching
            
        Returns:
        --------
        str or None : Name of best matching model
        """
        if not self.comparison_results:
            return None
        
        matches = [
            name for name, result in self.comparison_results.items()
            if result['within_tolerance']
        ]
        
        if matches:
            # Return the one with smallest difference
            best = min(matches, 
                     key=lambda n: self.comparison_results[n]['relative_difference'])
            return best
        
        return None
    
    def get_statistical_significance(self, null_models: List[str], 
                                    observed_response: float,
                                    null_mean: float, 
                                    null_std: float) -> Dict:
        """
        Compute statistical significance of observed response.
        
        Parameters:
        -----------
        null_models : list
            Names of null models to use
        observed_response : float
            Observed response magnitude
        null_mean : float
            Mean of null distribution
        null_std : float
            Standard deviation of null distribution
            
        Returns:
        --------
        dict : Statistical significance results
        """
        if null_std == 0:
            z_score = 0.0
        else:
            z_score = (observed_response - null_mean) / null_std
        
        # Two-tailed p-value
        from scipy.stats import norm
        p_value = 2 * (1 - norm.cdf(abs(z_score)))
        
        return {
            'z_score': z_score,
            'p_value': p_value,
            'significant_2sigma': abs(z_score) > 2.0,
            'significant_3sigma': abs(z_score) > 3.0,
            'significant_5sigma': abs(z_score) > 5.0,
            'null_models_used': null_models,
            'null_mean': null_mean,
            'null_std': null_std
        }