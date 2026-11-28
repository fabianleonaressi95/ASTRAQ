"""
ASTRA-Q Nonlinear Response Engine

This module implements the core nonlinear response analysis capability
that transforms ASTRA-Q from a SSA platform to a general Dynamic 
Intelligence & Monitoring Platform.

The engine analyzes the nonlinear response of dynamical systems to
perturbations, extracting universal scaling laws and structural properties.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime


@dataclass
class ScalingResult:
    """Results from scaling law analysis"""
    epsilon: float
    omega: float
    phi0: float
    observable: float
    exponent: float
    kernel: float
    confidence: float = 0.0
    residuals: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class PerturbationConfig:
    """Configuration for perturbation analysis"""
    epsilon: float = 0.01
    omega: float = 1.0
    phi0: float = 0.0
    epsilon_range: Tuple[float, float] = (1e-4, 1e-1)
    n_epsilon_points: int = 7
    frequency_range: Optional[Tuple[float, float]] = None
    n_frequency_points: int = 10


class NonlinearResponseEngine:
    """
    Core engine for nonlinear response analysis.
    
    This engine analyzes how dynamical systems respond to weak perturbations,
    extracting universal scaling laws and structural properties.
    """
    
    def __init__(self, simulator: Callable):
        """
        Initialize the nonlinear response engine.
        
        Parameters:
        -----------
        simulator : Callable
            Function that simulates the system dynamics.
            Should accept parameters dict and return system state.
        """
        self.simulator = simulator
        self.results_history: List[ScalingResult] = []
        self.kernel_cache: Dict[Tuple[float, float], float] = {}
        
    def run_nominal(self, **params) -> Dict:
        """
        Run the nominal (unperturbed) simulation.
        
        Parameters:
        -----------
        **params : dict
            System parameters for nominal simulation
            
        Returns:
        --------
        dict : Nominal system state
        """
        return self.simulator(epsilon=0.0, **params)
    
    def run_perturbed(self, epsilon: float, omega: float, phi0: float = 0.0, **params) -> Dict:
        """
        Run the perturbed simulation.
        
        Parameters:
        -----------
        epsilon : float
            Perturbation amplitude
        omega : float
            Perturbation frequency
        phi0 : float
            Initial phase
        **params : dict
            Additional system parameters
            
        Returns:
        --------
        dict : Perturbed system state
        """
        return self.simulator(epsilon=epsilon, omega=omega, phi0=phi0, **params)
    
    def nonadditive_response(self, nominal: Dict, perturbed: Dict) -> float:
        """
        Compute the non-additive observable I.
        
        Parameters:
        -----------
        nominal : dict
            Nominal system state
        perturbed : dict
            Perturbed system state
            
        Returns:
        --------
        float : Non-additive observable
        """
        # This is a generic implementation - should be customized
        # for specific systems. For RG flows, this computes the
        # deviation from additive behavior across sectors.
        
        if not nominal or not perturbed:
            return 0.0
        
        # Extract observables from system states
        delta_global = self._compute_delta(nominal, perturbed, 'global')
        delta_sectors = self._compute_delta(nominal, perturbed, 'sectors')
        
        if delta_sectors == 0:
            return 0.0
        
        # Non-additive observable
        I = delta_global / delta_sectors - 1.0
        
        return I
    
    def _compute_delta(self, nominal: Dict, perturbed: Dict, mode: str) -> float:
        """
        Compute deviation between nominal and perturbed states.
        
        Parameters:
        -----------
        nominal : dict
            Nominal state
        perturbed : dict
            Perturbed state
        mode : str
            Computation mode ('global' or 'sectors')
            
        Returns:
        --------
        float : Deviation measure
        """
        # Generic implementation - should be customized
        if mode == 'global':
            # Total deviation
            return np.linalg.norm(perturbed.get('state', np.array([])) - 
                               nominal.get('state', np.array([])))
        else:
            # Sum of sector deviations
            sectors = perturbed.get('sectors', {})
            return sum(np.linalg.norm(sectors.get(k, np.array([]))) 
                      for k in sectors.keys())
    
    def kernel(self, I: float, epsilon: float) -> float:
        """
        Compute the universal kernel K₂.
        
        Parameters:
        -----------
        I : float
            Non-additive observable
        epsilon : float
            Perturbation amplitude
            
        Returns:
        --------
        float : Kernel K₂ = I/ε²
        """
        if abs(epsilon) < 1e-15:
            raise ValueError("epsilon too small for kernel computation")
        
        return I / (epsilon ** 2)
    
    def run_epsilon_scan(self, config: PerturbationConfig, **params) -> List[ScalingResult]:
        """
        Run a scan over perturbation amplitudes.
        
        Parameters:
        -----------
        config : PerturbationConfig
            Perturbation configuration
        **params : dict
            Additional system parameters
            
        Returns:
        --------
        list : List of scaling results
        """
        results = []
        epsilons = np.logspace(np.log10(config.epsilon_range[0]),
                              np.log10(config.epsilon_range[1]),
                              config.n_epsilon_points)
        
        nominal = self.run_nominal(**params)
        
        for epsilon in epsilons:
            perturbed = self.run_perturbed(epsilon, config.omega, config.phi0, **params)
            I = self.nonadditive_response(nominal, perturbed)
            K2 = self.kernel(I, epsilon)
            
            result = ScalingResult(
                epsilon=epsilon,
                omega=config.omega,
                phi0=config.phi0,
                observable=I,
                exponent=2.0,  # Will be refined by scaling law fit
                kernel=K2
            )
            results.append(result)
        
        self.results_history.extend(results)
        return results
    
    def run_frequency_scan(self, config: PerturbationConfig, **params) -> List[ScalingResult]:
        """
        Run a scan over perturbation frequencies.
        
        Parameters:
        -----------
        config : PerturbationConfig
            Perturbation configuration
        **params : dict
            Additional system parameters
            
        Returns:
        --------
        list : List of scaling results for different frequencies
        """
        if config.frequency_range is None:
            raise ValueError("frequency_range must be specified for frequency scan")
        
        results = []
        frequencies = np.linspace(config.frequency_range[0],
                                 config.frequency_range[1],
                                 config.n_frequency_points)
        
        for omega in frequencies:
            perturbed = self.run_perturbed(config.epsilon, omega, config.phi0, **params)
            nominal = self.run_nominal(**params)
            I = self.nonadditive_response(nominal, perturbed)
            K2 = self.kernel(I, config.epsilon)
            
            result = ScalingResult(
                epsilon=config.epsilon,
                omega=omega,
                phi0=config.phi0,
                observable=I,
                exponent=2.0,
                kernel=K2
            )
            results.append(result)
        
        return results
    
    def classify_response(self, exponent: float, tolerance: float = 0.1) -> str:
        """
        Classify the nonlinear response type based on scaling exponent.
        
        Parameters:
        -----------
        exponent : float
            Fitted scaling exponent
        tolerance : float
            Tolerance for classification
            
        Returns:
        --------
        str : Response classification
        """
        if abs(exponent - 1.0) < tolerance:
            return "LINEAR"
        elif abs(exponent - 2.0) < tolerance:
            return "QUADRATIC"
        elif abs(exponent - 3.0) < tolerance:
            return "CUBIC"
        else:
            return "NON-PERTURBATIVE/TRANSITION"
    
    def save_results(self, results: List[ScalingResult], output_dir: Path) -> Path:
        """
        Save analysis results to file.
        
        Parameters:
        -----------
        results : list
            List of scaling results
        output_dir : Path
            Output directory
            
        Returns:
        --------
        Path : Path to saved results file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to DataFrame
        data = [{
            'epsilon': r.epsilon,
            'omega': r.omega,
            'phi0': r.phi0,
            'observable': r.observable,
            'exponent': r.exponent,
            'kernel': r.kernel,
            'confidence': r.confidence
        } for r in results]
        
        df = pd.DataFrame(data)
        
        # Save CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"scaling_results_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        
        # Save JSON
        json_path = output_dir / f"scaling_results_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        return csv_path
    
    def get_response_summary(self) -> Dict:
        """
        Get a summary of all nonlinear response analyses.
        
        Returns:
        --------
        dict : Summary statistics
        """
        if not self.results_history:
            return {}
        
        epsilons = [r.epsilon for r in self.results_history]
        kernels = [r.kernel for r in self.results_history]
        observables = [r.observable for r in self.results_history]
        
        return {
            'total_analyses': len(self.results_history),
            'epsilon_range': [min(epsilons), max(epsilons)],
            'kernel_mean': np.mean(kernels),
            'kernel_std': np.std(kernels),
            'observable_range': [min(observables), max(observables)],
            'dominant_response': self.classify_response(2.0)  # Using theoretical p=2
        }