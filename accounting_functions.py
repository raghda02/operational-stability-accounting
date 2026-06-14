"""
Accounting and Blockchain Simulator Module

This module implements the core accounting functions for the
Operational Stability Index (Ω) and Operational Uncertainty Provision (OUP),
and simulates blockchain ledger functionality for recording shipment data
with immutable timestamps.
"""

import sys
import os
import numpy as np
from scipy.stats import truncnorm
from typing import List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simulation import SupplyChainSimulation


def compute_omega(delays: List[float], epsilon: float) -> float:
    """
    Compute Operational Stability Index (Ω).
    
    Parameters
    ----------
    delays : List[float]
        List of actual delays (δ = T_a - T_p) for shipments
    epsilon : float
        Tolerance window (days)
    
    Returns
    -------
    float
        Operational Stability Index (Ω) between 0 and 1
    """
    N_total = len(delays)
    if N_total == 0:
        return 0.0
    N_on_time = sum(1 for d in delays if abs(d) <= epsilon)
    return N_on_time / N_total


def compute_adjusted_WACC(omega: float, WACC_base: float = 0.08,
                          lambda_credit: float = 0.5) -> float:
    """
    Compute endogenous Weighted Average Cost of Capital as a function of Ω.
    
    Parameters
    ----------
    omega : float
        Operational Stability Index (Ω)
    WACC_base : float
        Base cost of capital (default: 0.08 = 8%)
    lambda_credit : float
        Credit risk sensitivity parameter (default: 0.5)
    
    Returns
    -------
    float
        Adjusted WACC
    """
    return WACC_base * (1 + lambda_credit * (1 - omega))


def compute_wacc(omega: float, WACC_base: float = 0.08,
                 lambda_credit: float = 0.5) -> float:
    """
    Compute endogenous Weighted Average Cost of Capital as a function of Ω.

    Alias for compute_adjusted_WACC to maintain compatibility with modules
    that import compute_wacc.
    """
    return compute_adjusted_WACC(omega, WACC_base=WACC_base,
                                 lambda_credit=lambda_credit)


def compute_expected_delay_plus(delays: List[float]) -> float:
    """
    Compute expected positive delay E[δ⁺].
    
    Parameters
    ----------
    delays : List[float]
        List of actual delays (δ = T_a - T_p)
    
    Returns
    -------
    float
        Expected positive delay in days
    """
    positive_delays = [d for d in delays if d > 0]
    if len(positive_delays) == 0:
        return 0.0
    return float(np.mean(positive_delays))


def compute_OUP(omega: float, expected_delay_plus: float, N_total: int,
                c1: float, WACC: float, V_bar: float) -> float:
    """
    Compute Operational Uncertainty Provision (OUP).
    
    Parameters
    ----------
    omega : float
        Operational Stability Index (Ω)
    expected_delay_plus : float
        Expected positive delay E[δ⁺] in days
    N_total : int
        Total number of shipments
    c1 : float
        Cost per delay day ($/day)
    WACC : float
        Weighted Average Cost of Capital (annual)
    V_bar : float
        Average shipment value ($)
    
    Returns
    -------
    float
        Operational Uncertainty Provision ($)
    """
    direct_cost = c1 * expected_delay_plus * (1 - omega) * N_total
    wip_cost = WACC * V_bar * (expected_delay_plus / 365) * (1 - omega) * N_total
    OUP = direct_cost + wip_cost
    return OUP


def calculate_adjusted_current_ratio(CA: float, OUP: float, CL: float) -> float:
    """
    Calculate adjusted current ratio incorporating OUP.
    
    Parameters
    ----------
    CA : float
        Current assets ($)
    OUP : float
        Operational Uncertainty Provision ($)
    CL : float
        Current liabilities ($)
    
    Returns
    -------
    float
        Adjusted current ratio
    """
    if CL == 0:
        return float('inf')
    return (CA - OUP) / CL


def calculate_objectivity_score(inputs: List[Any], subjective_flags: List[int],
                                weights: List[float]) -> float:
    """
    Calculate Overall Objectivity Score (OS).
    
    Parameters
    ----------
    inputs : List[Any]
        List of input values (not used in calculation, only for reference)
    subjective_flags : List[int]
        List of 0/1 where 1 indicates subjective input
    weights : List[float]
        List of weights summing to 1
    
    Returns
    -------
    float
        Objectivity Score between 0 and 1
    """
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    subjective_weight = sum(w * s for w, s in zip(weights, subjective_flags))
    OS = 1 - (subjective_weight / total_weight)
    return OS


@dataclass
class ShipmentRecord:
    """Record of a single shipment on the blockchain."""
    shipment_id: str
    agent_id: str
    tier: str
    period: int
    T_p: float
    T_a: float
    delta: float
    timestamp: datetime = field(default_factory=datetime.now)
    is_breach: bool = False


class BlockchainLedger:
    """
    Simulated blockchain ledger for supply chain transactions.
    """
    
    def __init__(self):
        self._records: List[ShipmentRecord] = []
        self._shipment_counter = 0
    
    def record_shipment(self, agent_id: str, tier: str, period: int,
                        T_p: float, T_a: float, delta: float) -> str:
        """
        Record a shipment on the blockchain.
        """
        self._shipment_counter += 1
        shipment_id = f"SHIP_{self._shipment_counter:08d}"
        
        record = ShipmentRecord(
            shipment_id=shipment_id,
            agent_id=agent_id,
            tier=tier,
            period=period,
            T_p=T_p,
            T_a=T_a,
            delta=delta,
            is_breach=(delta > 10)
        )
        
        self._records.append(record)
        return shipment_id
    
    def get_shipments_for_agent(self, agent_id: str, period: Optional[int] = None,
                                window: Optional[int] = None) -> List[ShipmentRecord]:
        """Retrieve shipments for a specific agent."""
        records = [r for r in self._records if r.agent_id == agent_id]
        
        if period is not None:
            records = [r for r in records if r.period == period]
        
        if window is not None:
            unique_periods = sorted(set(r.period for r in records), reverse=True)
            recent_periods = set(unique_periods[:window])
            records = [r for r in records if r.period in recent_periods]
        
        return records
    
    def get_delays_for_agent(self, agent_id: str, period: Optional[int] = None,
                             window: Optional[int] = None) -> List[float]:
        """Retrieve delay values (δ) for a specific agent."""
        records = self.get_shipments_for_agent(agent_id, period, window)
        return [r.delta for r in records]
    
    def clear(self):
        """Clear all records."""
        self._records.clear()
        self._shipment_counter = 0


def draw_truncated_normal(mean: float, std: float, lower: float, upper: float,
                          size: int = 1) -> np.ndarray:
    """Draw random samples from a truncated normal distribution."""
    a = (lower - mean) / std
    b = (upper - mean) / std
    return truncnorm.rvs(a, b, loc=mean, scale=std, size=size)


def generate_temporal_uncertainty(mean_delay: float, std_delay: float,
                                  T_p: float, n_shipments: int) -> np.ndarray:
    """Generate δ values from truncated normal distribution."""
    lower_bound = -T_p / 2
    upper_bound = 2 * T_p
    
    return draw_truncated_normal(
        mean=mean_delay,
        std=std_delay,
        lower=lower_bound,
        upper=upper_bound,
        size=n_shipments
    )


@dataclass
class VIConvergenceResult:
    """Results of variational inequality convergence."""
    solution: np.ndarray
    iterations: int
    converged: bool
    final_gradient_norm: float


def projected_gradient_descent(
    x0: np.ndarray,
    gradient_func: Callable[[np.ndarray], np.ndarray],
    projection_func: Callable[[np.ndarray], np.ndarray],
    learning_rate: float = 0.01,
    tolerance: float = 1e-6,
    max_iterations: int = 10000,
    callback: Optional[Callable[[int, np.ndarray, float], None]] = None
) -> VIConvergenceResult:
    """Solve a variational inequality using projected gradient descent."""
    x = x0.copy()
    for i in range(max_iterations):
        grad = gradient_func(x)
        x_new = projection_func(x - learning_rate * grad)

        diff_norm = np.linalg.norm(x_new - x)
        x_norm = np.linalg.norm(x)
        if x_norm > 0:
            relative_change = diff_norm / x_norm
        else:
            relative_change = diff_norm

        if callback is not None:
            callback(i, x_new, relative_change)

        if relative_change < tolerance:
            return VIConvergenceResult(
                solution=x_new,
                iterations=i + 1,
                converged=True,
                final_gradient_norm=float(np.linalg.norm(grad))
            )

        x = x_new

    return VIConvergenceResult(
        solution=x,
        iterations=max_iterations,
        converged=False,
        final_gradient_norm=float(np.linalg.norm(grad))
    )


def project_onto_box(x: np.ndarray, lower_bound: np.ndarray,
                     upper_bound: np.ndarray) -> np.ndarray:
    """Project a vector onto a box constraint interval."""
    return np.clip(x, lower_bound, upper_bound)


def project_onto_interval(x: np.ndarray, lower_bound: np.ndarray,
                          upper_bound: np.ndarray) -> np.ndarray:
    """Project a vector onto an interval constraint using box projection."""
    return project_onto_box(x, lower_bound, upper_bound)


def main():
    """Execute the main simulation."""
    print("=" * 60)
    print("Operational Stability Accounting Framework Simulation")
    print("=" * 60)
    
    sim = SupplyChainSimulation("config.yaml")
    results_df = sim.run()
    
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    
    summary = results_df.groupby('scenario').agg({
        'omega': ['mean', 'std'],
        'OUP': 'mean',
        'OUP_as_percent_CA': 'mean',
        'traditional_CR': 'mean',
        'adjusted_CR': 'mean'
    }).round(4)
    
    print(summary)
    
    results_df.to_csv('simulation_results.csv', index=False)
    print("\nResults saved to 'simulation_results.csv'")
    
    return results_df


if __name__ == "__main__":
    results = main()
