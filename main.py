"""
Main Execution Script

This script runs the complete simulation for the
Operational Stability Accounting Framework.
"""

import sys
import os

# Add the current directory to path so Python can find the modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simulation import SupplyChainSimulation


def main():
    """Execute the main simulation."""
    print("=" * 60)
    print("Operational Stability Accounting Framework Simulation")
    print("=" * 60)
    print()
    
    # Create simulation instance with config file
    sim = SupplyChainSimulation("config.yaml")
    
    # Run the simulation
    results_df = sim.run()
    
    # Display summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print()
    
    summary = results_df.groupby('scenario').agg({
        'omega': ['mean', 'std'],
        'OUP': 'mean',
        'OUP_as_percent_CA': 'mean',
        'traditional_CR': 'mean',
        'adjusted_CR': 'mean'
    }).round(4)
    
    print(summary)
    print()
    
    # Save results to CSV file
    results_df.to_csv('simulation_results.csv', index=False)
    print("=" * 60)
    print("Results saved to 'simulation_results.csv'")
    print("=" * 60)
    
    return results_df


if __name__ == "__main__":
    results = main()