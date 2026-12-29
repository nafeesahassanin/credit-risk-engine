"""
main.py

Runs the complete Credit Risk Engine pipeline in sequence.
Pipeline:
    1. Data Ingestion
    2. Altman Z-Score
    3. Scoring Model
    4. Stress Simulator
    5. Visualizations
"""
# import modules
import time
import os

from data_ingestion import (create_tables, pull_and_store_data, verify_data)
from altman_zscore import (calculate_z_scores, store_z_scores, print_results, print_summary)
from scoring_model import (calculate_extended_metrics, calculate_composite_scores, store_composite_scores)
from stress_simulator import (run_stress_scenarios, store_stress_results)
from visualizations import (ensure_charts_dir, plot_zscore_timeline, plot_distress_heatmap, plot_radar_chart, 
                            plot_stress_comparison, plot_monte_carlo_distribution)

from scoring_model import print_summary as scoring_summary
from stress_simulator import print_summary as stress_summary

def print_header(title):
    """Prints a clean section header to seperate pipeline stages."""
    print("\n"+"="*75)
    print(f" {title}")
    print("="*75)

def run_pipeline():
    """
    Executes the complete credit risk analysis pipeline
    from raw data ingestion through visualization.
    """
    start_time = time.time()

    print("\n"+"="*75)
    print(" PREDICTIVE CREDIT RISK ENGINE")
    print(" Manufacturing Sector Analysis - BA, F, GE, MMM, CAT")
    print(" 2022-2025 | Altman Z-Score + Monte Carlo Stress Testing")
    print("="*75)

    # Stage 1: Data Ingestion
    print_header("STAGE 1: DATA INGESTION")
    create_tables()
    pull_and_store_data()
    verify_data()

    # Stage 2: Altman Z-Score
    print_header("STAGE 2: ALTMAN Z-SCORE CALCULATION")
    z_score_df = calculate_z_scores()
    store_z_scores(z_score_df)
    print_results(z_score_df)
    print_summary(z_score_df)

    # Stage 3: Extended Scoring Model
    print_header("STAGE 3: EXTENDED SCORING MODEL")
    scoring_df = calculate_extended_metrics()
    scoring_df = calculate_composite_scores(scoring_df)
    store_composite_scores(scoring_df)
    scoring_summary(scoring_df)

    # Stage 4: Monte Carlo Stress Simulation
    print_header("STAGE 4: MONTE CARLO STRESS SIMULATION")
    stress_df = run_stress_scenarios()
    store_stress_results(stress_df)
    stress_summary(stress_df)

    # Stage 5: Visualizations
    print_header("STAGE 5: GENERATING VISUALIZATIONS")
    ensure_charts_dir()
    plot_zscore_timeline()
    plot_distress_heatmap()
    plot_radar_chart()
    plot_stress_comparison()
    plot_monte_carlo_distribution()

    # Final Summary
    end_time = time.time()
    runtime = end_time - start_time

    print("\n"+"="*75)
    print(" PIPELINE COMPLETE")
    print("="*75)
    print(f"\n Total runtime: {runtime:.2f} seconds")
    print(f" Database: database/credit_risk.db")
    print(f" Charts: charts/(5 files)")
    print_findings(scoring_df, stress_df)

def print_findings(scoring_df, stress_df):
    """Prints key findings computed from this run's results."""
    latest = scoring_df.sort_values("year").groupby("ticker").tail(1)
    avg_change = stress_df.groupby("ticker")["z_change"].mean()
    worst = avg_change.idxmin()

    print("\n Key Findings:")
    for row in latest.sort_values("distress_probability", ascending=False).itertuples():
        print(f" - {row.ticker} ({row.year}): {row.zone} zone, "
              f"distress score {row.distress_probability:.1f}")
    print(f" - Most sensitive to stress: {worst} "
          f"(average Z-Score change: {avg_change[worst]:+.3f})")

# Run pipeline
if __name__ == "__main__":
    run_pipeline()
