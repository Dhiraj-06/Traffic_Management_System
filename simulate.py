"""
Simulation runner for trained MARL Traffic Control models.
Runs the trained policy in the SUMO environment and collects metrics.
"""

import os
import sys
import argparse
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import load_config
from utils.logging_utils import setup_logger, get_logger
from data.network_generator import setup_simulation_files
from training.trainer import Trainer


def simulate(args):
    """Run simulation with trained model."""
    config = load_config(args.config)
    logger = setup_logger("simulation")
    
    logger.info("=" * 60)
    logger.info("MARL Traffic Control - Simulation")
    logger.info("=" * 60)

    # Setup files
    controlled = config.get("controlled_intersections")
    setup_simulation_files(
        project_root=config.get("project_root", "."),
        controlled_intersections=controlled,
        config=config.to_dict(),
    )

    # Create trainer and load model
    trainer = Trainer(config)

    if args.model:
        trainer.load_model(args.model)
        logger.info(f"Loaded model: {args.model}")
    else:
        # Try to find the latest model
        model_dir = os.path.join(config.get("project_root", "."), config.training.model_dir)
        final_model = os.path.join(model_dir, "model_final.pt")
        if os.path.exists(final_model):
            trainer.load_model(final_model)
            logger.info(f"Loaded final model: {final_model}")
        else:
            logger.warning("No trained model found. Running with random policy.")

    # Adjust sensor failure if specified
    if args.sensor_failure > 0:
        logger.info(f"Sensor failure probability: {args.sensor_failure}")

    # Run evaluation
    logger.info(f"\nRunning {args.episodes} simulation episodes...")
    
    comm_modes = [True]
    if args.compare:
        comm_modes = [True, False]

    all_results = {}
    for comm_enabled in comm_modes:
        mode = "WITH" if comm_enabled else "WITHOUT"
        logger.info(f"\n--- Simulating {mode} communication ---")
        
        results = trainer.evaluate(
            num_episodes=args.episodes,
            use_gui=args.gui,
            communication_enabled=comm_enabled,
        )
        all_results[f"{mode.lower()}_communication"] = results

        logger.info(f"Results ({mode} comm):")
        for metric, value in results.items():
            logger.info(f"  {metric}: {value:.4f}")

    # Save results
    results_path = os.path.join(
        config.get("project_root", "."), "simulation_results.json"
    )
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to: {results_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MARL Traffic Control - Simulation"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Number of simulation episodes"
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="Launch SUMO with GUI"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare with and without communication"
    )
    parser.add_argument(
        "--sensor-failure", type=float, default=0.0,
        help="Sensor failure probability (0.0 to 1.0)"
    )

    args = parser.parse_args()
    simulate(args)


if __name__ == "__main__":
    main()
