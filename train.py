"""
Training pipeline for MARL Traffic Control.
Handles the complete training workflow including data generation,
model training, evaluation, and comparison experiments.
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import load_config
from utils.logging_utils import setup_logger
from data.network_generator import setup_simulation_files
from training.trainer import Trainer


def train(args):
    """Run the training pipeline."""
    config = load_config(args.config)

    # Setup logger
    log_dir = os.path.join(config.get("project_root", "."), config.training.log_dir)
    logger = setup_logger("marl_traffic", log_dir=log_dir)
    logger.info("=" * 60)
    logger.info("MARL Traffic Control - Training Pipeline")
    logger.info("=" * 60)

    # Ensure SUMO simulation files are ready
    controlled = config.get("controlled_intersections")
    setup_simulation_files(
        project_root=config.get("project_root", "."),
        controlled_intersections=controlled,
        config=config.to_dict(),
    )

    # Create trainer
    trainer = Trainer(config)

    # Load existing model if specified
    if args.resume:
        trainer.load_model(args.resume)
        logger.info(f"Resumed from: {args.resume}")

    # Phase 1: Train with communication
    logger.info("\n>>> Phase 1: Training WITH communication <<<")
    trainer.train(
        num_episodes=args.episodes or config.training.num_episodes,
        use_gui=args.gui,
        communication_enabled=True,
    )

    # Phase 2: Run comparison if requested
    if args.compare:
        logger.info("\n>>> Phase 2: Comparison experiment <<<")
        comparison = trainer.run_comparison(num_eval_episodes=args.eval_episodes)
        
        logger.info("\n" + "=" * 60)
        logger.info("COMPARISON RESULTS")
        logger.info("=" * 60)
        for mode, results in comparison.items():
            logger.info(f"\n{mode}:")
            for metric, value in results.items():
                logger.info(f"  {metric}: {value:.4f}")

    logger.info("\nTraining complete!")


def main():
    parser = argparse.ArgumentParser(
        description="MARL Traffic Control - Training"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Number of training episodes (overrides config)"
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=5,
        help="Number of evaluation episodes for comparison"
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="Launch SUMO with GUI"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to model checkpoint to resume from"
    )
    parser.add_argument(
        "--compare", action="store_true", default=True,
        help="Run with/without communication comparison"
    )
    parser.add_argument(
        "--no-compare", dest="compare", action="store_false",
        help="Skip comparison experiment"
    )

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
