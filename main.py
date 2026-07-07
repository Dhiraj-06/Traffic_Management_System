"""
Main entry point for the MARL Traffic Control System.
Dispatches to training, simulation, dashboard, or server based on command.

Usage:
    python main.py train [--episodes N] [--gui]
    python main.py simulate [--model PATH] [--gui]
    python main.py dashboard
    python main.py server [--host HOST] [--port PORT]
    python main.py setup
"""

import os
import sys
import argparse

# Ensure project root is in Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def cmd_train(args):
    """Train the MARL agents."""
    sys.argv = ["train.py"]
    if args.config:
        sys.argv.extend(["--config", args.config])
    if args.episodes:
        sys.argv.extend(["--episodes", str(args.episodes)])
    if args.gui:
        sys.argv.append("--gui")
    if args.resume:
        sys.argv.extend(["--resume", args.resume])
    if not args.compare:
        sys.argv.append("--no-compare")

    from train import main as train_main
    train_main()


def cmd_simulate(args):
    """Run simulation with trained model."""
    sys.argv = ["simulate.py"]
    if args.config:
        sys.argv.extend(["--config", args.config])
    if args.model:
        sys.argv.extend(["--model", args.model])
    if args.episodes:
        sys.argv.extend(["--episodes", str(args.episodes)])
    if args.gui:
        sys.argv.append("--gui")
    if args.compare:
        sys.argv.append("--compare")

    from simulate import main as sim_main
    sim_main()


def cmd_dashboard(args):
    """Launch the Streamlit dashboard."""
    import subprocess
    dashboard_path = os.path.join(PROJECT_ROOT, "dashboard.py")
    cmd = [sys.executable, "-m", "streamlit", "run", dashboard_path,
           "--server.headless", "true"]
    print(f"Launching dashboard: {' '.join(cmd)}")
    subprocess.run(cmd)


def cmd_server(args):
    """Launch the FastAPI real-time simulation server."""
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn is not installed. Run: pip install uvicorn[standard]")
        sys.exit(1)

    host = args.host if hasattr(args, 'host') else "0.0.0.0"
    port = args.port if hasattr(args, 'port') else 8000
    reload_flag = args.reload if hasattr(args, 'reload') else True

    print(f"Starting MARL Traffic Simulation Server on {host}:{port}")
    print(f"  WebSocket: ws://{host}:{port}/ws/simulation")
    print(f"  API docs:  http://{host}:{port}/docs")
    uvicorn.run(
        "server.app:app",
        host=host,
        port=port,
        reload=reload_flag,
    )


def cmd_setup(args):
    """Setup simulation files (generate TL network, etc.)."""
    from utils.config import load_config
    from data.network_generator import setup_simulation_files

    config = load_config(args.config)
    controlled = config.get("controlled_intersections")

    files = setup_simulation_files(
        project_root=config.get("project_root", "."),
        controlled_intersections=controlled,
        config=config.to_dict(),
    )

    print("Simulation files ready:")
    for key, path in files.items():
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  [{exists}] {key}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Cooperative MARL Traffic Control via Communication-Aware GNN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py setup                          # Setup simulation files
  python main.py train --episodes 100           # Train for 100 episodes
  python main.py train --episodes 50 --gui      # Train with SUMO GUI
  python main.py simulate --model models/model_final.pt --gui
  python main.py dashboard                      # Launch web dashboard
  python main.py server                         # Start real-time simulation server
  python main.py server --port 9000             # Server on custom port
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train MARL agents")
    train_parser.add_argument("--config", default="config.yaml")
    train_parser.add_argument("--episodes", type=int, default=None)
    train_parser.add_argument("--gui", action="store_true")
    train_parser.add_argument("--resume", type=str, default=None)
    train_parser.add_argument("--compare", action="store_true", default=True)
    train_parser.add_argument("--no-compare", dest="compare", action="store_false")

    # Simulate command
    sim_parser = subparsers.add_parser("simulate", help="Run simulation")
    sim_parser.add_argument("--config", default="config.yaml")
    sim_parser.add_argument("--model", type=str, default=None)
    sim_parser.add_argument("--episodes", type=int, default=5)
    sim_parser.add_argument("--gui", action="store_true")
    sim_parser.add_argument("--compare", action="store_true")

    # Dashboard command
    dash_parser = subparsers.add_parser("dashboard", help="Launch dashboard")

    # Server command
    server_parser = subparsers.add_parser("server", help="Start real-time simulation server")
    server_parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    server_parser.add_argument("--port", type=int, default=8000, help="Bind port")
    server_parser.add_argument("--no-reload", dest="reload", action="store_false", default=True,
                               help="Disable auto-reload")

    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Setup simulation files")
    setup_parser.add_argument("--config", default="config.yaml")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    elif args.command == "server":
        cmd_server(args)
    elif args.command == "setup":
        cmd_setup(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
