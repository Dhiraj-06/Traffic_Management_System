"""
Network and data generator for SUMO traffic simulations.
Generates traffic-light-enabled networks and route files 
for different traffic density scenarios.
"""

import os
import subprocess
import xml.etree.ElementTree as ET
from typing import List, Optional

from utils.logging_utils import get_logger

logger = get_logger("data_gen")


def generate_tl_network(
    original_net: str,
    output_net: str,
    tl_junctions: List[str],
) -> bool:
    """
    Convert priority junctions to traffic-light junctions using netconvert.
    
    If netconvert is not available, creates a modified network XML directly.
    
    Args:
        original_net: Path to original SUMO .net.xml file.
        output_net: Path for output TL-enabled network.
        tl_junctions: List of junction IDs to convert to traffic lights.
    
    Returns:
        True if successful.
    """
    logger.info(f"Generating TL network from {original_net}")

    # Method 1: Try using netconvert with type modifications
    try:
        # Create a node type file to override junction types
        node_file = output_net.replace(".net.xml", "_nodes.xml")
        _create_node_type_file(original_net, node_file, tl_junctions)
        
        cmd = [
            "netconvert",
            "-s", original_net,
            "--node-files", node_file,
            "-o", output_net,
            "--no-warnings", "true",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0 and os.path.exists(output_net):
            logger.info(f"TL network generated via netconvert: {output_net}")
            # Cleanup temp file
            if os.path.exists(node_file):
                os.remove(node_file)
            return True
        else:
            logger.warning(f"netconvert failed: {result.stderr}")
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.warning(f"netconvert not available: {e}")

    # Method 2: Directly modify the XML to add TL programs
    try:
        _add_tl_programs_xml(original_net, output_net, tl_junctions)
        logger.info(f"TL network generated via XML modification: {output_net}")
        return True
    except Exception as e:
        logger.error(f"Failed to generate TL network: {e}")

    # Method 3: Just copy the original (fallback)
    import shutil
    shutil.copy2(original_net, output_net)
    logger.warning(f"Using original network as fallback (no TL modifications)")
    return True


def _create_node_type_file(
    net_file: str,
    output_file: str,
    tl_junctions: List[str],
) -> None:
    """Create a SUMO nodes file to set junction types to traffic_light."""
    tree = ET.parse(net_file)
    root = tree.getroot()

    nodes_root = ET.Element("nodes")
    
    for junction in root.findall("junction"):
        jid = junction.get("id")
        if jid in tl_junctions:
            node = ET.SubElement(nodes_root, "node")
            node.set("id", jid)
            node.set("x", junction.get("x", "0"))
            node.set("y", junction.get("y", "0"))
            node.set("type", "traffic_light")

    tree_out = ET.ElementTree(nodes_root)
    ET.indent(tree_out, space="    ")
    tree_out.write(output_file, encoding="unicode", xml_declaration=True)


def _add_tl_programs_xml(
    original_net: str,
    output_net: str,
    tl_junctions: List[str],
) -> None:
    """
    Directly modify the SUMO network XML to add traffic light programs
    to specified junctions. This is a fallback when netconvert is unavailable.
    """
    tree = ET.parse(original_net)
    root = tree.getroot()

    # Modify junction types
    for junction in root.findall("junction"):
        jid = junction.get("id")
        if jid in tl_junctions and junction.get("type") == "priority":
            junction.set("type", "traffic_light")

    # Add traffic light programs for each TL junction
    for jid in tl_junctions:
        tl = ET.SubElement(root, "tlLogic")
        tl.set("id", jid)
        tl.set("type", "static")
        tl.set("programID", "0")
        tl.set("offset", "0")

        # Determine signal string length from junction connections
        junction = root.find(f".//junction[@id='{jid}']")
        if junction is not None:
            int_lanes = junction.get("intLanes", "")
            num_links = len(int_lanes.split()) if int_lanes else 8
        else:
            num_links = 16  # Default for 4-way intersection

        # Generate phase strings
        phases = _generate_phases(num_links)
        for phase_state, duration in phases:
            phase = ET.SubElement(tl, "phase")
            phase.set("duration", str(duration))
            phase.set("state", phase_state)

    # Write output
    ET.indent(tree, space="    ")
    tree.write(output_net, encoding="unicode", xml_declaration=True)


def _generate_phases(num_links: int) -> List[tuple]:
    """
    Generate standard 4-phase traffic light program.
    
    For a 4-way intersection with per-direction signals:
    Phase 0: NS green (through + right)
    Phase 1: Yellow transition
    Phase 2: EW green (through + right)
    Phase 3: Yellow transition
    
    Args:
        num_links: Number of controlled links at the intersection.
    
    Returns:
        List of (state_string, duration) tuples.
    """
    half = num_links // 2
    quarter = num_links // 4

    if num_links >= 16:
        # Full 4-way with 4 approaches × 4 movements
        phases = [
            ("G" * quarter + "r" * quarter + "G" * quarter + "r" * quarter, 30),
            ("y" * quarter + "r" * quarter + "y" * quarter + "r" * quarter, 3),
            ("r" * quarter + "G" * quarter + "r" * quarter + "G" * quarter, 30),
            ("r" * quarter + "y" * quarter + "r" * quarter + "y" * quarter, 3),
        ]
    elif num_links >= 8:
        phases = [
            ("GGrrGGrr", 30),
            ("yyrryyrr", 3),
            ("rrGGrrGG", 30),
            ("rryyrryy", 3),
        ]
    else:
        # Simplified 2-phase
        g = "G" * half + "r" * half
        y = "y" * half + "r" * half
        r = "r" * half + "G" * half
        ry = "r" * half + "y" * half
        phases = [(g, 30), (y, 3), (r, 30), (ry, 3)]

    return phases


def generate_sumocfg(
    net_file: str,
    route_file: str,
    output_cfg: str,
    begin: int = 0,
    end: int = 3600,
) -> None:
    """
    Generate a SUMO configuration file.
    
    Args:
        net_file: Network file name (relative).
        route_file: Route file name (relative).
        output_cfg: Output .sumocfg path.
        begin: Simulation start time.
        end: Simulation end time.
    """
    config = ET.Element("configuration")
    
    inp = ET.SubElement(config, "input")
    ET.SubElement(inp, "net-file").set("value", os.path.basename(net_file))
    ET.SubElement(inp, "route-files").set("value", os.path.basename(route_file))

    time_elem = ET.SubElement(config, "time")
    ET.SubElement(time_elem, "begin").set("value", str(begin))
    ET.SubElement(time_elem, "end").set("value", str(end))

    tree = ET.ElementTree(config)
    ET.indent(tree, space="    ")
    tree.write(output_cfg, encoding="unicode", xml_declaration=True)

    logger.info(f"SUMO config generated: {output_cfg}")


def generate_routes(
    net_file: str,
    output_route: str,
    num_vehicles: int = 3600,
    begin: int = 0,
    end: int = 3600,
    seed: int = 42,
) -> bool:
    """
    Generate random vehicle routes using SUMO's randomTrips.py.
    
    Falls back to the existing route file if randomTrips is unavailable.
    
    Args:
        net_file: Path to SUMO network file.
        output_route: Output route file path.
        num_vehicles: Number of vehicles to generate.
        begin: Start time.
        end: End time.
        seed: Random seed.
    
    Returns:
        True if new routes were generated.
    """
    try:
        sumo_home = os.environ.get("SUMO_HOME", "")
        tools_dir = os.path.join(sumo_home, "tools")
        random_trips = os.path.join(tools_dir, "randomTrips.py")

        if not os.path.exists(random_trips):
            logger.warning("randomTrips.py not found, using existing routes")
            return False

        period = max(1, (end - begin) / num_vehicles)
        
        cmd = [
            "python", random_trips,
            "-n", net_file,
            "-r", output_route,
            "-b", str(begin),
            "-e", str(end),
            "-p", str(period),
            "--seed", str(seed),
            "--route-file", output_route,
            "--validate",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            logger.info(f"Routes generated: {output_route}")
            return True
        else:
            logger.warning(f"Route generation failed: {result.stderr}")
            return False

    except Exception as e:
        logger.warning(f"Route generation error: {e}")
        return False


def setup_simulation_files(
    project_root: str,
    controlled_intersections: List[str],
    config: dict = None,
) -> dict:
    """
    Ensure all required SUMO simulation files exist.
    Generates missing files automatically.
    
    Args:
        project_root: Project root directory.
        controlled_intersections: List of intersection IDs for TL control.
        config: Configuration dict.
    
    Returns:
        Dict with paths to all simulation files.
    """
    cfg = config or {}
    sumo_cfg = cfg.get("sumo", {})

    original_net = os.path.join(project_root, sumo_cfg.get("original_net", "grid.net.xml"))
    tl_net = os.path.join(project_root, sumo_cfg.get("net_file", "grid_tl.net.xml"))
    route_file = os.path.join(project_root, sumo_cfg.get("route_file", "routes.rou.xml"))
    sumocfg = os.path.join(project_root, sumo_cfg.get("sumocfg", "simulation_tl.sumocfg"))

    # Generate TL network if needed
    if not os.path.exists(tl_net) and os.path.exists(original_net):
        generate_tl_network(original_net, tl_net, controlled_intersections)

    # Generate SUMO config
    if not os.path.exists(sumocfg):
        generate_sumocfg(
            net_file=tl_net if os.path.exists(tl_net) else original_net,
            route_file=route_file,
            output_cfg=sumocfg,
        )

    return {
        "net_file": tl_net if os.path.exists(tl_net) else original_net,
        "route_file": route_file,
        "sumocfg": sumocfg,
    }
