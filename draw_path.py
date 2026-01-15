#!/usr/bin/env python3
"""
Interactive Path Drawing Tool

Standalone tool for creating custom UAV flight paths.
Launch this to draw paths that can be saved and used in simulations.

Usage:
    python draw_path.py
    python draw_path.py --output my_path.yaml
    python draw_path.py --altitude 5000 --speed 400
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="Interactive UAV Path Drawing Tool"
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output YAML file path'
    )
    
    parser.add_argument(
        '--altitude', '-a',
        type=float,
        default=3000.0,
        help='Default altitude for new waypoints (meters)'
    )
    
    parser.add_argument(
        '--speed', '-s',
        type=float,
        default=300.0,
        help='UAV speed (m/s)'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Load demo waypoints'
    )
    
    args = parser.parse_args()
    
    from paths.path_drawer import PathDrawer
    import numpy as np
    
    print("\n" + "="*60)
    print("🎨 UAV PATH DRAWING TOOL")
    print("="*60)
    print("\nInstructions:")
    print("  • Click in the 2D view (left) to add waypoints")
    print("  • Select 'Move' mode to drag points")
    print("  • Select 'Delete' mode to remove points")
    print("  • Use altitude slider to set Z height for new points")
    print("  • Use arrow keys Up/Down to adjust selected point altitude")
    print("  • Press 'Preview' to see the interpolated path")
    print("  • Press 'Save' to export to YAML file")
    print("  • Press 'Loop' to toggle path looping")
    print("="*60 + "\n")
    
    drawer = PathDrawer(
        default_altitude=args.altitude,
        speed=args.speed
    )
    
    # Load demo if requested
    if args.demo:
        demo_waypoints = [
            np.array([12000.0, 0.0, 3000.0]),
            np.array([10000.0, 1000.0, 3200.0]),
            np.array([8000.0, -500.0, 2800.0]),
            np.array([6000.0, 800.0, 3500.0]),
            np.array([4000.0, 0.0, 3000.0]),
            np.array([2000.0, -1000.0, 2500.0]),
        ]
        drawer.set_waypoints(demo_waypoints)
        print("📍 Demo waypoints loaded. Modify as needed.\n")
    
    # Set output callback if specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        def on_save(config, filepath):
            print(f"\n✅ Path saved to: {filepath}")
        
        drawer.set_save_callback(on_save)
    
    # Run the drawer
    drawer.run()
    
    # Try to get the final path
    try:
        config = drawer.get_config()
        print(f"\n📊 Path Summary:")
        print(f"   Waypoints: {len(drawer.waypoints)}")
        print(f"   Speed: {config.speed:.0f} m/s")
        print(f"   Duration: {config.duration:.1f}s")
        
        # Auto-save if output specified and not already saved
        if args.output and len(drawer.waypoints) >= 2:
            from paths import save_path
            save_path(config, args.output)
            print(f"\n✅ Path saved to: {args.output}")
            
    except ValueError:
        print("\n⚠️  No valid path created (need at least 2 waypoints)")


if __name__ == "__main__":
    main()
