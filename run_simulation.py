#!/usr/bin/env python3
"""
Missile Guidance Simulation Runner

Main entry point for running missile interception simulations with:
- Configurable PN guidance (PPN, APN, TPN, ZEM)
- Custom UAV paths
- Visualization

Usage:
    # Run with default PN guidance and straight line path
    python run_simulation.py
    
    # Run with specific guidance type
    python run_simulation.py --guidance apn --nav-constant 5.0
    
    # Run with custom path file
    python run_simulation.py --path-file paths/my_custom_path.yaml
    
    # Run with preset path
    python run_simulation.py --path zigzag_evasive
    
    # Interactive path drawing first
    python run_simulation.py --draw-path
    
    # Headless (no visualization) for testing
    python run_simulation.py --headless
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Missile Guidance Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_simulation.py --guidance ppn --path straight
  python run_simulation.py --guidance apn --nav-constant 5.0 --path zigzag_evasive
  python run_simulation.py --path-file paths/my_custom.yaml --visualize
  python run_simulation.py --draw-path
        """
    )
    
    # Guidance options
    parser.add_argument(
        '--guidance', '-g',
        type=str,
        default='ppn',
        choices=['ppn', 'apn', 'tpn', 'zem'],
        help='Guidance law type (default: ppn)'
    )
    
    parser.add_argument(
        '--nav-constant', '-N',
        type=float,
        default=5.0,
        help='Navigation constant N (default: 5.0)'
    )
    
    parser.add_argument(
        '--kdc',
        type=float,
        default=1.0,
        help='DC gain (default: 1.0)'
    )
    
    parser.add_argument(
        '--ka',
        type=float,
        default=1.0,
        help='Acceleration gain (default: 1.0)'
    )
    
    parser.add_argument(
        '--ki',
        type=float,
        default=0.0,
        help='Integral gain (default: 0.0)'
    )
    
    parser.add_argument(
        '--kr',
        type=float,
        default=0.0,
        help='Rate gain (default: 0.0)'
    )
    
    # Path options
    parser.add_argument(
        '--path', '-p',
        type=str,
        default='straight',
        help='Preset path name or type (straight, zigzag, circular, etc.)'
    )
    
    parser.add_argument(
        '--path-file',
        type=str,
        help='Path to YAML file with custom path definition'
    )
    
    parser.add_argument(
        '--draw-path',
        action='store_true',
        help='Launch interactive path drawer before simulation'
    )
    
    # Simulation options
    parser.add_argument(
        '--episodes', '-e',
        type=int,
        default=1,
        help='Number of episodes to run (default: 1)'
    )
    
    parser.add_argument(
        '--max-steps',
        type=int,
        default=5000,
        help='Maximum steps per episode (default: 5000)'
    )
    
    parser.add_argument(
        '--dt',
        type=float,
        default=0.001,
        help='Physics timestep (default: 0.001)'
    )
    
    # Visualization
    parser.add_argument(
        '--visualize', '-v',
        action='store_true',
        default=True,
        help='Enable MuJoCo visualization (default: True)'
    )
    
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run without visualization'
    )
    
    parser.add_argument(
        '--viz-mode',
        action='store_true',
        default=True,
        help='Visualization mode (closer spawns, slower speeds) - default: True'
    )
    
    # Output
    parser.add_argument(
        '--save-trajectory',
        type=str,
        help='Save trajectory to CSV file'
    )
    
    parser.add_argument(
        '--save-stats',
        type=str,
        help='Save episode statistics to JSON file'
    )
    
    parser.add_argument(
        '--plot-3d',
        action='store_true',
        help='Show 3D matplotlib trajectory plot after simulation'
    )

    parser.add_argument(
        '--plot-realtime',
        action='store_true',
        help='Update 3D trajectory plot during simulation'
    )
    
    parser.add_argument(
        '--save-plot',
        type=str,
        help='Save 3D trajectory plot to file (PNG, PDF, etc.)'
    )
    
    return parser.parse_args()


def run_path_drawer():
    """Launch interactive path drawer and return the created path."""
    print("\n" + "="*60)
    print("🎨 INTERACTIVE PATH DRAWER")
    print("="*60)
    print("Click in the 2D view (left) to add waypoints.")
    print("Use controls to adjust altitude, speed, and mode.")
    print("Press 'Save' when done, or close window to continue.\n")
    
    from paths.path_drawer import draw_path
    
    output_file = Path("paths/drawn_path.yaml")
    output_file.parent.mkdir(exist_ok=True)
    
    config = draw_path(output_file=str(output_file))
    
    if config is not None:
        print(f"\n✅ Path saved to: {output_file}")
        return config
    else:
        print("\n⚠️  No path created. Using default.")
        return None


def get_path_config(args):
    """Get path configuration based on arguments."""
    from paths import PathConfig, load_path
    from paths.path_types import get_preset_path, list_preset_paths, PathType
    
    if args.path_file:
        # Load from file
        path_file = Path(args.path_file)
        if not path_file.exists():
            print(f"❌ Path file not found: {args.path_file}")
            sys.exit(1)
        print(f"📂 Loading path from: {args.path_file}")
        return load_path(path_file)
    
    # Try preset
    try:
        config = get_preset_path(args.path)
        print(f"📍 Using preset path: {args.path}")
        return config
    except ValueError:
        pass
    
    # Try as path type
    type_map = {
        'straight': PathType.STRAIGHT_LINE,
        'circular': PathType.CIRCULAR,
        'zigzag': PathType.ZIGZAG,
        'sinusoidal': PathType.SINUSOIDAL,
        'spiral': PathType.SPIRAL,
        'evasive': PathType.EVASIVE_RANDOM,
    }
    
    if args.path.lower() == 'custom':
        custom_path_file = Path("paths/drawn_path.yaml")
        
        # If user explicitly asks to draw, OR if file doesn't exist, launch drawer
        if args.draw_path or not custom_path_file.exists():
            print("🎨 Launching path drawer...")
            config = run_path_drawer()
            if config:
                return config
            # If drawing cancelled but file exists, try loading it? 
            # Or just fail? Let's fallback to loading/default.
            if custom_path_file.exists():
                print("⚠️  Drawing cancelled. Using existing custom path.")
            else:
                print("⚠️  Drawing cancelled. Fallback to default.")
                
        if custom_path_file.exists():
            print(f"📂 Loading custom drawn path from: {custom_path_file}")
            return load_path(custom_path_file)
    
    if args.path.lower() in type_map:
        import numpy as np
        config = PathConfig(
            path_type=type_map[args.path.lower()],
            name=f"{args.path}_path",
            start_position=np.array([10000.0, 0.0, 3000.0]),
            heading=np.pi,
            speed=350.0,
            duration=60.0
        )
        print(f"📍 Using path type: {args.path}")
        return config
    
    # Default to straight line
    print(f"📍 Using default straight line path")
    import numpy as np
    return PathConfig(
        path_type=PathType.STRAIGHT_LINE,
        start_position=np.array([12000.0, 0.0, 3000.0]),
        heading=np.pi,
        speed=400.0,
        duration=45.0
    )


def print_config(args, path_config):
    """Print current configuration."""
    print("\n" + "="*60)
    print("🚀 MISSILE GUIDANCE SIMULATION")
    print("="*60)
    print(f"Guidance:      {args.guidance.upper()}")
    print(f"Nav Constant:  N = {args.nav_constant}")
    print(f"Gains:         Kdc={args.kdc}, Ka={args.ka}, Ki={args.ki}, Kr={args.kr}")
    print(f"Path:          {path_config.name} ({path_config.path_type.value})")
    print(f"UAV Speed:     {path_config.speed:.0f} m/s")
    print(f"Episodes:      {args.episodes}")
    print(f"Max Steps:     {args.max_steps}")
    print(f"Visualization: {'Yes' if not args.headless else 'No'}")
    print("="*60 + "\n")


def run_simulation(args):
    """Run the simulation."""
    import numpy as np
    import time
    import json
    
    from simulation import create_env, TrajectoryRecorder, TrajectoryVisualizer, TrajectoryData
    from guidance import PNGuidanceParams, GuidanceLaw
    
    # Handle path drawing first
    if args.draw_path:
        drawn_config = run_path_drawer()
        if drawn_config is not None:
            path_config = drawn_config
        else:
            path_config = get_path_config(args)
    else:
        path_config = get_path_config(args)
    
    # Print configuration
    print_config(args, path_config)
    
    # Create environment
    render_mode = None if args.headless else "human"
    
    env = create_env(
        render_mode=render_mode,
        path_config=path_config,
        guidance_type=args.guidance,
        N=args.nav_constant,
        max_episode_steps=args.max_steps,
        visualization_mode=args.viz_mode
    )
    
    # Update guidance parameters
    env.set_guidance_parameters(
        Kdc=args.kdc,
        Ka=args.ka,
        Ki=args.ki,
        Kr=args.kr
    )
    
    # Statistics
    all_stats = []
    
    # Trajectory recorder for 3D visualization
    trajectory_recorder = TrajectoryRecorder() if args.plot_3d or args.save_plot or args.plot_realtime else None
    
    # Real-time visualizer
    viz = None
    if args.plot_realtime:
        print("📊 Starting real-time visualization...")
        viz = TrajectoryVisualizer()
        viz.setup_realtime()
    
    # Get waypoints from path config for visualization
    waypoints = None
    if path_config and hasattr(path_config, 'waypoints') and path_config.waypoints is not None:
        waypoints = path_config.waypoints
    
    for episode in range(args.episodes):
        print(f"\n--- Episode {episode + 1}/{args.episodes} ---")
        
        obs, info = env.reset()
        
        episode_reward = 0
        episode_steps = 0
        done = False
        
        trajectory = []
        
        start_time = time.time()
        
        # Reset trajectory recorder for new episode
        if trajectory_recorder:
            trajectory_recorder.reset()
            if waypoints:
                trajectory_recorder.set_waypoints(waypoints)
        
        while not done:
            # Use PN guidance (action[3] = -1 means pure PN)
            action = np.array([0.8, 0.0, 0.0, -0.8])  # Mostly PN guidance
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_steps += 1
            done = terminated or truncated
            
            # Record trajectory for CSV and/or 3D plot
            m_pos = obs[:3] * 1000  # De-normalize
            t_pos = obs[13:16] * 1000
            
            # Record for 3D visualization
            if trajectory_recorder:
                trajectory_recorder.record(
                    time=episode_steps * args.dt * 10,  # Approximate sim time
                    missile_pos=m_pos,
                    target_pos=t_pos
                )
            
            if args.save_trajectory or args.plot_realtime:
                # Add current point to trajectory dictionary list
                step_data = {
                    'step': episode_steps,
                    'missile_pos': m_pos.tolist(),
                    'target_pos': t_pos.tolist(),
                    'distance': info.get('distance', 0),
                    'reward': reward
                }
                trajectory.append(step_data)
            
            # Update real-time plot every 10 steps (for performance)
            if viz and episode_steps % 10 == 0:
                viz.update(trajectory)
            
            # Print progress every 500 steps
            if episode_steps % 500 == 0:
                distance = info.get('distance', 0)
                print(f"  Step {episode_steps}: Distance = {distance:.1f}m")
        
        elapsed = time.time() - start_time
        
        # Episode summary
        outcome = "INTERCEPT ✓" if info.get('intercept') else \
                  "CRASHED ✗" if info.get('crash') else \
                  "ESCAPED ✗" if info.get('escaped') else \
                  "TIMEOUT" if info.get('timeout') else "UNKNOWN"
        
        print(f"\n📊 Episode {episode + 1} Result: {outcome}")
        print(f"   Steps: {episode_steps}, Reward: {episode_reward:.2f}")
        print(f"   Final Distance: {info.get('distance', 0):.1f}m")
        print(f"   Time: {elapsed:.2f}s ({episode_steps / elapsed:.1f} steps/s)")
        
        stats = {
            'episode': episode + 1,
            'outcome': outcome,
            'steps': episode_steps,
            'reward': episode_reward,
            'final_distance': info.get('distance', 0),
            'time': elapsed
        }
        all_stats.append(stats)
        
        # Save trajectory
        if args.save_trajectory:
            traj_file = Path(args.save_trajectory)
            if args.episodes > 1:
                traj_file = traj_file.with_name(f"{traj_file.stem}_ep{episode+1}{traj_file.suffix}")
            
            import csv
            traj_file.parent.mkdir(parents=True, exist_ok=True)
            with open(traj_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['step', 'missile_pos', 'target_pos', 'distance', 'reward'])
                writer.writeheader()
                writer.writerows(trajectory)
            print(f"   Trajectory saved to: {traj_file}")
        
        # Update trajectory recorder with intercept info
        if trajectory_recorder:
            trajectory_recorder.set_intercept(
                occurred=info.get('intercept', False),
                point=t_pos if info.get('intercept') else None,
                distance=info.get('distance', 0)
            )
    
    env.close()
    
    # Show 3D trajectory visualization
    if (args.plot_3d or args.save_plot) and trajectory_recorder and not args.plot_realtime:
        print("\n📊 Generating 3D trajectory plot...")
        viz = TrajectoryVisualizer()
        
        # Determine outcome for title
        last_stat = all_stats[-1] if all_stats else {}
        outcome = last_stat.get('outcome', 'UNKNOWN')
        title = f"Missile Guidance - {args.guidance.upper()} - {outcome}"
        
        viz.plot(
            data=trajectory_recorder.get_data(),
            title=title,
            save_path=args.save_plot,
            show=args.plot_3d
        )
    
    # Save statistics
    if args.save_stats:
        stats_file = Path(args.save_stats)
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_file, 'w') as f:
            json.dump(all_stats, f, indent=2)
        print(f"\n📈 Statistics saved to: {stats_file}")
    
    # Summary
    if args.episodes > 1:
        intercepts = sum(1 for s in all_stats if 'INTERCEPT' in s['outcome'])
        avg_reward = sum(s['reward'] for s in all_stats) / len(all_stats)
        print(f"\n{'='*60}")
        print(f"📊 SUMMARY: {intercepts}/{args.episodes} intercepts ({100*intercepts/args.episodes:.1f}%)")
        print(f"   Average Reward: {avg_reward:.2f}")
        print(f"{'='*60}")


def main():
    args = parse_args()
    
    try:
        run_simulation(args)
    except KeyboardInterrupt:
        print("\n\n⚠️  Simulation interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
