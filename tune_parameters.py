#!/usr/bin/env python3
"""
PN Guidance Parameter Tuning Demo

Interactive demonstration of how guidance parameters affect missile behavior.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons

from guidance import PNGuidance, PNGuidanceParams, GuidanceLaw
from guidance.guidance_interface import GuidanceState
from paths import PathGenerator, PathConfig, PathType


def simulate_intercept(guidance, path_gen, dt=0.01, max_time=60.0):
    """Simulate missile interception and return trajectories."""
    
    # Initial missile state
    m_pos = np.array([0.0, 0.0, 100.0])
    m_vel = np.array([50.0, 0.0, 50.0])
    
    missile_traj = [m_pos.copy()]
    target_traj = []
    
    t = 0
    while t < max_time:
        # Get target state from path
        point = path_gen.get_point(t)
        t_pos = point.position
        t_vel = point.velocity
        
        target_traj.append(t_pos.copy())
        
        # Check intercept
        distance = np.linalg.norm(t_pos - m_pos)
        if distance < 15:
            break
        
        # Create state
        state = GuidanceState(
            missile_pos=m_pos,
            missile_vel=m_vel,
            missile_accel=np.zeros(3),
            target_pos=t_pos,
            target_vel=t_vel,
            dt=dt,
            time=t
        )
        
        # Compute guidance
        cmd = guidance.compute_command(state)
        
        # Simple integration (Euler)
        # Limit acceleration
        accel = np.clip(cmd.acceleration, -400, 400)
        
        # Add thrust in forward direction
        thrust_dir = m_vel / (np.linalg.norm(m_vel) + 1e-6)
        thrust = thrust_dir * 100.0  # Constant forward thrust
        
        total_accel = accel + thrust - np.array([0, 0, 9.81])  # Gravity
        
        m_vel = m_vel + total_accel * dt
        m_pos = m_pos + m_vel * dt
        
        # Ground check
        if m_pos[2] < 0:
            break
        
        missile_traj.append(m_pos.copy())
        t += dt
    
    return np.array(missile_traj), np.array(target_traj), t


def main():
    print("\n" + "="*60)
    print("🎯 PN GUIDANCE PARAMETER TUNING DEMO")
    print("="*60)
    print("\nThis demo shows how navigation constant N affects")
    print("missile trajectory for different guidance laws.")
    print("\nPress 'Simulate' to run with current parameters.\n")
    
    # Create default path
    path_config = PathConfig(
        path_type=PathType.SINUSOIDAL,
        start_position=np.array([8000, 0, 3000]),
        speed=300.0,
        amplitude_y=300.0,
        amplitude_z=100.0,
        frequency_y=0.2,
        frequency_z=0.15,
        duration=40.0
    )
    path_gen = PathGenerator(path_config)
    
    # Create figure
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("PN Guidance Parameter Tuning", fontsize=14)
    
    # 3D trajectory plot
    ax_3d = fig.add_subplot(121, projection='3d')
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    ax_3d.set_title("3D Trajectories")
    
    # Results plot
    ax_results = fig.add_subplot(122)
    ax_results.set_xlabel("Time (s)")
    ax_results.set_ylabel("Distance (m)")
    ax_results.set_title("Intercept Distance over Time")
    
    plt.tight_layout(rect=[0.15, 0.1, 1, 0.95])
    
    # Storage for lines
    lines = {'missile': None, 'target': None, 'distance': None}
    
    # Current params
    current_params = {
        'N': 4.0,
        'guidance': 'ppn',
        'Kdc': 1.1,
        'Ka': 4.5
    }
    
    def update_plot():
        """Run simulation and update plot."""
        # Create guidance
        law_map = {'ppn': GuidanceLaw.PPN, 'apn': GuidanceLaw.APN, 
                   'tpn': GuidanceLaw.TPN, 'zem': GuidanceLaw.ZEM}
        
        params = PNGuidanceParams(
            N=current_params['N'],
            guidance_law=law_map[current_params['guidance']],
            Kdc=current_params['Kdc'],
            Ka=current_params['Ka']
        )
        guidance = PNGuidance(params)
        
        # Run simulation
        m_traj, t_traj, final_time = simulate_intercept(guidance, path_gen)
        
        # Compute distances
        min_len = min(len(m_traj), len(t_traj))
        distances = [np.linalg.norm(m_traj[i] - t_traj[i]) for i in range(min_len)]
        times = np.arange(len(distances)) * 0.01
        
        # Clear previous
        ax_3d.clear()
        ax_results.clear()
        
        # Plot trajectories
        ax_3d.plot(m_traj[:, 0], m_traj[:, 1], m_traj[:, 2], 'b-', linewidth=2, label='Missile')
        ax_3d.plot(t_traj[:, 0], t_traj[:, 1], t_traj[:, 2], 'r-', linewidth=2, label='UAV')
        ax_3d.scatter([0], [0], [0], color='green', s=100, marker='*', label='Origin')
        ax_3d.scatter([m_traj[-1, 0]], [m_traj[-1, 1]], [m_traj[-1, 2]], color='blue', s=100, marker='o')
        ax_3d.scatter([t_traj[-1, 0]], [t_traj[-1, 1]], [t_traj[-1, 2]], color='red', s=100, marker='o')
        ax_3d.legend()
        ax_3d.set_xlabel("X (m)")
        ax_3d.set_ylabel("Y (m)")
        ax_3d.set_zlabel("Z (m)")
        ax_3d.set_title(f"3D Trajectories - {current_params['guidance'].upper()}, N={current_params['N']:.1f}")
        
        # Plot distance
        ax_results.plot(times, distances, 'g-', linewidth=2)
        ax_results.axhline(y=15, color='r', linestyle='--', label='Intercept threshold')
        ax_results.set_xlabel("Time (s)")
        ax_results.set_ylabel("Distance (m)")
        final_dist = distances[-1] if distances else 0
        intercept = "✓ INTERCEPT" if final_dist < 15 else "✗ MISS"
        ax_results.set_title(f"Distance: {final_dist:.1f}m - {intercept}")
        ax_results.legend()
        ax_results.grid(True, alpha=0.3)
        
        fig.canvas.draw_idle()
        
        print(f"  Final distance: {final_dist:.1f}m at t={final_time:.2f}s")
    
    # Sliders
    ax_n = plt.axes([0.03, 0.7, 0.08, 0.03])
    slider_n = Slider(ax_n, 'N', 2.0, 8.0, valinit=4.0)
    
    ax_kdc = plt.axes([0.03, 0.6, 0.08, 0.03])
    slider_kdc = Slider(ax_kdc, 'Kdc', 0.5, 2.0, valinit=1.1)
    
    ax_ka = plt.axes([0.03, 0.5, 0.08, 0.03])
    slider_ka = Slider(ax_ka, 'Ka', 1.0, 10.0, valinit=4.5)
    
    def on_n_change(val):
        current_params['N'] = val
    def on_kdc_change(val):
        current_params['Kdc'] = val
    def on_ka_change(val):
        current_params['Ka'] = val
    
    slider_n.on_changed(on_n_change)
    slider_kdc.on_changed(on_kdc_change)
    slider_ka.on_changed(on_ka_change)
    
    # Radio buttons for guidance type
    ax_guidance = plt.axes([0.03, 0.25, 0.08, 0.15])
    radio = RadioButtons(ax_guidance, ['ppn', 'apn', 'tpn', 'zem'])
    
    def on_guidance_change(label):
        current_params['guidance'] = label
        print(f"\nSwitched to {label.upper()} guidance")
    
    radio.on_clicked(on_guidance_change)
    
    # Simulate button
    from matplotlib.widgets import Button
    ax_simulate = plt.axes([0.03, 0.15, 0.08, 0.05])
    btn_simulate = Button(ax_simulate, 'Simulate')
    btn_simulate.on_clicked(lambda e: update_plot())
    
    # Initial plot
    update_plot()
    
    plt.show()


if __name__ == "__main__":
    main()
