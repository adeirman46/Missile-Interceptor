"""
Interactive Path Drawer

Provides a GUI for drawing custom UAV flight paths.
Uses Matplotlib for interactive point placement and visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional, Callable
from pathlib import Path

from .path_types import PathConfig, PathType, InterpolationType
from .path_generator import PathGenerator
from .path_io import save_path


class PathDrawer:
    """
    Interactive path drawing tool.
    
    Usage:
        drawer = PathDrawer()
        drawer.run()  # Opens interactive window
        
        # After drawing, get the path config
        config = drawer.get_config()
        
        # Or save directly
        drawer.save("my_path.yaml")
    """
    
    def __init__(
        self,
        default_altitude: float = 3000.0,
        speed: float = 300.0,
        bounds: tuple = ((-2000, 20000), (-10000, 10000), (0, 10000))
    ):
        """
        Initialize path drawer.
        
        Args:
            default_altitude: Default Z altitude for new points
            speed: Default UAV speed in m/s
            bounds: ((xmin, xmax), (ymin, ymax), (zmin, zmax)) for drawing area
        """
        self.default_altitude = default_altitude
        self.speed = speed
        self.bounds = bounds
        
        # Waypoints
        self.waypoints: List[np.ndarray] = []
        self.selected_idx: Optional[int] = None
        
        # State
        self.current_mode = 'add'  # 'add', 'move', 'delete', 'altitude'
        self.interpolation = InterpolationType.CUBIC_SPLINE
        self.loop = False
        self.name = "custom_path"
        
        # Figure and axes
        self.fig = None
        self.ax_2d = None
        self.ax_3d = None
        
        # Interactive elements
        self.scatter_2d = None
        self.line_2d = None
        self.scatter_3d = None
        self.line_3d = None
        
        # Callbacks
        self._on_save_callback: Optional[Callable] = None
    
    def run(self):
        """
        Launch the interactive drawing interface.
        """
        self._setup_figure()
        self._setup_widgets()
        self._connect_events()
        self._update_plot()
        
        plt.show()
    
    def _setup_figure(self):
        """Set up the matplotlib figure."""
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.suptitle("UAV Path Drawer - Click to add waypoints", fontsize=14)
        
        # 2D view (top-down) - left panel
        self.ax_2d = self.fig.add_subplot(121)
        self.ax_2d.set_xlabel("X (m)")
        self.ax_2d.set_ylabel("Y (m)")
        self.ax_2d.set_title("Top View (X-Y)")
        self.ax_2d.set_xlim(self.bounds[0])
        self.ax_2d.set_ylim(self.bounds[1])
        self.ax_2d.grid(True, alpha=0.3)
        self.ax_2d.set_aspect('equal')
        
        # Add origin marker
        self.ax_2d.plot(0, 0, 'r*', markersize=15, label='Origin (Missile)')
        self.ax_2d.legend(loc='upper right')
        
        # 3D view - right panel
        self.ax_3d = self.fig.add_subplot(122, projection='3d')
        self.ax_3d.set_xlabel("X (m)")
        self.ax_3d.set_ylabel("Y (m)")
        self.ax_3d.set_zlabel("Z (m)")
        self.ax_3d.set_title("3D View")
        self.ax_3d.set_xlim(self.bounds[0])
        self.ax_3d.set_ylim(self.bounds[1])
        self.ax_3d.set_zlim(self.bounds[2])
        
        # Add ground plane
        xx, yy = np.meshgrid(
            np.linspace(self.bounds[0][0], self.bounds[0][1], 2),
            np.linspace(self.bounds[1][0], self.bounds[1][1], 2)
        )
        self.ax_3d.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.1, color='green')
        
        plt.tight_layout()
    
    def _setup_widgets(self):
        """Set up control widgets."""
        # Mode radio buttons
        ax_mode = plt.axes([0.02, 0.7, 0.1, 0.15])
        self.radio_mode = RadioButtons(ax_mode, ['Add', 'Move', 'Delete'])
        self.radio_mode.on_clicked(self._on_mode_change)
        
        # Altitude slider
        ax_alt = plt.axes([0.02, 0.55, 0.1, 0.03])
        self.slider_alt = Slider(ax_alt, 'Alt', 0, 10000, valinit=self.default_altitude)
        self.slider_alt.on_changed(self._on_altitude_change)
        
        # Speed slider
        ax_speed = plt.axes([0.02, 0.48, 0.1, 0.03])
        self.slider_speed = Slider(ax_speed, 'Speed', 50, 1000, valinit=self.speed)
        self.slider_speed.on_changed(self._on_speed_change)
        
        # Buttons
        ax_clear = plt.axes([0.02, 0.35, 0.08, 0.05])
        self.btn_clear = Button(ax_clear, 'Clear')
        self.btn_clear.on_clicked(self._on_clear)
        
        ax_save = plt.axes([0.02, 0.28, 0.08, 0.05])
        self.btn_save = Button(ax_save, 'Save')
        self.btn_save.on_clicked(self._on_save)
        
        ax_preview = plt.axes([0.02, 0.21, 0.08, 0.05])
        self.btn_preview = Button(ax_preview, 'Preview')
        self.btn_preview.on_clicked(self._on_preview)
        
        ax_undo = plt.axes([0.02, 0.14, 0.08, 0.05])
        self.btn_undo = Button(ax_undo, 'Undo')
        self.btn_undo.on_clicked(self._on_undo)
        
        # Loop toggle
        ax_loop = plt.axes([0.02, 0.07, 0.08, 0.05])
        self.btn_loop = Button(ax_loop, 'Loop: Off')
        self.btn_loop.on_clicked(self._on_toggle_loop)

        # Run button (Green)
        ax_run = plt.axes([0.13, 0.28, 0.08, 0.05])
        self.btn_run = Button(ax_run, 'Run Sim', color='lightgreen', hovercolor='lime')
        self.btn_run.on_clicked(self._on_run)
    
    def _connect_events(self):
        """Connect mouse/keyboard events."""
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self._on_release)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
    
    def _on_mode_change(self, label):
        """Handle mode change."""
        self.current_mode = label.lower()
        self.selected_idx = None
        self._update_plot()
    
    def _on_altitude_change(self, val):
        """Handle altitude slider change."""
        self.default_altitude = val
        # Update selected point altitude if any
        if self.selected_idx is not None and self.current_mode == 'move':
            self.waypoints[self.selected_idx][2] = val
            self._update_plot()
    
    def _on_speed_change(self, val):
        """Handle speed slider change."""
        self.speed = val
    
    def _on_clear(self, event):
        """Clear all waypoints."""
        self.waypoints = []
        self.selected_idx = None
        self._update_plot()
    
    def _on_undo(self, event):
        """Remove last waypoint."""
        if self.waypoints:
            self.waypoints.pop()
            self._update_plot()
    
    def _on_toggle_loop(self, event):
        """Toggle loop mode."""
        self.loop = not self.loop
        self.btn_loop.label.set_text(f"Loop: {'On' if self.loop else 'Off'}")
        self._update_plot()
    
    def _on_save(self, event):
        """Save the path to file."""
        if len(self.waypoints) < 2:
            print("Need at least 2 waypoints to save!")
            return
        
        # Open file dialog
        import tkinter as tk
        from tkinter import filedialog
        
        root = tk.Tk()
        root.withdraw()
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".yaml",
            filetypes=[("YAML files", "*.yaml"), ("All files", "*.*")],
            initialfile=f"{self.name}.yaml"
        )
        
        root.destroy()
        
        if filepath:
            config = self.get_config()
            save_path(config, filepath)
            print(f"Path saved to: {filepath}")
            
            if self._on_save_callback:
                self._on_save_callback(config, filepath)
                
    def _on_run(self, event):
        """Save and close to run simulation."""
        if len(self.waypoints) < 2:
            print("Need at least 2 waypoints to run!")
            return
            
        # Default save path
        filepath = "paths/drawn_path.yaml"
        config = self.get_config()
        save_path(config, filepath)
        print(f"Path saved to: {filepath}")
        
        if self._on_save_callback:
            self._on_save_callback(config, filepath)
            
        print("🚀 Starting simulation...")
        plt.close(self.fig)
    
    def _on_preview(self, event):
        """Preview the interpolated path."""
        if len(self.waypoints) < 2:
            print("Need at least 2 waypoints to preview!")
            return
        
        config = self.get_config()
        generator = PathGenerator(config)
        
        # Generate smooth trajectory
        trajectory = generator.get_trajectory(dt=0.5)
        positions = np.array([p.position for p in trajectory])
        
        # Clear previous preview lines if any
        for line in self.ax_3d.lines[:]:
            if line.get_label() == '_preview':
                line.remove()
        for line in self.ax_2d.lines[:]:
            if line.get_label() == '_preview':
                line.remove()
        
        # Plot preview
        self.ax_2d.plot(positions[:, 0], positions[:, 1], 
                       'g-', linewidth=2, alpha=0.7, label='_preview')
        self.ax_3d.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                       'g-', linewidth=2, alpha=0.7, label='_preview')
        
        self.fig.canvas.draw_idle()
    
    def _on_click(self, event):
        """Handle mouse click."""
        # Only respond to clicks in the 2D axis
        if event.inaxes != self.ax_2d:
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        if self.current_mode == 'add':
            # Add new waypoint
            wp = np.array([x, y, self.default_altitude])
            self.waypoints.append(wp)
            self._update_plot()
            
        elif self.current_mode == 'move':
            # Select nearest waypoint
            if self.waypoints:
                dists = [np.linalg.norm(np.array([x, y]) - wp[:2]) for wp in self.waypoints]
                nearest = np.argmin(dists)
                if dists[nearest] < 500:  # Selection threshold
                    self.selected_idx = nearest
                    self._update_plot()
                    
        elif self.current_mode == 'delete':
            # Delete nearest waypoint
            if self.waypoints:
                dists = [np.linalg.norm(np.array([x, y]) - wp[:2]) for wp in self.waypoints]
                nearest = np.argmin(dists)
                if dists[nearest] < 500:
                    self.waypoints.pop(nearest)
                    self._update_plot()
    
    def _on_motion(self, event):
        """Handle mouse motion for dragging."""
        if self.current_mode != 'move' or self.selected_idx is None:
            return
        
        if event.inaxes != self.ax_2d:
            return
        
        if event.button != 1:  # Left button
            return
        
        x, y = event.xdata, event.ydata
        if x is not None and y is not None:
            self.waypoints[self.selected_idx][0] = x
            self.waypoints[self.selected_idx][1] = y
            self._update_plot()
    
    def _on_release(self, event):
        """Handle mouse release."""
        if self.current_mode == 'move':
            # Keep selected for altitude adjustment
            pass
    
    def _on_key(self, event):
        """Handle keyboard input."""
        if event.key == 'escape':
            self.selected_idx = None
            self._update_plot()
        elif event.key == 'delete' and self.selected_idx is not None:
            self.waypoints.pop(self.selected_idx)
            self.selected_idx = None
            self._update_plot()
        elif event.key == 'up' and self.selected_idx is not None:
            self.waypoints[self.selected_idx][2] += 100
            self._update_plot()
        elif event.key == 'down' and self.selected_idx is not None:
            self.waypoints[self.selected_idx][2] = max(0, self.waypoints[self.selected_idx][2] - 100)
            self._update_plot()
    
    def _update_plot(self):
        """Update the visualization."""
        # Clear previous markers
        if self.scatter_2d:
            self.scatter_2d.remove()
        if self.line_2d:
            self.line_2d.remove()
        if self.scatter_3d:
            self.scatter_3d.remove()
        if self.line_3d:
            self.line_3d.remove()
        
        self.scatter_2d = None
        self.line_2d = None
        self.scatter_3d = None
        self.line_3d = None
        
        if not self.waypoints:
            self.fig.canvas.draw_idle()
            return
        
        # Convert to array
        wps = np.array(self.waypoints)
        
        # 2D scatter
        colors = ['red' if i == self.selected_idx else 'blue' for i in range(len(wps))]
        sizes = [150 if i == self.selected_idx else 80 for i in range(len(wps))]
        self.scatter_2d = self.ax_2d.scatter(wps[:, 0], wps[:, 1], c=colors, s=sizes, zorder=5)
        
        # 2D line
        if len(wps) > 1:
            if self.loop:
                wps_loop = np.vstack([wps, wps[0:1]])
                self.line_2d, = self.ax_2d.plot(wps_loop[:, 0], wps_loop[:, 1], 'b-', linewidth=1.5, alpha=0.5)
            else:
                self.line_2d, = self.ax_2d.plot(wps[:, 0], wps[:, 1], 'b-', linewidth=1.5, alpha=0.5)
        
        # 3D scatter
        self.scatter_3d = self.ax_3d.scatter(wps[:, 0], wps[:, 1], wps[:, 2], c=colors, s=sizes, zorder=5)
        
        # 3D line
        if len(wps) > 1:
            if self.loop:
                wps_loop = np.vstack([wps, wps[0:1]])
                self.line_3d, = self.ax_3d.plot(wps_loop[:, 0], wps_loop[:, 1], wps_loop[:, 2], 'b-', linewidth=1.5, alpha=0.5)
            else:
                self.line_3d, = self.ax_3d.plot(wps[:, 0], wps[:, 1], wps[:, 2], 'b-', linewidth=1.5, alpha=0.5)
        
        # Update title with point count
        self.fig.suptitle(f"UAV Path Drawer - {len(wps)} waypoints | Mode: {self.current_mode.upper()}", fontsize=14)
        
        self.fig.canvas.draw_idle()
    
    def get_config(self) -> PathConfig:
        """
        Get the current path as a PathConfig.
        
        Returns:
            PathConfig with the drawn waypoints
        """
        if len(self.waypoints) < 2:
            raise ValueError("Path must have at least 2 waypoints")
        
        return PathConfig(
            path_type=PathType.CUSTOM_WAYPOINTS,
            name=self.name,
            waypoints=[wp.copy() for wp in self.waypoints],
            start_position=self.waypoints[0].copy(),
            speed=self.speed,
            interpolation=self.interpolation,
            loop=self.loop,
            duration=self._estimate_duration()
        )
    
    def _estimate_duration(self) -> float:
        """Estimate path duration based on waypoints and speed."""
        if len(self.waypoints) < 2:
            return 0.0
        
        total_distance = 0.0
        for i in range(1, len(self.waypoints)):
            total_distance += np.linalg.norm(self.waypoints[i] - self.waypoints[i-1])
        
        if self.loop:
            total_distance += np.linalg.norm(self.waypoints[0] - self.waypoints[-1])
        
        return total_distance / self.speed
    
    def set_waypoints(self, waypoints: List[np.ndarray]):
        """Set waypoints programmatically."""
        self.waypoints = [np.array(wp, dtype=np.float64) for wp in waypoints]
        if self.fig:
            self._update_plot()
    
    def set_save_callback(self, callback: Callable):
        """Set callback for when path is saved."""
        self._on_save_callback = callback


def draw_path(output_file: Optional[str] = None, **kwargs) -> Optional[PathConfig]:
    """
    Launch interactive path drawer.
    
    Args:
        output_file: If specified, save path to this file on completion
        **kwargs: Additional arguments for PathDrawer
        
    Returns:
        PathConfig if path was drawn, None if cancelled
    """
    drawer = PathDrawer(**kwargs)
    
    result = [None]
    
    if output_file:
        def on_save(config, filepath):
            result[0] = config
        drawer.set_save_callback(on_save)
    
    drawer.run()
    
    # Try to get config even if not explicitly saved
    if result[0] is None and len(drawer.waypoints) >= 2:
        result[0] = drawer.get_config()
        if output_file:
            save_path(result[0], output_file)
    
    return result[0]


if __name__ == "__main__":
    # Demo mode
    print("Launching Path Drawer...")
    print("Instructions:")
    print("  - Click in the 2D view to add waypoints")
    print("  - Use mode buttons to switch between Add/Move/Delete")
    print("  - Use altitude slider to set Z height for new points")
    print("  - Arrow keys Up/Down to adjust selected point altitude")
    print("  - Press 'Preview' to see interpolated path")
    print("  - Press 'Save' to export to YAML file")
    
    draw_path()
