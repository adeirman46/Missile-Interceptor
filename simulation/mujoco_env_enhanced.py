"""
Enhanced MuJoCo Environment for Missile Guidance

Features:
- Integration with tunable PN guidance module
- Custom UAV path following
- Multiple guidance law selection (PPN, APN, TPN, ZEM)
- Configurable parameters at runtime
- Support for RL training with Gymnasium interface
"""

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union
from dataclasses import dataclass
import os
import sys
import time

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from guidance import PNGuidance, PNGuidanceParams, GuidanceLaw
from guidance.guidance_interface import GuidanceState, GuidanceCommand
from paths import PathGenerator, PathConfig, PathType


@dataclass
class SimConfig:
    """Configuration for the simulation environment."""
    # Physics
    timestep: float = 0.001
    frame_skip: int = 10
    
    # Engagement
    max_episode_steps: int = 5000
    intercept_distance: float = 50.0  # Increased for high-speed engagement
    
    # Missile
    missile_initial_pos: np.ndarray = None
    missile_initial_vel: np.ndarray = None
    missile_max_thrust: float = 50000.0  # N (increased for faster acceleration)
    missile_mass: float = 200.0  # kg (lighter for better acceleration)
    missile_fuel: float = 60.0  # seconds of fuel
    
    # Guidance
    guidance_type: str = "ppn"  # ppn, apn, tpn, zem
    navigation_constant: float = 4.0
    
    # UAV/Target
    uav_path_config: Optional[PathConfig] = None
    randomize_target: bool = True
    
    # Rendering
    render_mode: Optional[str] = None
    visualization_mode: bool = False
    
    def __post_init__(self):
        if self.missile_initial_pos is None:
            self.missile_initial_pos = np.array([0.0, 0.0, 1500.0])  # Higher altitude start
        if self.missile_initial_vel is None:
            self.missile_initial_vel = np.array([500.0, 0.0, 50.0])  # Fast initial velocity toward target


class MissileGuidanceEnv(gym.Env):
    """
    Enhanced Gymnasium environment for missile guidance with custom paths.
    
    Features:
    - Tunable PN guidance with exposed parameters
    - Custom UAV path following
    - Multiple guidance law selection
    - RL-compatible observation and action spaces
    
    Observation Space (36 dimensions):
        - Missile position (3)
        - Missile velocity (3)
        - Missile orientation quaternion (4)
        - Missile angular velocity (3)
        - Target position (3)
        - Target velocity (3)
        - Relative position (3)
        - Predicted intercept point (3)
        - LOS rate (3)
        - Time to intercept (1)
        - Distance (1)
        - Closing velocity (1)
        - Time normalized (1)
        - Fuel remaining (1)
        - Guidance command (3)
    
    Action Space (4 dimensions):
        - Main thrust (0-1)
        - Lateral thrust Y (-1 to 1)
        - Lateral thrust Z (-1 to 1)
        - Override factor (-1 to 1): blend between PN guidance and RL
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    # Frame time for real-time rendering
    _frame_time = 1.0 / 30.0
    
    def __init__(
        self,
        config: Optional[SimConfig] = None,
        render_mode: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the missile guidance environment.
        
        Args:
            config: Simulation configuration
            render_mode: 'human' for visualization, 'rgb_array' for image observations
            **kwargs: Override config parameters
        """
        super().__init__()
        
        # Merge config with kwargs
        self.config = config or SimConfig()
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        self.render_mode = render_mode or self.config.render_mode
        
        # Load MuJoCo model
        model_path = self._get_model_path()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        
        self.dt = self.model.opt.timestep
        self.frame_skip = self.config.frame_skip
        
        # Body IDs
        self.interceptor_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "interceptor_missile"
        )
        self.target_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target_missile"
        )
        
        # Initialize guidance
        self._setup_guidance()
        
        # Initialize UAV path generator
        self.path_generator: Optional[PathGenerator] = None
        if self.config.uav_path_config is not None:
            self.path_generator = PathGenerator(self.config.uav_path_config)
        
        # State
        self.steps = 0
        self.sim_time = 0.0
        self.initial_fuel = self.config.missile_fuel
        self.fuel_remaining = self.initial_fuel
        
        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0, -1.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # Rendering
        self.viewer = None
        self.renderer = None
        
        # Previous state for rewards
        self.prev_distance = None
        self.prev_intercept_error = None
    
    def _get_model_path(self) -> Path:
        """Find the MuJoCo model file."""
        possible_paths = [
            Path(__file__).parent.parent / "models" / "mujoco" / "arena.xml",
            Path(os.path.expanduser("~/Missile-Guidance/models/mujoco/arena.xml")),
            Path(os.path.expanduser("~/Missile_Interceptor/models/mujoco/arena.xml")),
        ]
        for path in possible_paths:
            if path.exists():
                return path
        
        # Create a basic arena if none exists
        return self._create_default_arena()
    
    def _create_default_arena(self) -> Path:
        """Create a default MuJoCo arena file."""
        arena_dir = Path(__file__).parent.parent / "models" / "mujoco"
        arena_dir.mkdir(parents=True, exist_ok=True)
        arena_path = arena_dir / "arena.xml"
        
        arena_xml = '''<?xml version="1.0" encoding="utf-8"?>
<mujoco model="missile_arena">
    <compiler angle="radian" coordinate="local"/>
    
    <option timestep="0.001" gravity="0 0 -9.81" integrator="RK4">
        <flag warmstart="enable"/>
    </option>
    
    <visual>
        <headlight ambient="0.3 0.3 0.3" diffuse="0.8 0.8 0.8"/>
        <quality shadowsize="4096"/>
    </visual>
    
    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0.1 0.2 0.4" width="512" height="512"/>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.3 0.4 0.3" rgb2="0.2 0.3 0.2" width="512" height="512"/>
        <material name="ground" texture="grid" texrepeat="100 100" reflectance="0.1"/>
        <material name="missile_red" rgba="0.9 0.2 0.1 1"/>
        <material name="missile_blue" rgba="0.1 0.3 0.9 1"/>
        <material name="fin" rgba="0.4 0.4 0.4 1"/>
        <material name="nose_red" rgba="1 0.5 0 1"/>
        <material name="nose_blue" rgba="0.2 0.6 1 1"/>
    </asset>
    
    <worldbody>
        <geom name="ground" type="plane" size="50000 50000 1" material="ground"/>
        <light name="sun" directional="true" pos="0 0 10000" dir="0.3 0.2 -1" diffuse="1 1 1"/>
        
        <!-- Target UAV (RED) -->
        <body name="target_missile" pos="10000 0 5000">
            <joint name="target_joint" type="free"/>
            <geom name="target_body" type="cylinder" size="0.3 2.5" material="missile_red" mass="500"/>
            <geom name="target_nose" type="capsule" size="0.25" fromto="0 0 2.5 0 0 3.5" material="nose_red"/>
            <geom type="box" size="0.6 0.02 0.4" pos="0 0.3 -1.5" material="fin"/>
            <geom type="box" size="0.6 0.02 0.4" pos="0 -0.3 -1.5" material="fin"/>
            <geom type="box" size="0.02 0.6 0.4" pos="0.3 0 -1.5" material="fin"/>
            <geom type="box" size="0.02 0.6 0.4" pos="-0.3 0 -1.5" material="fin"/>
        </body>
        
        <!-- Interceptor Missile (BLUE) -->
        <body name="interceptor_missile" pos="0 0 100">
            <joint name="interceptor_joint" type="free"/>
            <geom name="interceptor_body" type="cylinder" size="0.25 2.0" material="missile_blue" mass="300"/>
            <geom name="interceptor_nose" type="capsule" size="0.2" fromto="0 0 2.0 0 0 3.0" material="nose_blue"/>
            <geom name="fin1" type="box" size="0.5 0.015 0.35" pos="0 0.25 -1.2" material="fin"/>
            <geom name="fin2" type="box" size="0.5 0.015 0.35" pos="0 -0.25 -1.2" material="fin"/>
            <geom name="fin3" type="box" size="0.015 0.5 0.35" pos="0.25 0 -1.2" material="fin"/>
            <geom name="fin4" type="box" size="0.015 0.5 0.35" pos="-0.25 0 -1.2" material="fin"/>
            <camera name="seeker_cam" pos="0 0 2.8" xyaxes="0 -1 0 0 0 1" fovy="30"/>
        </body>
        
        <camera name="tracking_cam" mode="targetbody" target="interceptor_missile" pos="0 -100 50"/>
    </worldbody>
    
    <actuator>
        <general name="main_thrust" joint="interceptor_joint" gear="1 0 0 0 0 0" ctrlrange="0 35000"/>
        <position name="fin_pitch_up" joint="interceptor_joint" gear="0 0 0 0 1 0" kp="100" ctrlrange="-0.8 0.8"/>
        <position name="fin_pitch_down" joint="interceptor_joint" gear="0 0 0 0 1 0" kp="100" ctrlrange="-0.8 0.8"/>
        <position name="fin_yaw_left" joint="interceptor_joint" gear="0 0 0 0 0 1" kp="100" ctrlrange="-0.8 0.8"/>
        <position name="fin_yaw_right" joint="interceptor_joint" gear="0 0 0 0 0 1" kp="100" ctrlrange="-0.8 0.8"/>
    </actuator>
</mujoco>
'''
        with open(arena_path, 'w') as f:
            f.write(arena_xml)
        
        return arena_path
    
    def _setup_guidance(self):
        """Initialize the PN guidance system."""
        law_map = {
            'ppn': GuidanceLaw.PPN,
            'apn': GuidanceLaw.APN,
            'tpn': GuidanceLaw.TPN,
            'zem': GuidanceLaw.ZEM
        }
        
        guidance_law = law_map.get(
            self.config.guidance_type.lower(), 
            GuidanceLaw.PPN
        )
        
        params = PNGuidanceParams(
            N=self.config.navigation_constant,
            guidance_law=guidance_law
        )
        
        self.guidance = PNGuidance(params)
    
    def set_guidance_parameters(self, **kwargs):
        """
        Update guidance parameters at runtime.
        
        Args:
            **kwargs: Parameters to update (N, Kdc, Ka, Ki, Kr, guidance_law, etc.)
        """
        self.guidance.set_parameters(**kwargs)
    
    def get_guidance_parameters(self) -> dict:
        """Get current guidance parameters."""
        return self.guidance.get_parameters()
    
    def set_uav_path(self, config: Union[PathConfig, str, Path]):
        """
        Set the UAV path.
        
        Args:
            config: PathConfig, path to YAML file, or preset name
        """
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            if config_path.exists():
                from paths import load_path
                config = load_path(config_path)
            else:
                # Try as preset name
                from paths.path_types import get_preset_path
                config = get_preset_path(str(config))
        
        self.config.uav_path_config = config
        self.path_generator = PathGenerator(config)
    
    def _get_missile_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get interceptor missile state."""
        pos = self.data.xpos[self.interceptor_body_id].copy()
        quat = self.data.xquat[self.interceptor_body_id].copy()
        
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "interceptor_joint")
        qvel_start = self.model.jnt_dofadr[jnt_id]
        
        vel = self.data.qvel[qvel_start:qvel_start+3].copy()
        angvel = self.data.qvel[qvel_start+3:qvel_start+6].copy()
        
        return pos, vel, quat, angvel
    
    def _get_target_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get target UAV state."""
        pos = self.data.xpos[self.target_body_id].copy()
        
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_joint")
        qvel_start = self.model.jnt_dofadr[jnt_id]
        vel = self.data.qvel[qvel_start:qvel_start+3].copy()
        
        return pos, vel
    
    def _set_missile_state(self, position: np.ndarray, velocity: np.ndarray, orientation: Optional[np.ndarray] = None):
        """Set interceptor missile state."""
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "interceptor_joint")
        qpos_start = self.model.jnt_qposadr[jnt_id]
        qvel_start = self.model.jnt_dofadr[jnt_id]
        
        self.data.qpos[qpos_start:qpos_start+3] = position
        self.data.qpos[qpos_start+3:qpos_start+7] = orientation if orientation is not None else [0.866, 0, 0.5, 0]
        self.data.qvel[qvel_start:qvel_start+3] = velocity
        self.data.qvel[qvel_start+3:qvel_start+6] = [0, 0, 0]
    
    def _set_target_state(self, position: np.ndarray, velocity: np.ndarray):
        """Set target UAV state."""
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_joint")
        qpos_start = self.model.jnt_qposadr[jnt_id]
        qvel_start = self.model.jnt_dofadr[jnt_id]
        
        self.data.qpos[qpos_start:qpos_start+3] = position
        self.data.qpos[qpos_start+3:qpos_start+7] = [1, 0, 0, 0]
        self.data.qvel[qvel_start:qvel_start+3] = velocity
        self.data.qvel[qvel_start+3:qvel_start+6] = [0, 0, 0]
    
    def _apply_uav_path(self):
        """Apply UAV path at current time."""
        if self.path_generator is None:
            # Default random evasive behavior
            self._apply_random_evasive()
            return
        
        # Get path point at current time
        point = self.path_generator.get_point(self.sim_time)
        
        # Set target state
        self._set_target_state(point.position, point.velocity)
        
        # Apply forces to maintain velocity
        target_pos, target_vel = self._get_target_state()
        vel_error = point.velocity - target_vel
        force = vel_error * 1000  # P controller
        
        self.data.xfrc_applied[self.target_body_id, :3] = force
    
    def _apply_random_evasive(self):
        """Apply random evasive maneuvers to target."""
        target_pos, target_vel = self._get_target_state()
        
        # Simple random forces
        random_force = np.random.randn(3) * 5000
        
        # Tendency toward origin
        to_origin = -target_pos / (np.linalg.norm(target_pos) + 1)
        homing_force = to_origin * 20000
        
        # Altitude maintenance
        alt_force = np.array([0, 0, 0])
        if target_pos[2] < 1000:
            alt_force[2] = 30000
        elif target_pos[2] > 15000:
            alt_force[2] = -20000
        
        total_force = random_force + homing_force + alt_force
        self.data.xfrc_applied[self.target_body_id, :3] = total_force
    
    def _compute_guidance_command(self) -> GuidanceCommand:
        """Compute PN guidance command."""
        m_pos, m_vel, m_quat, m_angvel = self._get_missile_state()
        t_pos, t_vel = self._get_target_state()
        
        state = GuidanceState(
            missile_pos=m_pos,
            missile_vel=m_vel,
            missile_accel=np.zeros(3),  # Could track this
            target_pos=t_pos,
            target_vel=t_vel,
            dt=self.dt * self.frame_skip,
            time=self.sim_time
        )
        
        return self.guidance.compute_command(state)
    
    def _apply_action(self, action: np.ndarray):
        """Apply RL action with PN guidance blending."""
        main_thrust = action[0]
        lateral_y = action[1]
        lateral_z = action[2]
        override = action[3]  # -1 = pure PN, 1 = pure RL
        
        # Get PN guidance command
        pn_command = self._compute_guidance_command()
        
        # Blend PN with RL override
        blend = (override + 1) / 2  # Convert to 0-1  
        
        m_pos, m_vel, m_quat, _ = self._get_missile_state()
        t_pos, t_vel = self._get_target_state()
        
        # DEBUG PRINT (TEMPORARY - ROUND 2)
        if self.steps % 100 == 0:
            print(f"Step {self.steps}:")
            print(f"  PN Accel: {pn_command.acceleration}")
            print(f"  M Pos: {m_pos}, T Pos: {t_pos}")
            
            # Re-calculate vector components for debug
            to_target = t_pos - m_pos
            dist = np.linalg.norm(to_target)
            los = to_target / dist
            rel_vel = t_vel - m_vel
            closing = -np.dot(rel_vel, los)
            
            print(f"  Rel Vel: {rel_vel}")
            print(f"  LOS Unit: {los}")
            print(f"  Closing: {closing:.1f}")
            
            # Check Z component specifically
            vel_along = np.dot(rel_vel, los) * los
            vel_perp = rel_vel - vel_along
            print(f"  Vel Perp: {vel_perp}")
            print(f"  Sim Dist: {dist:.1f}")
        
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_quat([m_quat[1], m_quat[2], m_quat[3], m_quat[0]])
        rot_matrix = rot.as_matrix()
        
        body_x = rot_matrix[:, 0]  # Forward
        body_y = rot_matrix[:, 1]  # Right
        body_z = rot_matrix[:, 2]  # Up
        
        # ---- RL forces (for when blend > 0) ----
        rl_thrust = body_x * main_thrust * self.config.missile_max_thrust
        rl_lateral = body_y * lateral_y * 8000 + body_z * lateral_z * 8000
        rl_force = rl_thrust + rl_lateral
        
        # ---- Proportional Navigation guidance force ----
        # 
        # The PN guidance provides the LATERAL correction acceleration.
        # We also need a forward thrust component toward the intercept point.
        #
        
        # Get the PN acceleration command (this is the correction to maintain collision course)
        pn_accel = pn_command.acceleration.copy()
        
        # Convert PN acceleration to force
        pn_correction_force = pn_accel * self.config.missile_mass
        
        # Compute direction to target (Pure Pursuit for thrust baseline)
        to_target = t_pos - m_pos
        dist = np.linalg.norm(to_target)
        if dist > 10:
            intercept_dir = to_target / dist
        else:
            intercept_dir = np.array([1.0, 0.0, 0.0])
        
        # Limit downward thrust to prevent crashing
        if intercept_dir[2] < -0.3 and m_pos[2] < 500:
            intercept_dir[2] = max(intercept_dir[2], -0.1)
            intercept_dir = intercept_dir / (np.linalg.norm(intercept_dir) + 1e-6)
        
        # Forward thrust along intercept direction
        thrust_magnitude = main_thrust * self.config.missile_max_thrust
        forward_thrust = intercept_dir * thrust_magnitude
        
        # Combine forward thrust with PN lateral correction
        # The PN correction is the key to intercept - use full magnitude
        pn_force = forward_thrust + pn_correction_force
        
        # Gravity compensation
        gravity_comp = np.array([0, 0, self.config.missile_mass * 9.81])
        
        # Altitude protection - boost if too low
        if m_pos[2] < 300:
            gravity_comp[2] += self.config.missile_mass * 15
        if m_pos[2] < 150:
            gravity_comp[2] += self.config.missile_mass * 30
        
        # Blend forces
        final_force = (1 - blend) * pn_force + blend * rl_force
        
        # Apply strict clamping to prevent instability
        MAX_FORCE = 100000.0  # 100kN limit
        force_norm = np.linalg.norm(final_force)
        if force_norm > MAX_FORCE:
            final_force = (final_force / force_norm) * MAX_FORCE
            
        # Apply to missile body using qfrc_applied (Generalized Force)
        # This is more robust for free joints than xfrc_applied
        # Assuming interceptor_joint is the free joint for the missile
        joint_id = self.model.joint("interceptor_joint").id
        qvel_adr = self.model.jnt_dofadr[joint_id]
        
        # Apply global force to the 3 translational DOFs of the free joint
        self.data.qfrc_applied[qvel_adr:qvel_adr+3] = final_force
        
        # Fuel consumption
        thrust_mag = np.linalg.norm(final_force)
        if thrust_mag > 0 and self.fuel_remaining > 0:
            fuel_rate = thrust_mag / self.config.missile_max_thrust * 2.0
            fuel_used = fuel_rate * self.dt * self.frame_skip
            self.fuel_remaining = max(0, self.fuel_remaining - fuel_used)
        
        return pn_command
    
    def _get_observation(self) -> np.ndarray:
        """Build observation vector."""
        m_pos, m_vel, m_quat, m_angvel = self._get_missile_state()
        t_pos, t_vel = self._get_target_state()
        
        # Compute guidance for observation
        pn_command = self._compute_guidance_command()
        
        rel_pos = t_pos - m_pos
        distance = np.linalg.norm(rel_pos)
        
        rel_vel = t_vel - m_vel
        closing_vel = -np.dot(rel_vel, rel_pos / (distance + 1e-6)) if distance > 0 else 0
        
        # LOS rate vector
        los_unit = rel_pos / (distance + 1e-6)
        vel_perp = rel_vel - np.dot(rel_vel, los_unit) * los_unit
        los_rate_vec = vel_perp / (distance + 1e-6)
        
        time_norm = self.sim_time / 60.0
        fuel_norm = self.fuel_remaining / self.initial_fuel
        
        obs = np.concatenate([
            m_pos / 1000.0,                           # 3
            m_vel / 100.0,                            # 3
            m_quat,                                   # 4
            m_angvel,                                 # 3
            t_pos / 1000.0,                           # 3
            t_vel / 100.0,                            # 3
            rel_pos / 1000.0,                         # 3
            pn_command.predicted_intercept / 1000.0 if pn_command.predicted_intercept is not None else np.zeros(3),  # 3
            los_rate_vec,                             # 3
            [pn_command.time_to_intercept / 30.0],    # 1
            [distance / 1000.0],                      # 1
            [pn_command.closing_velocity / 100.0],    # 1
            [time_norm],                              # 1
            [fuel_norm],                              # 1
            pn_command.acceleration / 100.0           # 3
        ]).astype(np.float32)
        
        return obs
    
    def _check_termination(self) -> Tuple[bool, bool, dict]:
        """Check for episode termination."""
        m_pos, m_vel, _, _ = self._get_missile_state()
        t_pos, _ = self._get_target_state()
        
        distance = np.linalg.norm(t_pos - m_pos)
        info = {'distance': distance}
        
        terminated = False
        truncated = False
        
        # Intercept check
        if distance < self.config.intercept_distance:
            terminated = True
            info['intercept'] = True
        
        # Ground collision
        if m_pos[2] < 0:
            terminated = True
            info['crash'] = True
        
        # Target escaped
        if t_pos[0] < -5000:
            terminated = True
            info['escaped'] = True
        
        # Out of bounds
        if distance > 50000:
            terminated = True
            info['out_of_bounds'] = True
        
        # Max steps
        if self.steps >= self.config.max_episode_steps:
            truncated = True
            info['timeout'] = True
        
        return terminated, truncated, info
    
    def _compute_reward(self, info: dict) -> float:
        """Compute reward for RL training."""
        m_pos, m_vel, _, _ = self._get_missile_state()
        t_pos, t_vel = self._get_target_state()
        
        distance = info['distance']
        reward = 0.0
        
        # Distance reduction reward
        if self.prev_distance is not None:
            dist_reduction = self.prev_distance - distance
            reward += dist_reduction * 0.01
        self.prev_distance = distance
        
        # Intercept bonus
        if info.get('intercept'):
            reward += 200.0
        
        # Crash penalty
        if info.get('crash'):
            reward -= 100.0
        
        # Escape penalty
        if info.get('escaped'):
            reward -= 50.0
        
        # Time penalty
        reward -= 0.001
        
        return reward
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one environment step."""
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # Apply UAV path
        self._apply_uav_path()
        
        # Apply missile guidance/action
        self._apply_action(action)
        
        # Step physics
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        
        self.steps += 1
        self.sim_time += self.dt * self.frame_skip
        
        # Get observation
        obs = self._get_observation()
        
        # Check termination
        terminated, truncated, info = self._check_termination()
        
        # Compute reward
        reward = self._compute_reward(info)
        
        # Render if needed
        if self.render_mode == "human":
            self.render()
        
        return obs, reward, terminated, truncated, info
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        mujoco.mj_resetData(self.model, self.data)
        
        # Reset state
        self.steps = 0
        self.sim_time = 0.0
        self.fuel_remaining = self.initial_fuel
        self.prev_distance = None
        self.prev_intercept_error = None
        
        # Reset guidance
        self.guidance.reset()
        
        # Set initial missile state
        self._set_missile_state(
            self.config.missile_initial_pos.copy(),
            self.config.missile_initial_vel.copy()
        )
        
        # Set initial target state (from path or random)
        if self.path_generator:
            point = self.path_generator.get_point(0)
            self._set_target_state(point.position, point.velocity)
        else:
            # Random target
            if self.config.visualization_mode:
                dist = np.random.uniform(3000, 8000)
                height = np.random.uniform(1000, 3000)
                speed = np.random.uniform(150, 350)
            else:
                dist = np.random.uniform(20000, 40000)
                height = np.random.uniform(5000, 15000)
                speed = np.random.uniform(400, 800)
            
            angle = np.random.uniform(-0.5, 0.5)
            pos = np.array([dist * np.cos(angle), dist * np.sin(angle), height])
            direction = -pos / np.linalg.norm(pos)
            vel = direction * speed
            
            self._set_target_state(pos, vel)
        
        mujoco.mj_forward(self.model, self.data)
        
        return self._get_observation(), {}
    
    def render(self):
        """Render the environment with proper frame rate limiting and camera tracking."""
        if self.render_mode == "human":
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                
                # Configure camera to track missile
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self.viewer.cam.trackbodyid = self.interceptor_body_id
                self.viewer.cam.distance = 2000  # 2km behind
                self.viewer.cam.azimuth = 180  # Behind
                self.viewer.cam.elevation = -15  # Slightly above
            
            # Update camera to track midpoint between missile and target
            m_pos, _, _, _ = self._get_missile_state()
            t_pos, _ = self._get_target_state()
            
            # Calculate midpoint and appropriate distance
            midpoint = (m_pos + t_pos) / 2
            distance = np.linalg.norm(t_pos - m_pos)
            
            # Dynamically adjust camera distance based on separation
            cam_dist = max(500, min(5000, distance * 1.5))
            self.viewer.cam.distance = cam_dist
            self.viewer.cam.lookat[:] = midpoint
            
            # Sync viewer
            self.viewer.sync()
            
            # Frame rate limiting for real-time visualization
            current_time = time.time()
            elapsed = current_time - getattr(self, '_last_render_time', current_time)
            sleep_time = self._frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self._last_render_time = time.time()
            
        elif self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model)
            self.renderer.update_scene(self.data)
            return self.renderer.render()
    
    def close(self):
        """Clean up resources."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer = None


def create_env(
    render_mode: Optional[str] = None,
    path_config: Optional[PathConfig] = None,
    guidance_type: str = "ppn",
    N: float = 4.0,
    **kwargs
) -> MissileGuidanceEnv:
    """
    Factory function to create missile guidance environment.
    
    Args:
        render_mode: 'human' for visualization
        path_config: UAV path configuration
        guidance_type: 'ppn', 'apn', 'tpn', or 'zem'
        N: Navigation constant
        **kwargs: Additional SimConfig parameters
        
    Returns:
        Configured environment
    """
    config = SimConfig(
        render_mode=render_mode,
        uav_path_config=path_config,
        guidance_type=guidance_type,
        navigation_constant=N,
        **kwargs
    )
    
    return MissileGuidanceEnv(config)


# Register with Gymnasium
def register_env():
    """Register environment with Gymnasium."""
    from gymnasium.envs.registration import register
    try:
        register(
            id="MissileGuidance-v0",
            entry_point="simulation.mujoco_env_enhanced:MissileGuidanceEnv",
            max_episode_steps=5000,
        )
    except:
        pass
