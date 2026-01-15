# Missile Guidance System with MuJoCo Visualization

A comprehensive Python-based missile guidance simulation framework featuring Proportional Navigation (PN) laws, custom UAV path generation, and realistic MuJoCo physics visualization.

A comprehensive Python-based missile guidance simulation framework featuring Proportional Navigation (PN) laws, custom UAV path generation, and realistic MuJoCo physics visualization.

![Intercept Result](assets/docs/intercepted.png)

## 🚀 Features

### Guidance Algorithms
- **Pure PN (PPN)**: Classic intercept logic.
- **Augmented PN (APN)**: Enhanced for maneuvering targets.
- **True PN (TPN)**: Theoretical optimal guidance.
- **Zero Effort Miss (ZEM)**: Linear quadratic optimal guidance.

### Visualization & Simulation
- **MuJoCo Physics**: Realistic rigid body dynamics using `mujoco` engine.
- **Real-time 3D Plotting**: Live matplotlib visualization of trajectories during simulation (`--plot-realtime`).
- **Camera Tracking**: Automatic camera tracking of the interceptor missile.
- **STL Mesh Support**: High-quality visual assets for Missile and UAV.

### Custom Path System
- **Interactive Drawer**: Draw your own flight paths with a GUI (`--draw-path`).
- **"Run Sim" Button**: Seamlessly save your path and start the simulation in one click.
- **Preset Paths**: Zigzag, Spiral, Circular, Sinusoidal, etc.

---

## 📦 Installation

### Prerequisites
- Linux (Ubuntu recommended)
- Python 3.8+
- [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) (or Conda)

### Setup
1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/Missile-Guidance.git
   cd Missile-Guidance
   ```

2. **Activate Environment**:
   ```bash
   micromamba activate ros2_env
   ```
   *(Or install dependencies: `pip install numpy scipy matplotlib pyyaml gymnasium mujoco`)*

---

## 🎮 Quick Start

### 1. The "Draw & Run" Workflow (Recommended)
Design your own path and immediately test the missile guidance against it.

```bash
python run_simulation.py --guidance apn --path custom --draw-path --plot-realtime
```
![Path Drawer](assets/docs/draw_uav_path.png)

1. The **Path Drawer** window opens.
2. Click to add waypoints in the Top View.
3. Click the green **Run Sim** button.
4. The simulation starts automatically with:
   - Live 3D trajectory plot.
   - MuJoCo viewer tracking the missile.

### 2. Standard Simulation
Run a standard head-on interception with default settings:
```bash
python run_simulation.py
```

---

## 📖 Usage Guide

### Command Line Arguments

| Argument | Description |
| :--- | :--- |
| **Guidance** | |
| `--guidance [type]` | Choose law: `ppn` (default), `apn`, `tpn`, `zem` |
| `--nav-constant [N]` | Navigation constant (default: 5.0) |
| **Path** | |
| `--path [name]` | Use preset: `straight`, `zigzag`, `spiral`, `circular`, `custom` |
| `--draw-path` | Launch the interactive path drawer before running |
| **Visualization** | |
| `--plot-realtime` | Open live 3D plot during simulation |
| `--plot-3d` | Show static 3D plot *after* simulation ends |
| `--visualize / --headless`| Toggle MuJoCo viewer (default: visible) |

### Examples

**Run Augmented PN with a Zigzag Target:**
```bash
python run_simulation.py --guidance apn --nav-constant 4.0 --path zigzag
```

**Run Headless (Fast Training/Testing):**
```bash
python run_simulation.py --headless --episodes 100
```

**Re-run the Last Drawn Custom Path:**
```bash
python run_simulation.py --path custom --plot-realtime
```
*(Note: Omit `--draw-path` to skip the drawing step and load `paths/drawn_path.yaml` directly)*

---

## 🛠️ Project Structure

```
Missile-Guidance/
├── guidance/               # Guidance Law Implementations
│   ├── pn_guidance.py     # PN, APN, TPN logic
│   └── ...
├── simulation/             # Simulation Core
│   ├── mujoco_env_enhanced.py # Gymnasium Env wrapping MuJoCo
│   └── trajectory_visualizer.py # Matplotlib 3D plotting
├── paths/                  # Path Generation System
│   ├── path_drawer.py     # Interactive GUI logic
│   ├── path_types.py      # Path configuration dataclasses
│   └── path_io.py         # YAML Save/Load (NumPy compatible)
├── models/mujoco/         # Physics Models
│   └── arena.xml          # Main simulation scene
└── run_simulation.py      # Main Entry Point
```

## 📝 Configuration

### Guidance Gains
You can tune the guidance loop gains via CLI:
```bash
python run_simulation.py --kdc 1.0 --ka 1.0 --ki 0.0 --kr 0.0
```
- `Kdc`: DC Gain
- `Ka`: Acceleration Gain
- `Ki`: Integral Gain
- `Kr`: Rate Gain

### Custom Paths (YAML)
Custom paths are saved in `paths/drawn_path.yaml`. You can also manually create YAML files:
```yaml
path:
  path_type: waypoints
  name: manual_path
  speed: 300.0
  waypoints: 
    - [10000.0, 0.0, 3000.0]
    - [5000.0, 1000.0, 3000.0]
    - [0.0, 0.0, 2000.0]
```
Load specific files with:
```bash
python run_simulation.py --path-file my_path.yaml
```

## 📄 License
MIT License
