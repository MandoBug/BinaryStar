# Binary Star System

A real-time orbital mechanics simulation of a binary star system, built as a personal project to visualize the star I bought for my girlfriend and I on our one-year anniversary. ✨

## Demo

![Binary Star System demo](assets/binary-star-demo.gif)

## Stack

- **Python** — core simulation logic and entry point
- **Taichi** — GPU-accelerated rendering and physics kernels; chosen because it lets you write parallel compute (per-pixel glow, trail rendering, tonemapping) in pure Python syntax while compiling to the GPU — no CUDA boilerplate required
- **NumPy** — n-body physics integration and coordinate math on the CPU side
- **Taichi UI** — windowed rendering and live control panel

## How It Works

Two stars orbit their shared barycenter (center of mass). Gravitational attraction provides the centripetal force for stable circular orbits.

**Gravitational force:**
```
F = G × (M₁ × M₂) / r²
```

**Center of mass condition** — each star's orbital radius scales inversely with its mass:
```
M₁ × r₁ = M₂ × r₂
r₁ + r₂ = r  (total separation)
```

**Orbital period** (Kepler's third law):
```
T = 2π × √(r³ / (G × (M₁ + M₂)))
```

The simulation uses a 16-step Verlet integrator per frame for numerical stability, with adjustable gravity multiplier and time scale.

## Features

- GPU-parallel star glow with Gaussian cores, halos, and diffraction spikes
- Color-fading orbital trails (orange-yellow star / blue-white star)
- Procedural nebula background baked once at startup via fractional Brownian motion
- ACES filmic tonemapping + gamma correction
- Live controls: gravity strength, time speed, pause, and restart
- Real-time readouts: star separation (AU), relative velocity (km/s), kinetic energy (J)

## Getting Started
```bash
pip install taichi numpy
python binary_star.py
```

Use the in-window control panel to adjust parameters. Close the window to exit.

## Parameters

The default configuration uses a 1.1 M☉ / 0.9 M☉ pair separated by 6 AU — loosely inspired by real binary systems in the Alpha Centauri class. Masses and initial separation can be adjusted at the top of the script.