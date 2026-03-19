
# Binary Star Model
## Motivation
I bought a binary star for my girlfriend and I for our one-year anniversary, and this felt like a fun way to bring it to life by building a visualization we could both enjoy.

## Overview
This project simulates the orbital mechanics of binary star systems. After purchasing a binary star model, I wanted to understand the physics and mathematics governing how two stars orbit their common center of mass.

## How It Works

In a binary star system, two stars orbit around their common barycenter (center of mass). The gravitational force between them provides the centripetal force needed for circular orbits.

### Key Physics

**Gravitational Force:**
```
F = G * (M₁ * M₂) / r²
```

**Orbital Motion:**
Both stars orbit with the same angular velocity (ω) around the barycenter. The distances satisfy:
```
M₁ * r₁ = M₂ * r₂  (center of mass condition)
r₁ + r₂ = r        (total separation)
```

**Orbital Period:**
```
T = 2π * √(r³ / (G * (M₁ + M₂)))
```

## Getting Started

1. Clone the repository
2. Install dependencies (if applicable)
3. Run the simulation to visualize the binary star orbits
4. Adjust mass and separation parameters to explore different configurations

## Features

- Real-time orbital visualization
- Adjustable star masses and initial separation
- Displays orbital period and velocity calculations
