# Ray Tracing Demo 🎨

A simple yet elegant ray tracer written in pure Python, demonstrating fundamental ray tracing concepts.

![Ray Traced Scene](output.png)

## Features

- **Sphere rendering** with accurate ray-sphere intersection
- **Phong shading model** (ambient + diffuse + specular)
- **Hard shadows** with soft ambient bleed-through
- **Recursive reflections** up to configurable depth
- **Multiple colored light sources**
- **Checkered floor plane** with reflections
- **Gamma correction** for proper color display

## Requirements

- Python 3.12+
- UV package manager

## Installation

```bash
# Clone the repository
cd Demo-Ray-Tracing

# Install dependencies with UV
uv sync
```

## Usage

Run the ray tracer:

```bash
uv run python main.py
```

This will render the scene and save it as `output.png`.

## Scene

The demo scene includes:
- **5 spheres** with different materials:
  - Ruby (red, highly reflective)
  - Gold (metallic yellow)
  - Emerald (green gem)
  - Sapphire (blue)
  - Chrome (mirror-like)
- **Checkerboard floor** with subtle reflections
- **3 light sources** with different colors creating rich shadows

## How It Works

### Ray Tracing Algorithm

1. For each pixel, cast a ray from the camera into the scene
2. Find the closest intersection with scene objects
3. At the hit point:
   - Calculate lighting from all light sources
   - Check for shadows by casting rays toward lights
   - Apply material properties (ambient, diffuse, specular)
4. For reflective surfaces, recursively trace reflected rays
5. Combine all contributions to get the final pixel color

### Key Components

- `Sphere` / `Plane`: Scene geometry with intersection tests
- `Material`: Surface properties (color, reflectivity, shininess)
- `Light`: Point light sources with color and intensity
- `trace_ray()`: Main recursive ray tracing function
- `render()`: Orchestrates the rendering process

## Customization

Edit `create_scene()` in `main.py` to:
- Add/remove spheres
- Change materials and colors
- Adjust light positions and colors
- Modify the floor appearance

## Performance

The ray tracer is intentionally simple for educational purposes. For better performance:
- Reduce resolution in `main()` 
- Decrease `max_depth` for reflections
- Use libraries like Numba for JIT compilation

## License

MIT

