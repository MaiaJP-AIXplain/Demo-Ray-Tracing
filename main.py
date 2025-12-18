"""
Ray Tracing Demo
================
A simple yet elegant ray tracer demonstrating:
- Sphere rendering with Phong shading
- Shadows (soft edges)
- Reflections
- Multiple light sources
"""

from dataclasses import dataclass
import numpy as np
from PIL import Image


# ============================================================================
# Core Vector Operations
# ============================================================================

def normalize(v: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit length."""
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def reflect(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Reflect a direction vector around a normal."""
    return direction - 2 * np.dot(direction, normal) * normal


# ============================================================================
# Scene Objects
# ============================================================================

@dataclass
class Material:
    """Surface material properties."""
    color: np.ndarray          # RGB color [0-1]
    ambient: float = 0.1       # Ambient light coefficient
    diffuse: float = 0.7       # Diffuse reflection coefficient
    specular: float = 0.5      # Specular reflection coefficient
    shininess: float = 50.0    # Specular shininess exponent
    reflectivity: float = 0.3  # Mirror-like reflection [0-1]


@dataclass
class Sphere:
    """A sphere in 3D space."""
    center: np.ndarray
    radius: float
    material: Material

    def intersect(self, ray_origin: np.ndarray, ray_dir: np.ndarray) -> float | None:
        """
        Ray-sphere intersection using the geometric solution.
        Returns distance to intersection or None if no hit.
        """
        oc = ray_origin - self.center
        a = np.dot(ray_dir, ray_dir)
        b = 2.0 * np.dot(oc, ray_dir)
        c = np.dot(oc, oc) - self.radius ** 2
        discriminant = b ** 2 - 4 * a * c

        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        if t1 > 0.001:
            return t1
        if t2 > 0.001:
            return t2
        return None

    def normal_at(self, point: np.ndarray) -> np.ndarray:
        """Get the surface normal at a point on the sphere."""
        return normalize(point - self.center)


@dataclass
class Light:
    """A point light source."""
    position: np.ndarray
    color: np.ndarray  # RGB intensity
    intensity: float = 1.0


@dataclass
class Plane:
    """An infinite plane (for ground/floor)."""
    point: np.ndarray      # A point on the plane
    normal: np.ndarray     # Normal vector (pointing up)
    material: Material

    def intersect(self, ray_origin: np.ndarray, ray_dir: np.ndarray) -> float | None:
        """Ray-plane intersection."""
        denom = np.dot(self.normal, ray_dir)
        if abs(denom) < 1e-6:
            return None
        t = np.dot(self.point - ray_origin, self.normal) / denom
        return t if t > 0.001 else None

    def normal_at(self, point: np.ndarray) -> np.ndarray:
        """Plane normal is constant everywhere."""
        return self.normal


# ============================================================================
# Scene Definition
# ============================================================================

def create_scene() -> tuple[list, list]:
    """Create a beautiful scene with spheres and lights."""
    
    # Materials
    ruby = Material(
        color=np.array([0.9, 0.1, 0.2]),
        ambient=0.1, diffuse=0.7, specular=0.8,
        shininess=100, reflectivity=0.4
    )
    
    gold = Material(
        color=np.array([1.0, 0.84, 0.0]),
        ambient=0.1, diffuse=0.6, specular=0.9,
        shininess=200, reflectivity=0.5
    )
    
    emerald = Material(
        color=np.array([0.1, 0.8, 0.4]),
        ambient=0.1, diffuse=0.7, specular=0.6,
        shininess=80, reflectivity=0.3
    )
    
    sapphire = Material(
        color=np.array([0.2, 0.3, 0.9]),
        ambient=0.1, diffuse=0.7, specular=0.7,
        shininess=120, reflectivity=0.35
    )
    
    chrome = Material(
        color=np.array([0.9, 0.9, 0.95]),
        ambient=0.05, diffuse=0.3, specular=1.0,
        shininess=300, reflectivity=0.8
    )
    
    floor = Material(
        color=np.array([0.4, 0.4, 0.45]),
        ambient=0.1, diffuse=0.6, specular=0.2,
        shininess=10, reflectivity=0.2
    )

    # Objects in the scene
    objects = [
        # Main spheres
        Sphere(center=np.array([0.0, 1.0, -5.0]), radius=1.0, material=ruby),
        Sphere(center=np.array([-2.5, 0.6, -4.0]), radius=0.6, material=gold),
        Sphere(center=np.array([2.2, 0.8, -4.5]), radius=0.8, material=emerald),
        Sphere(center=np.array([1.0, 0.4, -2.5]), radius=0.4, material=sapphire),
        Sphere(center=np.array([-1.2, 0.35, -2.8]), radius=0.35, material=chrome),
        # Floor plane
        Plane(point=np.array([0.0, 0.0, 0.0]), normal=np.array([0.0, 1.0, 0.0]), material=floor),
    ]

    # Lights
    lights = [
        Light(position=np.array([5.0, 10.0, 2.0]), color=np.array([1.0, 0.95, 0.9]), intensity=1.0),
        Light(position=np.array([-5.0, 8.0, -2.0]), color=np.array([0.6, 0.7, 1.0]), intensity=0.6),
        Light(position=np.array([0.0, 3.0, 5.0]), color=np.array([1.0, 0.9, 0.8]), intensity=0.3),
    ]

    return objects, lights


# ============================================================================
# Ray Tracing Engine
# ============================================================================

def trace_ray(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    objects: list,
    lights: list,
    depth: int = 0,
    max_depth: int = 4
) -> np.ndarray:
    """
    Trace a ray through the scene and compute the color.
    Handles shadows and recursive reflections.
    """
    if depth > max_depth:
        return np.zeros(3)

    # Find closest intersection
    closest_t = float('inf')
    closest_obj = None

    for obj in objects:
        t = obj.intersect(ray_origin, ray_dir)
        if t is not None and t < closest_t:
            closest_t = t
            closest_obj = obj

    if closest_obj is None:
        # Sky gradient background
        t = 0.5 * (ray_dir[1] + 1.0)
        sky_bottom = np.array([0.15, 0.1, 0.2])   # Deep purple
        sky_top = np.array([0.02, 0.02, 0.08])    # Near black
        return (1.0 - t) * sky_bottom + t * sky_top

    # Calculate intersection point and normal
    hit_point = ray_origin + closest_t * ray_dir
    normal = closest_obj.normal_at(hit_point)
    mat = closest_obj.material

    # Checkerboard pattern for the floor
    if isinstance(closest_obj, Plane):
        checker_scale = 1.5
        checker = (int(np.floor(hit_point[0] / checker_scale)) + 
                   int(np.floor(hit_point[2] / checker_scale))) % 2
        base_color = mat.color * (0.6 if checker else 1.0)
    else:
        base_color = mat.color

    # Initialize color with ambient
    color = mat.ambient * base_color

    # Calculate lighting from each light source
    for light in lights:
        light_dir = normalize(light.position - hit_point)
        light_distance = np.linalg.norm(light.position - hit_point)

        # Shadow check
        shadow_origin = hit_point + normal * 0.001
        in_shadow = False
        shadow_factor = 1.0

        for obj in objects:
            t = obj.intersect(shadow_origin, light_dir)
            if t is not None and t < light_distance:
                in_shadow = True
                shadow_factor = 0.15  # Soft shadow (some ambient gets through)
                break

        if not in_shadow or shadow_factor > 0:
            # Diffuse lighting (Lambertian)
            diff_intensity = max(0, np.dot(normal, light_dir))
            diffuse = mat.diffuse * diff_intensity * base_color * light.color * light.intensity

            # Specular lighting (Blinn-Phong)
            view_dir = normalize(-ray_dir)
            half_vec = normalize(light_dir + view_dir)
            spec_intensity = max(0, np.dot(normal, half_vec)) ** mat.shininess
            specular = mat.specular * spec_intensity * light.color * light.intensity

            color += shadow_factor * (diffuse + specular)

    # Reflections
    if mat.reflectivity > 0 and depth < max_depth:
        reflect_dir = reflect(ray_dir, normal)
        reflect_origin = hit_point + normal * 0.001
        reflect_color = trace_ray(reflect_origin, reflect_dir, objects, lights, depth + 1, max_depth)
        color = (1 - mat.reflectivity) * color + mat.reflectivity * reflect_color

    return np.clip(color, 0, 1)


def render(width: int, height: int, fov: float = 60.0) -> np.ndarray:
    """
    Render the scene to an image array.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        fov: Field of view in degrees
    
    Returns:
        RGB image array of shape (height, width, 3)
    """
    print(f"🎨 Rendering {width}x{height} image...")
    
    # Camera setup
    camera_pos = np.array([0.0, 2.0, 3.0])
    look_at = np.array([0.0, 0.5, -3.0])
    up = np.array([0.0, 1.0, 0.0])

    # Calculate camera basis vectors
    forward = normalize(look_at - camera_pos)
    right = normalize(np.cross(forward, up))
    camera_up = np.cross(right, forward)

    # Calculate viewport dimensions
    aspect_ratio = width / height
    fov_rad = np.radians(fov)
    viewport_height = 2.0 * np.tan(fov_rad / 2)
    viewport_width = viewport_height * aspect_ratio

    # Create scene
    objects, lights = create_scene()

    # Render each pixel
    image = np.zeros((height, width, 3))
    total_pixels = width * height
    last_progress = -1

    for y in range(height):
        for x in range(width):
            # Convert pixel coordinates to viewport coordinates
            u = (x + 0.5) / width - 0.5
            v = 0.5 - (y + 0.5) / height

            # Calculate ray direction
            ray_dir = normalize(
                forward +
                u * viewport_width * right +
                v * viewport_height * camera_up
            )

            # Trace ray and store color
            color = trace_ray(camera_pos, ray_dir, objects, lights)
            image[y, x] = color

        # Progress indicator
        progress = int((y + 1) / height * 100)
        if progress % 10 == 0 and progress != last_progress:
            print(f"   Progress: {progress}%")
            last_progress = progress

    return image


def gamma_correct(image: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Apply gamma correction for proper display."""
    return np.power(image, 1.0 / gamma)


def main():
    """Main entry point for the ray tracer demo."""
    print("=" * 60)
    print("✨ Ray Tracing Demo ✨")
    print("=" * 60)
    print()

    # Render at a reasonable resolution
    width, height = 800, 600
    
    # Render the scene
    image = render(width, height)
    
    # Apply gamma correction
    image = gamma_correct(image)
    
    # Convert to 8-bit and save
    image_uint8 = (image * 255).astype(np.uint8)
    img = Image.fromarray(image_uint8, mode='RGB')
    
    output_path = "output.png"
    img.save(output_path)
    
    print()
    print(f"✅ Image saved to: {output_path}")
    print()
    print("Scene contains:")
    print("  • 5 spheres with different materials (ruby, gold, emerald, sapphire, chrome)")
    print("  • Reflective checkerboard floor")
    print("  • 3 colored light sources")
    print("  • Shadows and reflections")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
