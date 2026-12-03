"""
Generate 3D-exact architectural graphite pencil sketches of One High Line
(South view from W 17th St) directly from Mitsuba 3 path-traced luminance,
surface normals, and depth AOVs — preserving 100% of the true 3D geometry.

Outputs:
  - renders/raytraced/cardinal_south_pencil_white.png  (crisp graphite on pure #FFFFFF)
  - renders/raytraced/cardinal_south_pencil_paper.png  (richer graphite cross-hatching on warm cotton paper)
"""
import os
import numpy as np
import trimesh
import mitsuba as mi
from scipy import ndimage
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RT_DIR = os.path.join(BASE_DIR, "renders", "raytraced")
os.makedirs(RT_DIR, exist_ok=True)

mi.set_variant("metal_ad_rgb")

# Load & center model
mesh = trimesh.load(os.path.join(BASE_DIR, "output", "one_high_line_complete_1_450.stl"))
b = mesh.bounds
mesh.apply_translation([-0.5*(b[0][0]+b[1][0]), -0.5*(b[0][1]+b[1][1]), -b[0][2]])
ply_path = os.path.join(RT_DIR, "_tmp_sketch.ply")
mesh.export(ply_path)

W, H = 2048, 1536

# Render path-traced shading + normal + depth AOVs in ONE pass!
scene_dict = {
    "type": "scene",
    "integrator": {
        "type": "aov",
        "aovs": "nn:sh_normal,dd:depth",
        "integrator": {"type": "path", "max_depth": 6, "hide_emitters": True},
    },
    "sensor": {
        "type": "perspective",
        "fov": 34.0,
        "to_world": mi.ScalarTransform4f().look_at(
            origin=[0.0, -860.0, 225.0],
            target=[0.0, 0.0, 146.0],
            up=[0, 0, 1],
        ),
        "sampler": {"type": "independent", "sample_count": 128},
        "film": {
            "type": "hdrfilm",
            "width": W,
            "height": H,
            "rfilter": {"type": "gaussian"},
            "pixel_format": "rgba",
        },
    },
    "building": {
        "type": "ply",
        "filename": ply_path,
        "face_normals": True,
        "bsdf": {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.82, 0.80, 0.77]},
            "roughness": 0.80,
            "specular": 0.15,
        },
    },
    "env": {"type": "constant", "radiance": {"type": "rgb", "value": [0.16, 0.18, 0.22]}},
    "key_sun": {
        "type": "directional",
        "direction": [-0.55, 0.65, -0.52],  # crisp raking architectural sunlight from SE
        "irradiance": {"type": "rgb", "value": [3.2, 3.0, 2.7]},
    },
}

scene = mi.load_dict(scene_dict)
mi.render(scene, spp=128)
film = scene.sensors()[0].film()
bmp = film.bitmap()
channels = dict(bmp.split())

rgba = np.array(channels["<root>"], dtype=np.float32)
normals = np.array(channels["nn"], dtype=np.float32)[:, :, :3]
depth = np.array(channels["dd"], dtype=np.float32).squeeze()

os.remove(ply_path)

# Clean alpha & tone-mapped luminance
alpha = np.clip(rgba[:, :, 3], 0.0, 1.0)
rgb_lin = np.where(alpha[:, :, None] > 1e-3, np.maximum(rgba[:, :, :3], 0.0) / np.maximum(alpha[:, :, None], 1e-3), 1.0)
a, b_c, c_c, d_c, e_c = 2.51, 0.03, 2.43, 0.59, 0.14
rgb_tm = np.clip((rgb_lin * (a * rgb_lin + b_c)) / (rgb_lin * (c_c * rgb_lin + d_c) + e_c), 0.0, 1.0)
lum = np.power(0.299*rgb_tm[:,:,0] + 0.587*rgb_tm[:,:,1] + 0.114*rgb_tm[:,:,2], 1.0 / 2.2)

# Mask of building pixels
mask = alpha > 0.05

# --- 1. ARCHITECTURAL EDGE EXTRACTION (NORMAL CREASES + DEPTH SILHOUETTES) ---
# Normalize normal map inside mask
n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
n_unit = np.where(n_len > 1e-4, normals / np.maximum(n_len, 1e-4), 0.0)

# Gradient of normals -> detects every window jamb, sill, spandrel, pier, and corner crease!
gx_n = np.linalg.norm(ndimage.sobel(n_unit, axis=1), axis=-1)
gy_n = np.linalg.norm(ndimage.sobel(n_unit, axis=0), axis=-1)
edge_norm = np.sqrt(gx_n**2 + gy_n**2)
edge_norm = np.clip((edge_norm - 0.18) / 1.4, 0.0, 1.0)

# Depth silhouette edges -> heavier outer profile & tower separation lines!
d_clean = np.where(mask, depth, 1400.0)
gx_d = ndimage.sobel(d_clean, axis=1)
gy_d = ndimage.sobel(d_clean, axis=0)
edge_depth = np.sqrt(gx_d**2 + gy_d**2)
edge_depth = np.clip((edge_depth - 28.0) / 160.0, 0.0, 1.0)

# Combine into variable-weight architectural linework (heavier silhouette + crisp interior lines)
lines = np.clip(edge_norm * 0.78 + edge_depth * 0.95, 0.0, 1.0)
# Slightly soften & thicken silhouette lines for 4B pencil weight
sil = ndimage.gaussian_filter(edge_depth, sigma=0.9)
lines = np.clip(np.maximum(lines, sil * 0.9), 0.0, 1.0)

# --- 2. HAND-DRAWN GRAPHITE WOBBLE & TEXTURE ---
rng = np.random.default_rng(42)

# Subtle organic hand-drawn displacement field (wobbles straight lines by ~1.1 px)
dx_field = ndimage.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=16.0) * 14.0
dy_field = ndimage.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=16.0) * 14.0
yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

def wobble(arr, strength=1.0):
    coords = np.array([
        np.clip(yy + dy_field * strength, 0, H - 1),
        np.clip(xx + dx_field * strength, 0, W - 1),
    ])
    return ndimage.map_coordinates(arr, coords, order=1, mode="nearest")

# Double-stroke architectural drafting feel: primary crisp line + faint offset ghost line
lines_w1 = wobble(lines, strength=0.75)
lines_w2 = wobble(np.roll(np.roll(lines, 1, axis=0), -1, axis=1), strength=1.5)
pencil_lines = np.clip(lines_w1 * 0.88 + lines_w2 * 0.30, 0.0, 1.0)

# Graphite grain modulation along lines (tooth of paper catches pencil lead!)
tooth = rng.uniform(0.0, 1.0, (H, W)).astype(np.float32)
tooth_fine = ndimage.gaussian_filter(tooth, sigma=0.8)
tooth_med = ndimage.gaussian_filter(rng.uniform(0.0, 1.0, (H, W)).astype(np.float32), sigma=3.5)
paper_tooth = 0.65 + 0.35 * tooth_fine + 0.15 * (tooth_med - 0.5)
pencil_lines = np.clip(pencil_lines * paper_tooth, 0.0, 1.0)

# --- 3. DIRECTIONAL GRAPHITE CROSS-HATCHING DRIVEN BY PATH-TRACED SHADOWS ---
def directional_hatch(angle_deg, spacing_px, wobble_amp=1.2, seed=1):
    r = np.random.default_rng(seed)
    th = np.radians(angle_deg)
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    # Organic stroke wobble along perpendicular axis
    wob = ndimage.gaussian_filter(r.standard_normal((H, W)).astype(np.float32), sigma=18.0) * (18.0 * wobble_amp)
    # Variable pressure along each stroke
    press = ndimage.gaussian_filter(r.uniform(0.3, 1.0, (H, W)).astype(np.float32), sigma=(6.0, 6.0))
    # Sharp pencil stroke wave
    wave = np.abs(np.sin(np.pi * (u + wob) / spacing_px))
    stroke = np.clip((wave - 0.55) / 0.45, 0.0, 1.0) ** 1.6
    # Modulate by fine paper tooth
    grain = ndimage.gaussian_filter(r.uniform(0.4, 1.0, (H, W)).astype(np.float32), sigma=0.7)
    return stroke * press * grain

h1 = directional_hatch(angle_deg=42.0,  spacing_px=6.5, wobble_amp=1.1, seed=10)   # primary diagonal hatch
h2 = directional_hatch(angle_deg=-38.0, spacing_px=7.2, wobble_amp=1.2, seed=20)   # secondary cross-hatch
h3 = directional_hatch(angle_deg=82.0,  spacing_px=5.5, wobble_amp=0.8, seed=30)   # deep shadow vertical hatch

# Darkness map from path-traced luminance (0 = bright lit face, 1 = deep recessed shadow)
dark = np.clip(1.0 - lum, 0.0, 1.0) * alpha

# Layer hatching progressively by shadow depth
hatch_light = np.clip((dark - 0.16) / 0.40, 0.0, 1.0) * h1 * 0.48
hatch_mid   = np.clip((dark - 0.36) / 0.35, 0.0, 1.0) * h2 * 0.52
hatch_deep  = np.clip((dark - 0.55) / 0.30, 0.0, 1.0) * h3 * 0.45
# Subtle continuous graphite smudging/shading in shadowed zones
smudge = np.clip((dark - 0.22) / 0.65, 0.0, 1.0) * 0.28 * paper_tooth

# --- 4. COMPOSITE TWO VERSIONS ---

# VERSION A: Crisp Architectural Graphite Pencil on Pure #FFFFFF White Background
ink_white = np.clip(pencil_lines * 0.86 + hatch_light * 0.85 + hatch_mid * 0.80 + hatch_deep * 0.70 + smudge * 0.65, 0.0, 0.94)
# Keep outside building strictly pure white (allow tiny 2px wobble bleed on silhouette!)
mask_soft = ndimage.gaussian_filter(alpha, sigma=1.2)
ink_white = ink_white * np.clip(mask_soft * 1.4, 0.0, 1.0)
# Warm dark graphite color (#232428) on pure white (#FFFFFF)
graphite_col = np.array([34.0, 35.0, 39.0], dtype=np.float32)
white_bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
img_white = white_bg * (1.0 - ink_white[:, :, None]) + graphite_col * ink_white[:, :, None]
Image.fromarray(np.clip(img_white, 0, 255).astype(np.uint8)).save(
    os.path.join(RT_DIR, "cardinal_south_pencil_white.png")
)

# VERSION B: Fine-Art Graphite Sketch on Warm Textured Cotton Sketchbook Paper
ink_paper = np.clip(pencil_lines * 0.92 + hatch_light * 1.05 + hatch_mid * 0.98 + hatch_deep * 0.85 + smudge * 0.85, 0.0, 0.96)
ink_paper = ink_paper * np.clip(mask_soft * 1.4, 0.0, 1.0)
# Warm rag paper texture (#F6F2E9 with subtle organic fiber variation)
paper_grain = ndimage.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=1.1) * 4.5
paper_mottle = ndimage.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=45.0) * 6.0
paper_base = np.array([247.0, 243.0, 234.0], dtype=np.float32)[None, None, :] + (paper_grain + paper_mottle)[:, :, None]
charcoal_col = np.array([38.0, 36.0, 34.0], dtype=np.float32)
img_paper = paper_base * (1.0 - ink_paper[:, :, None]) + charcoal_col * ink_paper[:, :, None]
Image.fromarray(np.clip(img_paper, 0, 255).astype(np.uint8)).save(
    os.path.join(RT_DIR, "cardinal_south_pencil_paper.png")
)

print("Saved cardinal_south_pencil_white.png & cardinal_south_pencil_paper.png!")
