"""
Physically-based Monte Carlo path-tracing suite for One High Line (1:450 model)
using Mitsuba 3 on Apple Silicon Metal GPU (metal_ad_rgb).

Generates:
  1. All 4 cardinal directions (North, East, South, West) across 3 lighting regimes:
     - golden_hour:       Warm low-angle Hudson sunset raking light + cool sky fill (Roman Travertine)
     - studio_maquette:   Museum gallery softbox lighting on cyclorama (Ivory PLA / Plaster)
     - twilight_dramatic: Moody blue-hour sky + warm amber architectural raking spotlight
  2. Four creative material & camera variations:
     - var_brushed_bronze:    Cast brushed champagne bronze on dark slate pedestal (SW Hero)
     - var_obsidian_rim:      Matte charcoal basalt maquette with dramatic warm rim light (NE / High Line)
     - var_aerial_tiltshift:  Aerial miniature with physical thin-lens tilt-shift depth of field
     - var_wormseye_canyon:   Dramatic low-angle architectural perspective looking up the twisting towers
  3. Gallery contact sheets (2x2 grids) for easy comparison.
"""
import os, time
import numpy as np
import trimesh
import mitsuba as mi
from PIL import Image, ImageDraw, ImageFont

t_start = time.time()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
RT_DIR = os.path.join(BASE_DIR, "renders", "raytraced")
os.makedirs(RT_DIR, exist_ok=True)

# Prefer Apple Silicon Metal GPU; fall back to scalar_rgb if unavailable
try:
    mi.set_variant("metal_ad_rgb")
    print("Mitsuba variant: metal_ad_rgb (Apple Silicon GPU)")
except Exception:
    mi.set_variant("scalar_rgb")
    print("Mitsuba variant: scalar_rgb (CPU)")

# Convert STL -> centered PLY (grounded at z=0, centered in x,y) for fast Mitsuba loading
ply_path = os.path.join(RT_DIR, "_model_centered.ply")
mesh = trimesh.load(os.path.join(OUT_DIR, "one_high_line_complete_1_450.stl"))
b = mesh.bounds
cx = 0.5 * (b[0][0] + b[1][0])
cy = 0.5 * (b[0][1] + b[1][1])
z0 = b[0][2]
mesh.apply_translation([-cx, -cy, -z0])
ext = mesh.bounding_box.extents
print(f"Loaded centered model: {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm ({len(mesh.faces):,} tris)")
mesh.export(ply_path)

# Target center for cameras (roughly mid-height of the two towers)
TARGET_MID = [0.0, 0.0, 128.0]

# =============================================================================
# MATERIALS & LIGHTING REGIMES
# =============================================================================

def make_bsdf(style):
    if style == "travertine":
        return {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.78, 0.73, 0.65]},
            "roughness": 0.72,
            "specular": 0.25,
        }
    elif style == "plaster_pla":
        return {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.87, 0.85, 0.81]},
            "roughness": 0.62,
            "specular": 0.35,
        }
    elif style == "bronze":
        return {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.76, 0.58, 0.38]},
            "metallic": 0.92,
            "roughness": 0.28,
        }
    elif style == "obsidian":
        return {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.09, 0.095, 0.11]},
            "roughness": 0.42,
            "specular": 0.65,
        }
    else:
        return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.8, 0.78, 0.74]}}

def make_lighting(regime):
    """Return (lights_dict, ground_bsdf, model_style)."""
    if regime == "golden_hour":
        # Low warm Hudson sunset from WSW + cool sky ambient + subtle warm bounce
        lights = {
            "env": {
                "type": "constant",
                "radiance": {"type": "rgb", "value": [0.22, 0.30, 0.46]},
            },
            "sun": {
                "type": "directional",
                "direction": [0.86, 0.36, -0.35],  # shining FROM WSW (-0.86, -0.36, +0.35)
                "irradiance": {"type": "rgb", "value": [4.4, 2.55, 1.35]},
            },
            "bounce": {
                "type": "directional",
                "direction": [-0.6, -0.5, -0.6],
                "irradiance": {"type": "rgb", "value": [0.35, 0.42, 0.58]},
            },
        }
        ground = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.28, 0.27, 0.26]}}
        return lights, ground, "travertine"

    elif regime == "studio_maquette":
        # Clean museum softbox studio lighting (overhead + key + cool fill)
        lights = {
            "env": {
                "type": "constant",
                "radiance": {"type": "rgb", "value": [0.38, 0.39, 0.41]},
            },
            "key_softbox": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([-380, -340, 520]).look_at(
                    origin=[-380, -340, 520], target=[0, 0, 120], up=[0, 0, 1]
                ).scale([240, 240, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [8.5, 8.2, 7.6]}},
            },
            "fill_softbox": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([440, 260, 380]).look_at(
                    origin=[440, 260, 380], target=[0, 0, 120], up=[0, 0, 1]
                ).scale([280, 280, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [3.2, 3.5, 4.1]}},
            },
            "rim_softbox": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0, 480, 440]).look_at(
                    origin=[0, 480, 440], target=[0, 0, 140], up=[0, 0, 1]
                ).scale([300, 160, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [3.0, 3.0, 3.2]}},
            },
        }
        ground = {"type": "principled", "base_color": {"type": "rgb", "value": [0.84, 0.83, 0.81]}, "roughness": 0.85}
        return lights, ground, "plaster_pla"

    elif regime == "twilight_dramatic":
        # Deep blue-hour ambient + dramatic warm amber architectural spotlight + cool crisp rim
        lights = {
            "env": {
                "type": "constant",
                "radiance": {"type": "rgb", "value": [0.07, 0.11, 0.24]},
            },
            "warm_rake": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([360, -340, 220]).look_at(
                    origin=[360, -340, 220], target=[0, 0, 120], up=[0, 0, 1]
                ).scale([130, 180, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [22.0, 12.5, 5.5]}},
            },
            "cool_rim": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([-380, 320, 420]).look_at(
                    origin=[-380, 320, 420], target=[0, 0, 140], up=[0, 0, 1]
                ).scale([180, 180, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.5, 6.5, 11.5]}},
            },
        }
        ground = {"type": "principled", "base_color": {"type": "rgb", "value": [0.10, 0.11, 0.14]}, "roughness": 0.35, "specular": 0.6}
        return lights, ground, "travertine"

    elif regime == "bronze_studio":
        lights = {
            "env": {"type": "constant", "radiance": {"type": "rgb", "value": [0.14, 0.14, 0.16]}},
            "key": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([-360, -320, 460]).look_at(
                    origin=[-360, -320, 460], target=[0, 0, 130], up=[0, 0, 1]
                ).scale([220, 220, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [14.0, 12.8, 11.0]}},
            },
            "rim": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([380, 300, 360]).look_at(
                    origin=[380, 300, 360], target=[0, 0, 130], up=[0, 0, 1]
                ).scale([200, 260, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [8.0, 9.0, 11.0]}},
            },
        }
        ground = {"type": "principled", "base_color": {"type": "rgb", "value": [0.11, 0.11, 0.12]}, "roughness": 0.25, "specular": 0.7}
        return lights, ground, "bronze"

    elif regime == "obsidian_rim":
        lights = {
            "env": {"type": "constant", "radiance": {"type": "rgb", "value": [0.06, 0.07, 0.09]}},
            "rim_warm": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([-360, -240, 380]).look_at(
                    origin=[-360, -240, 380], target=[0, 0, 140], up=[0, 0, 1]
                ).scale([160, 260, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [24.0, 16.0, 9.0]}},
            },
            "rim_cool": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([340, 340, 320]).look_at(
                    origin=[340, 340, 320], target=[0, 0, 120], up=[0, 0, 1]
                ).scale([180, 220, 1]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [9.0, 12.5, 18.0]}},
            },
        }
        ground = {"type": "principled", "base_color": {"type": "rgb", "value": [0.07, 0.075, 0.085]}, "roughness": 0.22, "specular": 0.8}
        return lights, ground, "obsidian"

def render_scene(origin, target, fov, regime, width=1024, height=768, spp=64,
                 aperture_radius=0.0, focus_distance=None, max_depth=6):
    lights, ground_bsdf, model_style = make_lighting(regime)

    sensor = {
        "type": "thinlens" if aperture_radius > 0 else "perspective",
        "fov": fov,
        "to_world": mi.ScalarTransform4f().look_at(origin=origin, target=target, up=[0, 0, 1]),
        "sampler": {"type": "independent", "sample_count": spp},
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "rfilter": {"type": "gaussian"},
            "pixel_format": "rgb",
        },
    }
    if aperture_radius > 0:
        sensor["aperture_radius"] = aperture_radius
        if focus_distance is None:
            focus_distance = float(np.linalg.norm(np.array(origin) - np.array(target)))
        sensor["focus_distance"] = focus_distance

    scene_dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": max_depth},
        "sensor": sensor,
        "ground": {
            "type": "disk",
            "to_world": mi.ScalarTransform4f().translate([0, 0, -0.05]).scale([3500, 3500, 1]),
            "bsdf": ground_bsdf,
        },
        "building": {
            "type": "ply",
            "filename": ply_path,
            "face_normals": True,
            "bsdf": make_bsdf(model_style),
        },
    }
    scene_dict.update(lights)
    scene = mi.load_dict(scene_dict)
    img = mi.render(scene, spp=spp)
    # Filmic ACES-like tone mapping + sRGB gamma for crisp architectural contrast
    arr = np.array(img, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    # ACES Narkowicz filmic curve
    a, b_c, c_c, d_c, e_c = 2.51, 0.03, 2.43, 0.59, 0.14
    arr = np.clip((arr * (a * arr + b_c)) / (arr * (c_c * arr + d_c) + e_c), 0.0, 1.0)
    arr = np.power(arr, 1.0 / 2.2)
    return Image.fromarray((arr * 255).astype(np.uint8))

def make_grid(items, out_path, cols=2, pad=16, bg=(24, 24, 26)):
    """Combine list of (Image, label) into a crisp labeled gallery contact sheet."""
    w, h = items[0][0].size
    rows = (len(items) + cols - 1) // cols
    banner_h = 34
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + banner_h) + (rows + 1) * pad), bg)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except Exception:
        font = ImageFont.load_default()
    for idx, (im, label) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + banner_h + pad)
        canvas.paste(im, (x, y + banner_h))
        draw.text((x + 6, y + 6), label, fill=(235, 232, 226), font=font)
    canvas.save(out_path, quality=95)
    print(f"Saved contact sheet: {os.path.basename(out_path)}")


# =============================================================================
# 1. ALL FOUR CARDINAL DIRECTIONS × 3 LIGHTING REGIMES
# =============================================================================
# Cardinal camera positions (looking straight from N, E, S, W with generous architectural framing)
CARDINAL_CAMERAS = [
    ("north", [  0.0,  860.0, 225.0], [0.0, 0.0, 146.0], 34.0, "North View (from W 18th St)"),
    ("east",  [ 860.0,   0.0, 225.0], [0.0, 0.0, 146.0], 34.0, "East View (from 10th Ave & High Line)"),
    ("south", [  0.0, -860.0, 225.0], [0.0, 0.0, 146.0], 34.0, "South View (from W 17th St)"),
    ("west",  [-860.0,   0.0, 225.0], [0.0, 0.0, 146.0], 34.0, "West View (from 11th Ave / Hudson)"),
]

REGIMES = [
    ("golden_hour",       "Golden Hour — Roman Travertine"),
    ("studio_maquette",   "Museum Studio — Matte Ivory PLA"),
    ("twilight_dramatic", "Blue-Hour Twilight — Architectural Spot"),
]

for reg_key, reg_title in REGIMES:
    print(f"\n=== Raytracing 4 Cardinal Directions: {reg_title} ===")
    grid_items = []
    for dir_key, org, tgt, fov, dir_label in CARDINAL_CAMERAS:
        t1 = time.time()
        im = render_scene(org, tgt, fov, reg_key, width=1024, height=768, spp=256)
        fname = f"cardinal_{reg_key}_{dir_key}.png"
        im.save(os.path.join(RT_DIR, fname))
        grid_items.append((im, f"{dir_label}  |  {reg_title}"))
        print(f"  {fname:38s} ({time.time() - t1:.1f}s)")
    make_grid(grid_items, os.path.join(RT_DIR, f"sheet_cardinal_{reg_key}.png"), cols=2)


# =============================================================================
# 2. CREATIVE MATERIAL & CAMERA VARIATIONS
# =============================================================================
print("\n=== Raytracing 4 Creative Material & Camera Variations ===")
VARIATIONS = [
    (
        "var_brushed_bronze.png",
        "Brushed Champagne Bronze — SW Hero Perspective",
        [-510.0, -580.0, 295.0], [0.0, 0.0, 145.0], 35.0,
        "bronze_studio", 0.0, None
    ),
    (
        "var_obsidian_rim.png",
        "Matte Obsidian Basalt — NE High Line & Warm Rim Light",
        [520.0, 510.0, 290.0], [10.0, 0.0, 142.0], 35.0,
        "obsidian_rim", 0.0, None
    ),
    (
        "var_aerial_tiltshift.png",
        "Aerial Tilt-Shift Miniature — Physical Depth of Field",
        [-280.0, -540.0, 660.0], [0.0, 0.0, 115.0], 34.0,
        "golden_hour", 7.5, 800.0
    ),
    (
        "var_wormseye_canyon.png",
        "Street-Level Worm's-Eye — Golden Hour Looking Up",
        [-310.0, -340.0, 36.0], [-10.0, 10.0, 180.0], 50.0,
        "golden_hour", 0.0, None
    ),
]

var_items = []
for fname, label, org, tgt, fov, reg, ap, fdist in VARIATIONS:
    t1 = time.time()
    im = render_scene(org, tgt, fov, reg, width=1024, height=768, spp=256,
                      aperture_radius=ap, focus_distance=fdist)
    im.save(os.path.join(RT_DIR, fname))
    var_items.append((im, label))
    print(f"  {fname:30s} ({time.time() - t1:.1f}s)")

make_grid(var_items, os.path.join(RT_DIR, "sheet_variations.png"), cols=2)

# Clean up temporary centered PLY
if os.path.exists(ply_path):
    os.remove(ply_path)

print(f"\nAll 16 path-traced renders + 4 contact sheets complete in {time.time() - t_start:.1f}s!")
