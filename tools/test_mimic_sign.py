"""Render the 3FG15 with mimic multiplier = -1 vs +1 to see which produces
3-fold symmetric closing motion. Writes 3fg15_mimic_compare.png.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyrender as pr
import trimesh
import yourdfpy
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
URDF = HERE / "3fg15ros2.urdf"


def make_variant(out_path: Path, multiplier: float) -> None:
    text = URDF.read_text()
    # Replace both mimic lines (they are identical in the source URDF)
    new = text.replace(
        '<mimic joint="base_to_finger1" multiplier="-1.0" offset="0.0" />',
        f'<mimic joint="base_to_finger1" multiplier="{multiplier:+.1f}" offset="0.0" />',
    )
    out_path.write_text(new)


def render(robot: yourdfpy.URDF, cfg: dict, eye, target, up, w=420, h=420):
    robot.update_cfg(cfg)
    scene_tm = robot.scene
    pr_scene = pr.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.45, 0.45, 0.45])
    for geom_name, geom in scene_tm.geometry.items():
        g = geom.copy()
        g.visual.face_colors = (
            [180, 200, 230, 255] if "finger" in geom_name.lower() else [200, 200, 200, 255]
        )
        for node in scene_tm.graph.nodes_geometry:
            t, gname = scene_tm.graph[node]
            if gname == geom_name:
                pr_scene.add(pr.Mesh.from_trimesh(g, smooth=False), pose=t)
                break

    fwd = np.asarray(target) - np.asarray(eye)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up))
    right /= np.linalg.norm(right)
    u = np.cross(right, fwd)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = u
    pose[:3, 2] = -fwd
    pose[:3, 3] = eye
    pr_scene.add(pr.PerspectiveCamera(yfov=np.pi / 4.5), pose=pose)
    pr_scene.add(pr.DirectionalLight(color=np.ones(3), intensity=4.5), pose=pose)
    r = pr.OffscreenRenderer(viewport_width=w, viewport_height=h)
    color, _ = r.render(pr_scene)
    r.delete()
    return color


def label(img, text):
    pil = Image.fromarray(img[..., :3]).convert("RGB")
    d = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    d.rectangle([(0, 0), (pil.width, 30)], fill=(40, 40, 40))
    d.text((8, 4), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)


def grid(rows):
    H = sum(r[0].shape[0] for r in rows)
    W = max(sum(im.shape[1] for im in r) for r in rows)
    out = np.full((H, W, 3), 255, dtype=np.uint8)
    y = 0
    for r in rows:
        x = 0
        for im in r:
            out[y : y + im.shape[0], x : x + im.shape[1]] = im
            x += im.shape[1]
        y += r[0].shape[0]
    return out


def main():
    qs = [0.0, -np.pi / 4, -np.pi / 2, -3 * np.pi / 4, -np.pi]
    eye = np.array([0.001, 0.001, 0.4])
    target = np.array([0.0, 0.0, 0.083])
    up = np.array([0.0, 1.0, 0.0])

    rows = []
    for mult in (-1.0, +1.0):
        variant = HERE / f"_tmp_mimic_{mult:+.0f}.urdf"
        make_variant(variant, mult)
        robot = yourdfpy.URDF.load(
            str(variant),
            build_scene_graph=True,
            load_meshes=True,
            build_collision_scene_graph=False,
            load_collision_meshes=False,
            mesh_dir=str(URDF.parent),
        )
        imgs = []
        for q in qs:
            img = render(robot, {"base_to_finger1": q}, eye, target, up)
            imgs.append(label(img, f"mimic={mult:+.0f}   q1={np.degrees(q):+.0f} deg"))
        rows.append(imgs)
        variant.unlink()

    Image.fromarray(grid(rows)).save(HERE / "3fg15_mimic_compare.png")
    print("wrote", HERE / "3fg15_mimic_compare.png")


if __name__ == "__main__":
    main()
