"""Render the finalized 3FG15 URDF for visual sanity-check.

Produces:
  3fg15_axial.png    - looking down the mount axis (+Z), 3 poses side-by-side
  3fg15_side.png     - side view, 3 poses side-by-side
  3fg15_iso.png      - isometric, single pose, with frame axes overlay
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyrender as pr
import trimesh
import yourdfpy
from PIL import Image

URDF = Path(__file__).parent / "3fg15ros2.urdf"
OUT_DIR = Path(__file__).parent


def info(robot: yourdfpy.URDF) -> None:
    print(f"robot name : {robot.robot.name}")
    print(f"base link  : {robot.base_link}")
    print(f"actuated   : {list(robot.actuated_joint_names)}")
    for name, j in robot.joint_map.items():
        mimic = ""
        if j.mimic:
            mimic = f"  mimics {j.mimic.joint} x {j.mimic.multiplier}"
        limits = ""
        if j.limit is not None:
            limits = f"  [{j.limit.lower:+.3f}, {j.limit.upper:+.3f}]"
        print(f"  {name:24s} {j.type:8s} {j.parent:14s} -> {j.child:14s}{limits}{mimic}")


def axes_mesh(length: float = 0.04, radius: float = 0.002) -> pr.Mesh:
    """Three coloured cylinders along +X(red), +Y(green), +Z(blue)."""
    meshes = []
    for axis, color in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
        cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=12)
        # cylinder is along z; rotate so its axis aligns with the target axis
        T = np.eye(4)
        if axis == 0:  # +x
            T[:3, :3] = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])[:3, :3]
        elif axis == 1:  # +y
            T[:3, :3] = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])[:3, :3]
        T[:3, 3] = np.array([length / 2 if axis == 0 else 0,
                              length / 2 if axis == 1 else 0,
                              length / 2 if axis == 2 else 0])
        cyl.apply_transform(T)
        cyl.visual.face_colors = (np.array(color + (1.0,)) * 255).astype(np.uint8)
        meshes.append(cyl)
    combined = trimesh.util.concatenate(meshes)
    return pr.Mesh.from_trimesh(combined, smooth=False)


def build_scene(robot: yourdfpy.URDF, cfg: dict, show_axes: bool = False) -> pr.Scene:
    robot.update_cfg(cfg)
    scene_tm = robot.scene  # trimesh.Scene with current FK applied

    pr_scene = pr.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.4, 0.4, 0.4])

    # Map geometry-name -> trimesh
    for geom_name, geom in scene_tm.geometry.items():
        # Color slightly so they are visually distinguishable
        if "finger" in geom_name.lower():
            geom = geom.copy()
            geom.visual.face_colors = [180, 200, 230, 255]
        else:
            geom = geom.copy()
            geom.visual.face_colors = [200, 200, 200, 255]
        # find the world transform for this geometry via the scene graph
        for node in scene_tm.graph.nodes_geometry:
            t, g = scene_tm.graph[node]
            if g == geom_name:
                mesh = pr.Mesh.from_trimesh(geom, smooth=False)
                pr_scene.add(mesh, pose=t)
                break

    if show_axes:
        # axes at tool_mount (world identity)
        pr_scene.add(axes_mesh(length=0.06), pose=np.eye(4))
        # axes at base_link
        T = robot.get_transform("base_link")
        pr_scene.add(axes_mesh(length=0.04), pose=T)

    return pr_scene


def render_at(pr_scene: pr.Scene, eye, target, up, w=600, h=600):
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward = forward / np.linalg.norm(forward)
    up_world = np.asarray(up, float)
    right = np.cross(forward, up_world)
    right = right / np.linalg.norm(right)
    real_up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = real_up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye

    cam = pr.PerspectiveCamera(yfov=np.pi / 4.5)
    cam_node = pr_scene.add(cam, pose=pose)
    light = pr.DirectionalLight(color=np.ones(3), intensity=4.5)
    light_node = pr_scene.add(light, pose=pose)
    light2 = pr.DirectionalLight(color=np.ones(3), intensity=2.0)
    light2_node = pr_scene.add(light2, pose=np.eye(4))

    r = pr.OffscreenRenderer(viewport_width=w, viewport_height=h)
    color, _ = r.render(pr_scene)
    r.delete()

    pr_scene.remove_node(cam_node)
    pr_scene.remove_node(light_node)
    pr_scene.remove_node(light2_node)
    return color


def label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import ImageDraw, ImageFont

    pil = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([(0, 0), (pil.width, 36)], fill=(40, 40, 40))
    draw.text((10, 5), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)


def grid(images: list[np.ndarray]) -> np.ndarray:
    h = images[0].shape[0]
    w = images[0].shape[1]
    out = np.ones((h, w * len(images), 3), dtype=np.uint8) * 255
    for i, im in enumerate(images):
        if im.shape[2] == 4:
            im = im[..., :3]
        out[:, i * w : (i + 1) * w] = im
    return out


def main() -> int:
    if not URDF.exists():
        print(f"URDF not found: {URDF}", file=sys.stderr)
        return 1

    robot = yourdfpy.URDF.load(
        str(URDF),
        build_scene_graph=True,
        load_meshes=True,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
        mesh_dir=str(URDF.parent),
    )
    info(robot)

    j1 = robot.joint_map["base_to_finger1"]
    lo = j1.limit.lower  # URDF lower limit (= -pi)
    # Sweep from fully open (q1=0) toward URDF limit (q1=-pi).
    sweep = [0.0, -np.pi / 4, -np.pi / 2, -3 * np.pi / 4, lo]
    poses = [(f"q1 = {q:+.2f} rad ({np.degrees(q):+.0f} deg)", {"base_to_finger1": q}) for q in sweep]

    # Bounding box from the URDF (worst-case across poses)
    robot.update_cfg({"base_to_finger1": lo / 2})
    bounds = robot.scene.bounds
    center = bounds.mean(axis=0)
    extent = (bounds[1] - bounds[0]).max()
    print(f"scene center {center}, extent {extent:.4f} m")

    # AXIAL view: camera looking down +Z (the mount axis after the -pi/2 X rotation)
    # We expect fingers to fan around this axis.
    eye_axial = center + np.array([0.001, 0.001, extent * 1.8])
    target_axial = center
    up_axial = np.array([0.0, 1.0, 0.0])

    # SIDE view: camera at +X looking at -X
    eye_side = center + np.array([extent * 2.2, 0, 0])
    target_side = center
    up_side = np.array([0.0, 0.0, 1.0])

    axial_imgs, side_imgs = [], []
    for title, cfg in poses:
        scene = build_scene(robot, cfg, show_axes=False)
        img_a = render_at(scene, eye_axial, target_axial, up_axial, 600, 600)
        axial_imgs.append(label(img_a, f"axial   {title}"))

        scene = build_scene(robot, cfg, show_axes=False)
        img_s = render_at(scene, eye_side, target_side, up_side, 600, 600)
        side_imgs.append(label(img_s, f"side    {title}"))

    Image.fromarray(grid(axial_imgs)).save(OUT_DIR / "3fg15_axial.png")
    Image.fromarray(grid(side_imgs)).save(OUT_DIR / "3fg15_side.png")
    print(f"wrote {OUT_DIR / '3fg15_axial.png'}")
    print(f"wrote {OUT_DIR / '3fg15_side.png'}")

    # ISO view with frame axes, in closed pose
    scene = build_scene(robot, {"base_to_finger1": lo / 3}, show_axes=True)
    eye_iso = center + np.array([extent * 1.4, extent * 1.4, extent * 1.4])
    img_iso = render_at(scene, eye_iso, center, [0, 0, 1], 900, 720)
    Image.fromarray(label(img_iso, "isometric  RGB = XYZ at tool_mount (large) / base_link (small)")).save(
        OUT_DIR / "3fg15_iso.png"
    )
    print(f"wrote {OUT_DIR / '3fg15_iso.png'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
