"""Inspect the finger mesh: print bounding box and vertex distribution along
each axis, so we can figure out where the fingertip inner surface lives.
"""
from pathlib import Path

import numpy as np
import yourdfpy

URDF = Path(__file__).parent / "3fg15ros2.urdf"

robot = yourdfpy.URDF.load(
    str(URDF),
    build_scene_graph=True,
    load_meshes=True,
    build_collision_scene_graph=False,
    load_collision_meshes=False,
    mesh_dir=str(URDF.parent),
)

# Inspect finger_link1 mesh in its LINK frame (i.e., apply visual origin only).
link = robot.link_map["finger_link1"]
for vis in link.visuals:
    print(f"\nvisual name: {vis.name}")
    print(f"visual origin xyz: {vis.origin[:3, 3]}")
    print(f"visual origin rot:\n{vis.origin[:3, :3]}")

# Pull the geometry from the scene at q=0 and report bounds in link frame.
robot.update_cfg({"base_to_finger1": 0.0})
scene = robot.scene
T_link = robot.get_transform("finger_link1")

for node in scene.graph.nodes_geometry:
    T_world, geom_name = scene.graph[node]
    if not geom_name.startswith("finger_link1"):
        continue
    geom = scene.geometry[geom_name]
    verts = np.asarray(geom.vertices)
    # World frame coords
    verts_h = np.hstack([verts, np.ones((len(verts), 1))])
    verts_w = (T_world @ verts_h.T).T[:, :3]
    print(f"\n=== {geom_name} ===")
    print(f"vert count: {len(verts)}")
    print(f"world XYZ min: {verts_w.min(axis=0)}")
    print(f"world XYZ max: {verts_w.max(axis=0)}")
    print(f"world XYZ range: {verts_w.max(axis=0) - verts_w.min(axis=0)}")
    # Radial distance from tool_mount Z axis
    r = np.sqrt(verts_w[:, 0] ** 2 + verts_w[:, 1] ** 2)
    print(f"radial r (m): min {r.min():.4f}, max {r.max():.4f}, median {np.median(r):.4f}")
    # Z distribution
    z = verts_w[:, 2]
    print(f"Z (m): min {z.min():.4f}, max {z.max():.4f}")
    # Histogram of Z
    bins = np.linspace(z.min(), z.max(), 11)
    hist, edges = np.histogram(z, bins=bins)
    print("Z histogram:")
    for i in range(len(hist)):
        print(f"  [{edges[i]:.4f}, {edges[i+1]:.4f}]: {hist[i]:5d} verts")
    # At each Z slice, what is the radial min?
    print("radial min by Z slice:")
    for i in range(len(edges) - 1):
        mask = (z >= edges[i]) & (z < edges[i + 1])
        if mask.sum() == 0:
            continue
        print(f"  [{edges[i]:.4f}, {edges[i+1]:.4f}]: r_min = {r[mask].min():.4f}, r_max = {r[mask].max():.4f}, n = {mask.sum()}")
    break
