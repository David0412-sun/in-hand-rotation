#!/usr/bin/env python3
"""Build a 21-body collision asset directly from the original Vision hand URDF.

Fixed tactile/camera attachments become part of their parent link. Every retained
link gets one low-vertex convex collision mesh. Visual meshes and all movable
joint XML are preserved; inertias are combined using rigid transforms and the
parallel-axis theorem, never estimated from the simplified collision geometry.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from build_rapidhand_lowpoly_collision import (
    read_stl, simplify, encode_stl, distance_to_convex_hull,
    max_coplanar_polygon_vertices, STL_DTYPE,
)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/rapidhand"
SOURCE = ASSETS / "urdf/vision_hand.urdf"
OUTPUT = ASSETS / "urdf/vision_hand_merged_collision.urdf"
MESH_DIR = ASSETS / "meshes/collision_merged"
REPORT = ASSETS / "collision_merged_report.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vector(element, attribute, default):
    return np.fromstring(element.get(attribute, default), sep=" ", dtype=np.float64)


def transform(origin):
    if origin is None:
        return np.eye(4)
    xyz = vector(origin, "xyz", "0 0 0")
    r, p, y = vector(origin, "rpy", "0 0 0")
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    result = np.eye(4)
    result[:3, :3] = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    result[:3, 3] = xyz
    return result


def number(value):
    return format(float(value), ".17g")


def numbers(values):
    return " ".join(number(value) for value in values)


def merged_inertial(members, links):
    parts = []
    for name, attachment in members:
        inertial = links[name].find("inertial")
        mass = float(inertial.find("mass").get("value"))
        pose = attachment @ transform(inertial.find("origin"))
        attrs = inertial.find("inertia").attrib
        ixx, ixy, ixz, iyy, iyz, izz = (float(attrs[key]) for key in
                                       ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
        matrix = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        parts.append((mass, pose[:3, 3], pose[:3, :3] @ matrix @ pose[:3, :3].T))
    mass = sum(part[0] for part in parts)
    center = sum(m * c for m, c, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, tensor in parts:
        d = c - center
        inertia += tensor + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    inertia = (inertia + inertia.T) * 0.5
    eigenvalues = np.linalg.eigvalsh(inertia)
    if mass <= 0 or eigenvalues[0] <= 0 or eigenvalues[-1] > eigenvalues[:2].sum() + 1e-12:
        raise ValueError("Invalid merged inertia")
    result = ET.Element("inertial")
    ET.SubElement(result, "origin", xyz=numbers(center), rpy="0 0 0")
    ET.SubElement(result, "mass", value=number(mass))
    ET.SubElement(result, "inertia", **{
        "i" + "xyz"[i] + "xyz"[j]: number(inertia[i, j])
        for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    })
    return result


def xml_block_pattern(tag, name):
    return re.compile(r'<'+tag+r'\s+name="'+re.escape(name)+r'"[^>]*>.*?</'+tag+r'>', re.DOTALL)


def moved_visual(visual, fixed_joint, source_name):
    result = copy.deepcopy(visual)
    # These source assets have identity visual origins. Preserve the *literal*
    # fixed-joint XYZ/RPY; never snap rounded source angles to pi or pi/2.
    if not np.array_equal(transform(result.find("origin")), np.eye(4)):
        raise ValueError("Expected identity source visual origin: " + source_name)
    old = result.find("origin")
    if old is not None:
        result.remove(old)
    result.insert(0, copy.deepcopy(fixed_joint.find("origin")))
    result.set("name", "merged_from_" + source_name)
    return result


def sample_gap_fill(vertices, hull, pieces):
    """Sample added surface outside the union of original per-component hulls.

    This is a diagnostic, NOT a certified Hausdorff bound: merging into one hull
    can bridge slots between the housing and its fixed attachments.
    """
    if len(pieces) == 1:
        return 0.0
    tris = vertices[hull.simplices]
    samples = np.vstack((vertices, tris.mean(axis=1),
                         (tris[:, 0] + tris[:, 1]) / 2,
                         (tris[:, 1] + tris[:, 2]) / 2,
                         (tris[:, 2] + tris[:, 0]) / 2))
    nearest = np.full(len(samples), np.inf)
    for points, source_hull in pieces:
        # Bounded temporary arrays for detailed original hulls.
        for start in range(0, len(samples), 64):
            sl = slice(start, start + 64)
            nearest[sl] = np.minimum(nearest[sl], robust_hull_distance(samples[sl], points, source_hull))
    return float(nearest.max()) * 1000


def robust_hull_distance(points, vertices, hull):
    """Point-to-hull distance that also handles very thin CAD hull triangles.

    Cross-product barycentrics avoid subtracting almost equal dot products in
    the usual Gram determinant. Exactly degenerate faces contribute their edges.
    """
    a, b, c = np.moveaxis(vertices[hull.simplices], 1, 0)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    area2 = np.einsum("fi,fi->f", normal, normal)
    valid = area2 > 0
    denominator = np.where(valid, area2, 1.0)
    pa = points[:, None, :] - a
    plane_normal = hull.equations[:, :3]
    signed = np.einsum("nfi,fi->nf", pa, plane_normal)
    projected = pa - signed[..., None] * plane_normal
    v = np.einsum("nfi,fi->nf", np.cross(projected, ac), normal) / denominator
    w = np.einsum("nfi,fi->nf", np.cross(ab, projected), normal) / denominator
    interior = valid & (v >= -1e-10) & (w >= -1e-10) & (v + w <= 1 + 1e-10)
    squared = np.where(interior, signed * signed, np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        delta = points[:, None, :] - start
        length2 = np.einsum("fi,fi->f", edge, edge)
        alpha = np.clip(np.einsum("nfi,fi->nf", delta, edge) / np.maximum(length2, 1e-300), 0, 1)
        residual = delta - alpha[..., None] * edge
        squared = np.minimum(squared, np.einsum("nfi,nfi->nf", residual, residual))
    result = np.sqrt(squared.min(axis=1))
    result[np.all(points @ plane_normal.T + hull.equations[:, 3] <= 1e-12, axis=1)] = 0
    return result


def build():
    source_bytes = SOURCE.read_bytes()
    source_text = source_bytes.decode()
    tree = ET.fromstring(source_text)
    links = {element.get("name"): element for element in tree.findall("link")}
    joints = tree.findall("joint")
    attachments = {joint.find("child").get("link"): joint for joint in joints
                   if joint.get("type") == "fixed"}
    if len(links) != 41 or len(attachments) != 20:
        raise ValueError("Unexpected source hand topology")
    parent_links = {joint.find("parent").get("link") for joint in joints}
    for name in attachments:
        if name in parent_links or not any(word in name.lower() for word in ("tactile", "camera")):
            raise ValueError("Only fixed leaf tactile/camera attachments may be merged")
    retained = [name for name in links if name not in attachments]
    groups = {name: [(name, np.eye(4))] for name in retained}
    frames = {}
    for name, joint in attachments.items():
        parent = joint.find("parent").get("link")
        pose = transform(joint.find("origin"))
        groups[parent].append((name, pose))
        frames[name] = dict(parent_link=parent, removed_fixed_joint=joint.get("name"),
                            origin=dict(joint.find("origin").attrib),
                            transform_parent_from_frame=pose.tolist(),
                            kind="tactile" if "tactile" in name.lower() else "camera")
    outputs = {}
    output_text = source_text
    report = dict(source_urdf=str(SOURCE.relative_to(ROOT)), source_sha256=sha(source_bytes),
                  output_urdf=str(OUTPUT.relative_to(ROOT)),
                  algorithm="One inscribed low-vertex hull per retained link, from transformed original collision components",
                  before=dict(links=41, movable_joints=20, fixed_joints=20, collision_shapes=41),
                  after=dict(links=21, movable_joints=20, fixed_joints=0, collision_shapes=21),
                  error_reference="Convex hull of original components transformed into their parent link frame; not the nonconvex component union",
                  preferred_inward_error_mm=0.5, maximum_inward_error_mm=1.0,
                  maximum_vertices=64, maximum_coplanar_polygon_vertices=32,
                  independent_tactile_sensors=0,
                  note="The original runtime requires independent tactile/camera bodies; this standalone asset is not enabled by default.",
                  merged_frames=frames, links=[])
    geometry_cache = {}
    for name, members in groups.items():
        parent = copy.deepcopy(links[name])
        parent.tail = None
        if len(members) > 1:
            parent.remove(parent.find("inertial"))
            parent.insert(0, merged_inertial(members, links))
        pieces, sources = [], []
        for member_name, attachment in members:
            member = links[member_name]
            if member_name != name:
                for visual in member.findall("visual"):
                    parent.append(moved_visual(visual, attachments[member_name], member_name))
            collisions = member.findall("collision")
            if len(collisions) != 1 or collisions[0].find("geometry/mesh") is None:
                raise ValueError("Expected one source collision mesh per link: " + member_name)
            collision = collisions[0]
            mesh = collision.find("geometry/mesh")
            path = (SOURCE.parent / mesh.get("filename")).resolve()
            triangles, source_hash = read_stl(path)
            points = np.unique(triangles.reshape(-1, 3), axis=0)
            points *= vector(mesh, "scale", "1 1 1")
            pose = attachment @ transform(collision.find("origin"))
            points = points @ pose[:3, :3].T + pose[:3, 3]
            piece_hull = ConvexHull(points)
            points = points[piece_hull.vertices]
            pieces.append((points, ConvexHull(points)))
            sources.append(dict(link=member_name, mesh=str(path.relative_to(ROOT)),
                                sha256=source_hash, triangles=len(triangles)))
        all_points = np.unique(np.vstack([points for points, _ in pieces]), axis=0)
        source_hull = ConvexHull(all_points)
        source_vertices = all_points[source_hull.vertices]
        cache_key = sha(source_vertices.tobytes())
        if cache_key not in geometry_cache:
            candidate, hull, error = simplify(source_vertices)
            data, triangles_count = encode_stl(candidate, hull)
            # Verify the actual exported float32 STL, not only the float64 model.
            stored = np.frombuffer(data, dtype=STL_DTYPE, offset=84)["vertices"]
            stored = np.unique(stored.reshape(-1, 3).astype(np.float64), axis=0)
            stored_hull = ConvexHull(stored)
            max_error = float(distance_to_convex_hull(source_vertices, stored, stored_hull).max())
            outward = max(0.0, float(np.max(stored @ source_hull.equations[:, :3].T
                                            + source_hull.equations[:, 3])))
            polygon_vertices = max_coplanar_polygon_vertices(stored_hull)
            if max_error > 0.001 + 1e-8 or outward > 2e-8 or polygon_vertices > 32:
                raise ValueError("Exported mesh failed geometry bounds: " + name)
            gap = sample_gap_fill(stored, stored_hull, pieces)
            stats = dict(source_component_count=len(members), source_convex_hull_vertices=len(source_vertices),
                         vertices=len(stored), triangles=triangles_count,
                         max_coplanar_polygon_vertices=polygon_vertices,
                         max_inward_error_mm=max_error * 1000,
                         max_outward_rounding_error_mm=outward * 1000,
                         sampled_gap_fill_distance_mm=gap,
                         gap_fill_is_sampled_not_a_global_bound=True,
                         convex_hull_volume_ratio=stored_hull.volume / source_hull.volume)
            geometry_cache[cache_key] = data, stats
        data, stats = geometry_cache[cache_key]
        path = MESH_DIR / (name + ".stl")
        outputs[path] = data
        for collision in parent.findall("collision"):
            parent.remove(collision)
        collision = ET.SubElement(parent, "collision", name=name + "_merged_collision")
        ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "mesh", filename="../meshes/collision_merged/" + path.name)
        replacement = ET.tostring(parent, encoding="unicode")
        output_text, count = xml_block_pattern("link", name).subn(lambda _: replacement, output_text)
        if count != 1:
            raise ValueError("Expected one source link block: " + name)
        report["links"].append(dict(stats, name=name, sources=sources,
                                    output_mesh=str(path.relative_to(ROOT)), sha256=sha(data)))
        print("{}: {} components -> {} vertices / {} triangles, inward {:.4f} mm, sampled gap-fill {:.4f} mm".format(
            name, len(members), stats["vertices"], stats["triangles"],
            stats["max_inward_error_mm"], stats["sampled_gap_fill_distance_mm"]), flush=True)
    for name, joint in attachments.items():
        output_text, count = xml_block_pattern("link", name).subn("", output_text)
        if count != 1:
            raise ValueError("Expected one attachment link: " + name)
        output_text, count = xml_block_pattern("joint", joint.get("name")).subn("", output_text)
        if count != 1:
            raise ValueError("Expected one attachment joint: " + joint.get("name"))
    for joint in joints:
        if joint.get("type") != "fixed":
            pattern = xml_block_pattern("joint", joint.get("name"))
            if pattern.search(output_text).group() != pattern.search(source_text).group():
                raise ValueError("Movable joint XML changed: " + joint.get("name"))
    output_text = output_text.replace('<robot name="vision_hand">',
        '<robot name="vision_hand">\n  <!-- Independent merged collision variant. '
        '20 movable joint XML blocks are unchanged; fixed sensor frames are recorded '
        'in collision_merged_report.json. -->', 1)
    parsed = ET.fromstring(output_text)
    if len(parsed.findall("link")) != 21 or len(parsed.findall("joint")) != 20:
        raise ValueError("Unexpected output topology")
    report["source_mass_kg"] = sum(float(link.find("inertial/mass").get("value")) for link in links.values())
    report["output_mass_kg"] = sum(float(link.find("inertial/mass").get("value")) for link in parsed.findall("link"))
    report["source_collision_triangles"] = sum(s["triangles"] for item in report["links"] for s in item["sources"])
    report["output_collision_triangles"] = sum(item["triangles"] for item in report["links"])
    report["movable_joint_xml_identical"] = True
    report["visual_count"] = len(parsed.findall("link/visual"))
    outputs[OUTPUT] = output_text.encode()
    outputs[REPORT] = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Rebuild in memory and verify saved bytes without writing")
    args = parser.parse_args()
    outputs = build()
    for path, data in outputs.items():
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                raise SystemExit("Missing/different generated file: " + str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print(("Verified" if args.check else "Wrote") + " {} files; original asset untouched".format(len(outputs)))


if __name__ == "__main__":
    main()
