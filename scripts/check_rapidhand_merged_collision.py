#!/usr/bin/env python3
"""Independently verify the merged RapidHand URDF without Isaac Gym.

Requires NumPy. The default check compares the original asset with
vision_hand_merged_collision.urdf over zero pose and 200 reproducible random
poses. JSON goes to stdout, or to --output PATH. This does not read the build
report or import the generator: topology, transforms, and mass moments are
derived independently from the two URDFs.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = REPO_ROOT / "assets" / "rapidhand"
EXPECTED_SOURCE_MASS = 4.76259066756637


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(text, count=3):
    value = np.asarray([float(item) for item in text.split()], dtype=np.float64)
    require(value.shape == (count,) and np.isfinite(value).all(),
            "Expected {} finite numbers, got {!r}".format(count, text))
    return value


def transform(origin):
    """URDF fixed-axis roll/pitch/yaw, using explicit matrix products."""
    result = np.eye(4, dtype=np.float64)
    if origin is None:
        return result
    roll, pitch, yaw = vector(origin.get("rpy", "0 0 0"))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    result[:3, :3] = rz @ ry @ rx
    result[:3, 3] = vector(origin.get("xyz", "0 0 0"))
    return result


def element_signature(element):
    """Preserve attribute strings and child order, ignoring indentation only."""
    return (element.tag, tuple(sorted(element.attrib.items())),
            (element.text or "").strip(),
            tuple(element_signature(child) for child in element))


def raw_joint_blocks(text):
    blocks = {}
    for block in re.findall(r"<joint\b[^>]*>.*?</joint\s*>", text, flags=re.DOTALL):
        joint = ET.fromstring(block)
        name = joint.get("name")
        require(name not in blocks, "Duplicate raw joint block: {}".format(name))
        blocks[name] = block
    return blocks


class Robot:
    def __init__(self, path):
        self.path = path.resolve()
        self.text = self.path.read_text(encoding="utf-8")
        self.root = ET.fromstring(self.text)
        self.links = {link.get("name"): link for link in self.root.findall("link")}
        self.joints = self.root.findall("joint")
        require(len(self.links) == len(self.root.findall("link")),
                "Duplicate link name in {}".format(path))
        require(len({joint.get("name") for joint in self.joints}) == len(self.joints),
                "Duplicate joint name in {}".format(path))
        self.incoming = {}
        for joint in self.joints:
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            require(parent in self.links and child in self.links,
                    "Joint {} references an absent link".format(joint.get("name")))
            require(child not in self.incoming, "Multiple parent joints for {}".format(child))
            self.incoming[child] = joint
        roots = set(self.links) - set(self.incoming)
        require(len(roots) == 1, "Expected one root link in {}".format(path))
        self.base = next(iter(roots))
        self.ordered = []
        reached, pending = {self.base}, list(self.joints)
        while pending:
            ready = [joint for joint in pending if joint.find("parent").get("link") in reached]
            require(ready, "Disconnected or cyclic joint tree in {}".format(path))
            for joint in ready:
                child = joint.find("child").get("link")
                require(child not in reached, "Cycle at {}".format(child))
                reached.add(child)
                self.ordered.append(joint)
                pending.remove(joint)
        require(reached == set(self.links), "Unreachable links in {}".format(path))
        self.origins = {joint.get("name"): transform(joint.find("origin"))
                        for joint in self.joints}
        self.inertials = {name: self.read_inertial(link) for name, link in self.links.items()}

    @staticmethod
    def read_inertial(link):
        inertial = link.find("inertial")
        require(inertial is not None, "Missing inertial: {}".format(link.get("name")))
        mass = float(inertial.find("mass").get("value"))
        require(math.isfinite(mass) and mass > 0, "Invalid mass: {}".format(link.get("name")))
        values = {key: float(value) for key, value in inertial.find("inertia").attrib.items()}
        inertia = np.array([[values["ixx"], values["ixy"], values["ixz"]],
                            [values["ixy"], values["iyy"], values["iyz"]],
                            [values["ixz"], values["iyz"], values["izz"]]], dtype=np.float64)
        require(np.isfinite(inertia).all(), "Nonfinite inertia: {}".format(link.get("name")))
        eigenvalues = np.linalg.eigvalsh(inertia)
        require(eigenvalues[0] > 0, "Inertia not positive definite: {}".format(link.get("name")))
        require(eigenvalues[0] + eigenvalues[1] >= eigenvalues[2] - 1e-14,
                "Inertia violates triangle inequality: {}".format(link.get("name")))
        return mass, transform(inertial.find("origin")), inertia

    def forward_kinematics(self, positions):
        frames = {self.base: np.eye(4, dtype=np.float64)}
        for joint in self.ordered:
            name = joint.get("name")
            kind = joint.get("type")
            motion = np.eye(4, dtype=np.float64)
            if kind == "revolute":
                axis_element = joint.find("axis")
                axis = vector(axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0")
                norm = np.linalg.norm(axis)
                require(norm > 0, "Zero axis: {}".format(name))
                x, y, z = axis / norm
                skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                angle = positions[name]
                motion[:3, :3] = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
            else:
                require(kind == "fixed", "Unsupported joint type: {}".format(kind))
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            frames[child] = frames[parent] @ self.origins[name] @ motion
        return frames

    def mesh_path(self, mesh):
        filename = mesh.get("filename")
        require(filename and "://" not in filename, "Expected a local mesh filename")
        path = (self.path.parent / filename).resolve()
        require(path.is_file(), "Missing mesh: {}".format(path))
        return path


def mass_properties(robot, frames, names):
    """Accumulate second mass moments, independently of parallel-axis code."""
    mass = 0.0
    first_moment = np.zeros(3, dtype=np.float64)
    second_moment = np.zeros((3, 3), dtype=np.float64)
    for name in names:
        item_mass, inertial_frame, inertia = robot.inertials[name]
        world = frames[name] @ inertial_frame
        rotation, center = world[:3, :3], world[:3, 3]
        central_second = 0.5 * np.trace(inertia) * np.eye(3) - inertia
        mass += item_mass
        first_moment += item_mass * center
        second_moment += rotation @ central_second @ rotation.T + item_mass * np.outer(center, center)
    center = first_moment / mass
    central_second = second_moment - mass * np.outer(center, center)
    inertia_com = np.trace(central_second) * np.eye(3) - central_second
    inertia_origin = np.trace(second_moment) * np.eye(3) - second_moment
    return {"mass": np.asarray(mass), "com": center,
            "inertia_com": inertia_com, "inertia_origin": inertia_origin}


class Comparisons:
    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.max_errors = {}
        self.counts = Counter()

    def check(self, category, actual, expected, context):
        actual, expected = np.asarray(actual), np.asarray(expected)
        require(actual.shape == expected.shape, "Shape mismatch: {}".format(context))
        require(np.isfinite(actual).all() and np.isfinite(expected).all(),
                "Nonfinite value: {}".format(context))
        error = float(np.max(np.abs(actual - expected)))
        self.max_errors[category] = max(error, self.max_errors.get(category, 0.0))
        self.counts[category] += 1
        require(error <= self.tolerance,
                "{}: {} error {:.17g} exceeds {:.17g}".format(context, category, error, self.tolerance))

    def mass(self, category, actual, expected, context):
        for key in ("mass", "com", "inertia_com", "inertia_origin"):
            self.check(category + "_" + key, actual[key], expected[key], context)


def read_stl(path):
    """Load binary or ASCII STL triangles without a mesh-library dependency."""
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + count * 50:
            records = np.dtype([("normal", "<f4", (3,)),
                                ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            triangles = np.frombuffer(data, dtype=records, count=count, offset=84)["vertices"].astype(np.float64)
            require(count > 0, "Empty STL: {}".format(path))
            require(np.isfinite(triangles).all(), "Nonfinite STL vertices: {}".format(path))
            return triangles
    vertices = []
    for line in data.decode("ascii").splitlines():
        fields = line.split()
        if fields and fields[0].lower() == "vertex":
            require(len(fields) == 4, "Malformed ASCII STL vertex: {}".format(path))
            vertices.append([float(value) for value in fields[1:]])
    require(vertices and len(vertices) % 3 == 0, "Invalid or empty STL: {}".format(path))
    triangles = np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)
    require(np.isfinite(triangles).all(), "Nonfinite STL vertices: {}".format(path))
    return triangles


def visual_inventory(robot):
    result = {}
    for name, link in robot.links.items():
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            require(mesh is not None, "Expected mesh visual on {}".format(name))
            filename = mesh.get("filename")
            require(filename not in result, "Visual mesh filename is not unique: {}".format(filename))
            robot.mesh_path(mesh)
            result[filename] = (name, visual)
    return result


def run_check(args):
    source, merged = Robot(args.source), Robot(args.asset)
    checks = Comparisons(args.tolerance)
    require(len(source.links) == 41 and len(source.joints) == 40, "Unexpected source topology")
    fixed = [joint for joint in source.joints if joint.get("type") == "fixed"]
    movable = [joint for joint in source.joints if joint.get("type") != "fixed"]
    require(len(fixed) == 20 and len(movable) == 20, "Expected 20 source fixed and 20 movable joints")
    require(all(joint.get("type") == "revolute" for joint in movable), "Expected source revolute joints")
    attachments = {}
    parents_with_children = {joint.find("parent").get("link") for joint in source.joints}
    for joint in fixed:
        child, parent = joint.find("child").get("link"), joint.find("parent").get("link")
        require("TACTILE" in child or "CAMERA" in child, "Unexpected fixed attachment: {}".format(child))
        require(child not in parents_with_children, "Attachment is not a leaf: {}".format(child))
        attachments[child] = parent
    retained = set(source.links) - set(attachments)
    require(set(merged.links) == retained and len(merged.links) == 21, "Merged links differ from expected 21 parents")
    require(source.base == merged.base == "BASE", "Root link changed")
    require(not any("TACTILE" in name or "CAMERA" in name for name in merged.links),
            "Independent tactile/camera link remains")
    require(len(set(attachments.values())) == 14, "Expected 14 parents receiving attachments")
    require(len(merged.joints) == 20, "Expected exactly 20 merged joints")
    require([joint.get("name") for joint in merged.joints] == [joint.get("name") for joint in movable],
            "Movable joint names or order changed")
    source_blocks, merged_blocks = raw_joint_blocks(source.text), raw_joint_blocks(merged.text)
    for original, current in zip(movable, merged.joints):
        name = original.get("name")
        require(element_signature(original) == element_signature(current),
                "Joint attribute strings or elements changed: {}".format(name))
        require(source_blocks[name] == merged_blocks[name], "Joint raw XML block changed: {}".format(name))

    originals, current_visuals = visual_inventory(source), visual_inventory(merged)
    require(len(originals) == len(current_visuals) == 41, "Expected 41 visuals")
    require(set(originals) == set(current_visuals), "Visual mesh filenames changed")
    visual_pairs = []
    for filename, (original_owner, original) in originals.items():
        current_owner, current = current_visuals[filename]
        expected_owner = attachments.get(original_owner, original_owner)
        require(current_owner == expected_owner, "Wrong visual parent: {}".format(filename))
        require({key: value for key, value in original.attrib.items() if key != "name"}
                == {key: value for key, value in current.attrib.items() if key != "name"},
                "Visual attributes changed: {}".format(filename))
        require(tuple(element_signature(child) for child in original if child.tag != "origin")
                == tuple(element_signature(child) for child in current if child.tag != "origin"),
                "Visual geometry or material changed: {}".format(filename))
        original_origin = transform(original.find("origin"))
        checks.check("source_visual_identity_origin", original_origin, np.eye(4), filename)
        expected_origin = (source.incoming[original_owner].find("origin")
                           if original_owner in attachments else original.find("origin"))
        actual_origin = current.find("origin")
        require(actual_origin is not None and expected_origin is not None
                and actual_origin.attrib == expected_origin.attrib,
                "Visual origin strings changed: {}".format(filename))
        visual_pairs.append((filename, original_owner, original_origin,
                             current_owner, transform(actual_origin)))

    source_collision_paths = {source.mesh_path(mesh) for mesh in source.root.findall("./link/collision/geometry/mesh")}
    collision_paths, collision_stats = set(), []
    for name, link in merged.links.items():
        collisions = link.findall("collision")
        require(len(collisions) == 1, "Expected one collision on {}".format(name))
        collision = collisions[0]
        geometry = collision.find("geometry")
        require(geometry is not None and len(geometry) == 1 and geometry[0].tag == "mesh",
                "Expected one collision mesh on {}".format(name))
        mesh = geometry[0]
        path = merged.mesh_path(mesh)
        require(path.suffix.lower() == ".stl", "Collision is not STL: {}".format(path))
        require(path not in source_collision_paths, "Collision still uses source mesh: {}".format(name))
        require(path not in collision_paths, "Collision file shared between links: {}".format(path))
        collision_paths.add(path)
        scale = vector(mesh.get("scale", "1 1 1"))
        require(np.all(scale > 0), "Invalid mesh scale: {}".format(name))
        frame = transform(collision.find("origin"))
        triangles = read_stl(path)
        vertices = triangles.reshape(-1, 3) * scale
        vertices = vertices @ frame[:3, :3].T + frame[:3, 3]
        require(np.all(np.ptp(vertices, axis=0) > 0), "Degenerate collision bounds: {}".format(name))
        collision_stats.append({"link": name, "file": str(path), "triangles": len(triangles),
                                "unique_vertices": len(np.unique(triangles.reshape(-1, 3), axis=0)),
                                "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]})
    require(len(collision_paths) == 21, "Expected 21 distinct collision files")

    groups = {name: [name] for name in merged.links}
    for child, parent in attachments.items():
        groups[parent].append(child)
    group_frames = {name: np.eye(4) for name in retained}
    for child in attachments:
        group_frames[child] = source.origins[source.incoming[child].get("name")]
    group_properties = {}
    for parent, members in groups.items():
        expected = mass_properties(source, group_frames, members)
        actual = mass_properties(merged, {parent: np.eye(4)}, [parent])
        checks.mass("group_local", actual, expected, parent)
        group_properties[parent] = {"members": members, "mass": float(actual["mass"]),
                                    "com": actual["com"].tolist()}
    source_mass = sum(item[0] for item in source.inertials.values())
    merged_mass = sum(item[0] for item in merged.inertials.values())
    checks.check("source_expected_mass", source_mass, EXPECTED_SOURCE_MASS, "source mass")
    checks.check("total_mass", merged_mass, source_mass, "total mass")

    limits = [joint.find("limit") for joint in movable]
    lower = np.array([float(limit.get("lower")) for limit in limits])
    upper = np.array([float(limit.get("upper")) for limit in limits])
    require(np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower <= upper),
            "Invalid source joint limits")
    rng = np.random.default_rng(args.seed)
    poses = np.vstack([np.zeros((1, len(movable))), rng.uniform(lower, upper, size=(args.random_poses, len(movable)))])
    joint_names = [joint.get("name") for joint in movable]
    for pose_index, pose in enumerate(poses):
        positions = dict(zip(joint_names, pose))
        original_frames = source.forward_kinematics(positions)
        merged_frames = merged.forward_kinematics(positions)
        for name in merged.links:
            checks.check("retained_link_fk", merged_frames[name], original_frames[name],
                         "pose {} link {}".format(pose_index, name))
        for filename, original_owner, original_origin, current_owner, current_origin in visual_pairs:
            checks.check("visual_world_transform", merged_frames[current_owner] @ current_origin,
                         original_frames[original_owner] @ original_origin,
                         "pose {} visual {}".format(pose_index, filename))
        for parent, members in groups.items():
            checks.mass("group_world", mass_properties(merged, merged_frames, [parent]),
                        mass_properties(source, original_frames, members),
                        "pose {} group {}".format(pose_index, parent))
        checks.mass("whole_hand_world", mass_properties(merged, merged_frames, merged.links),
                    mass_properties(source, original_frames, source.links),
                    "pose {} whole hand".format(pose_index))

    return {
        "passed": True,
        "source": str(source.path),
        "asset": str(merged.path),
        "source_sha256": hashlib.sha256(source.path.read_bytes()).hexdigest(),
        "asset_sha256": hashlib.sha256(merged.path.read_bytes()).hexdigest(),
        "absolute_tolerance": args.tolerance,
        "random_seed": args.seed,
        "poses_checked": len(poses),
        "random_poses_within_limits": args.random_poses,
        "zero_pose_checked": True,
        "movable_joint_raw_xml_unchanged": True,
        "movable_joint_attribute_strings_unchanged": True,
        "movable_joint_order": joint_names,
        "source_links": len(source.links),
        "merged_links": len(merged.links),
        "removed_fixed_joints": len(fixed),
        "merged_attachment_links": len(attachments),
        "receiving_parent_links": len(set(attachments.values())),
        "retained_visuals": len(current_visuals),
        "collision_mesh_files": len(collision_paths),
        "source_mass_kg": source_mass,
        "merged_mass_kg": merged_mass,
        "maximum_absolute_errors": checks.max_errors,
        "comparison_counts": dict(checks.counts),
        "mass_groups": group_properties,
        "collision_geometry": collision_stats,
        "scope": "Offline URDF, geometry loading, kinematics, and inertia equivalence; no simulator run or collision-approximation accuracy claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ASSET_ROOT / "urdf" / "vision_hand.urdf")
    parser.add_argument("--asset", type=Path, default=ASSET_ROOT / "urdf" / "vision_hand_merged_collision.urdf")
    parser.add_argument("--random-poses", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--tolerance", type=float, default=1e-11)
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    if args.random_poses < 0:
        parser.error("--random-poses must be nonnegative")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")
    try:
        report = run_check(args)
    except Exception as error:
        report = {"passed": False, "source": str(args.source.resolve()),
                  "asset": str(args.asset.resolve()), "error": str(error),
                  "error_type": type(error).__name__}
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print("{}: {}".format("PASS" if report["passed"] else "FAIL", args.output), file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
