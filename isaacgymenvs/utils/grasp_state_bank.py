"""Build CPU grasp candidates and load simulation-validated static reset banks.

This file can be run directly without importing Isaac Gym::

    python isaacgymenvs/utils/grasp_state_bank.py build-candidates \
        --data-root DATASET --output candidates.npz --sample-indices splits.json

Candidates are not static grasps. They must pass a separate simulator hold and
zero-velocity reset/retest before the default loader will accept them for reset.
No image data or pickle objects are read or written.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np


SCHEMA_NAME = "rapidhand.static_grasp_bank"
SCHEMA_VERSION = 1
VALIDATION_METHOD = "static_hold_zero_velocity_retest"
STATE_ARRAYS = ("q", "targets", "pose_hand")
SOURCE_ARRAYS = ("source_sample_index", "source_env_id", "source_episode_id", "source_episode_step")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_hash(name, value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("{} must be a lowercase SHA256 digest".format(name))


def _validate(arrays, metadata, require_validated=True):
    if metadata.get("schema_name") != SCHEMA_NAME or metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported grasp bank schema")
    if metadata.get("pose_frame") != "hand_BASE" or metadata.get("pose_layout") != "position_xyz_m,quaternion_xyzw":
        raise ValueError("Grasp bank must use hand_BASE metres and xyzw quaternions")
    if metadata.get("velocity_mode") != "zero_on_reset":
        raise ValueError("Only static zero-velocity reset banks are supported")
    names = metadata.get("joint_names")
    if not isinstance(names, list) or len(names) != 20 or len(set(names)) != 20 or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Grasp bank must declare 20 unique ordered joint names")
    if not isinstance(metadata.get("object_name"), str) or not metadata["object_name"]:
        raise ValueError("Missing object identity")
    scale = metadata.get("object_scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("object_scale must be positive and finite")
    for name in ("mesh_sha256", "hand_urdf_sha256"):
        _check_hash(name, metadata.get(name))
    for key in STATE_ARRAYS + SOURCE_ARRAYS:
        if key not in arrays:
            raise ValueError("Missing grasp bank array: " + key)
    n = len(arrays["q"])
    if n < 1:
        raise ValueError("Grasp bank contains no states")
    for key, width in (("q", 20), ("targets", 20), ("pose_hand", 7)):
        value = arrays[key]
        if value.shape != (n, width) or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError("{} must be finite floating point [N,{}]".format(key, width))
    norms = np.linalg.norm(arrays["pose_hand"][:, 3:], axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4, rtol=0):
        raise ValueError("Grasp bank quaternions must be normalized")
    for key in SOURCE_ARRAYS:
        value = arrays[key]
        if value.shape != (n,) or value.dtype.kind not in "iu" or (value < 0).any():
            raise ValueError(key + " must be nonnegative integer [N]")
    if metadata.get("count") != n:
        raise ValueError("Grasp bank metadata count mismatch")
    status = metadata.get("validation_status")
    if status not in ("candidate", "validated"):
        raise ValueError("Invalid validation_status")
    if require_validated and status != "validated":
        raise ValueError("Candidate grasp bank has not passed simulator static hold/reset validation")
    if status == "validated":
        report = metadata.get("validation")
        if not isinstance(report, dict) or report.get("method") != VALIDATION_METHOD:
            raise ValueError("Validated banks require a static hold/reset/retest report")
        for key in ("hold_steps", "retest_steps"):
            value = report.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("validation.{} must be a positive integer".format(key))
        if report.get("accepted_count") != n:
            raise ValueError("Validation accepted_count does not match arrays")
        if report.get("zero_velocities_before_retest") is not True:
            raise ValueError("Validation must repeat the hold after a zero-velocity reset")
        for key in ("max_translation_drift_m", "max_rotation_drift_deg", "max_center_distance_m"):
            value = report.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("validation.{} must be positive and finite".format(key))
    return n


def load_grasp_bank(path, *, expected_joint_names=None, expected_object_name=None,
                    expected_object_scale=None, expected_mesh_sha256=None,
                    expected_hand_urdf_sha256=None, expected_physics=None,
                    require_validated=True):
    """Return ``(arrays, metadata)``; reject candidates unless explicitly allowed.

    State keys: q [N,20], targets [N,20], pose_hand [N,7]. Provenance keys
    source_sample_index/env_id/episode_id/episode_step are integer vectors.
    Callers sample rows jointly and initialize all hand/object velocities to zero.
    """
    with np.load(Path(path), allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError("Missing metadata_json")
        raw = archive["metadata_json"]
        if raw.ndim != 0 or raw.dtype.kind not in "US":
            raise ValueError("metadata_json must be a scalar string")
        metadata = json.loads(str(raw.item()))
        arrays = {key: np.array(archive[key], copy=True) for key in STATE_ARRAYS + SOURCE_ARRAYS if key in archive.files}
    _validate(arrays, metadata, require_validated=require_validated)
    expected = {
        "joint_names": list(expected_joint_names) if expected_joint_names is not None else None,
        "object_name": expected_object_name,
        "mesh_sha256": expected_mesh_sha256,
        "hand_urdf_sha256": expected_hand_urdf_sha256,
    }
    for name, value in expected.items():
        if value is not None and metadata.get(name) != value:
            raise ValueError("Grasp bank {} is incompatible with this task".format(name))
    if expected_object_scale is not None and not math.isclose(metadata["object_scale"], float(expected_object_scale), rel_tol=0, abs_tol=1e-9):
        raise ValueError("Grasp bank object_scale is incompatible with this task")
    if expected_physics is not None:
        recorded = metadata.get("physics", {})
        for key, value in expected_physics.items():
            if key not in recorded or not math.isclose(float(recorded[key]), float(value), rel_tol=0, abs_tol=1e-9):
                raise ValueError("Grasp bank physics.{} is incompatible with this task".format(key))
    return arrays, metadata


def write_grasp_bank(path, arrays, metadata):
    """Validate then atomically save a candidate or validated bank without pickle."""
    arrays = {key: np.asarray(arrays[key]) for key in STATE_ARRAYS + SOURCE_ARRAYS}
    metadata = copy.deepcopy(metadata)
    _validate(arrays, metadata, require_validated=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)), **arrays)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def write_validated_grasp_bank(path, candidate_path, arrays, source_selection_indices, validation_report):
    """Save simulator-accepted settled states, carrying candidate provenance.

    ``arrays`` contains q, targets and pose_hand from the final accepted static
    state. ``source_selection_indices`` points into candidate rows, not source H5
    rows. The validator must reset those states with zero velocities and verify
    holding again before calling this function; it must not certify candidates
    solely from their recorded trajectory values.
    """
    source, metadata = load_grasp_bank(candidate_path, require_validated=False)
    chosen = np.asarray(source_selection_indices)
    if chosen.ndim != 1 or chosen.dtype.kind not in "iu" or len(chosen) < 1 or (chosen < 0).any() or (chosen >= len(source["q"])).any():
        raise ValueError("source_selection_indices must be nonempty valid candidate row indices")
    if len(np.unique(chosen)) != len(chosen):
        raise ValueError("Duplicate accepted candidate indices")
    result = {key: np.asarray(arrays[key], dtype=np.float32) for key in STATE_ARRAYS}
    for key in SOURCE_ARRAYS:
        result[key] = source[key][chosen]
    metadata["count"] = len(chosen)
    metadata["validation_status"] = "validated"
    metadata["validation"] = copy.deepcopy(validation_report)
    metadata["candidate_bank_sha256"] = _sha256(candidate_path)
    metadata["candidate_row_indices"] = chosen.astype(int).tolist()
    write_grasp_bank(path, result, metadata)


def _selected_sample_indices(path, split):
    if path is None:
        return None
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        values = json.loads(path.read_text())
        if isinstance(values, dict):
            if "indices" in values:
                values = values["indices"]
            if split not in values:
                raise ValueError("Sample index file has no split '{}'".format(split))
            values = values[split]
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iu" or len(values) == 0 or (values < 0).any():
        raise ValueError("Sample indices must be a nonempty list of nonnegative integers")
    if len(np.unique(values)) != len(values):
        raise ValueError("Sample indices contain duplicates")
    return values.astype(np.int64)


def _farthest_rotation_indices(quaternions, count, seed):
    """Deterministic quaternion-sign-invariant farthest point sampling on SO(3)."""
    count = min(int(count), len(quaternions))
    rng = np.random.default_rng(seed)
    chosen = np.empty(count, dtype=np.int64)
    nearest_cos = np.zeros(len(quaternions), dtype=np.float64)
    available = np.ones(len(quaternions), dtype=bool)
    current = int(rng.integers(len(quaternions)))
    for i in range(count):
        chosen[i] = current
        available[current] = False
        similarities = np.abs(np.einsum("ij,j->i", quaternions, quaternions[current])).clip(0, 1)
        nearest_cos = np.maximum(nearest_cos, similarities)
        if i + 1 < count:
            current = int(np.argmin(np.where(available, nearest_cos, np.inf)))
    return chosen


def build_candidates(data_root, output, *, max_candidates=512, seed=42,
                     max_center_distance=0.015, min_contact_fingers=2,
                     max_linear_speed=0.05, max_angular_speed=1.5,
                     sample_indices=None, split="train"):
    """Read only recorded states; select diverse finite nonterminal candidates.

    Grasp/contact/velocity filters are screening heuristics. Simulator validation
    is mandatory; low recorded velocity does not prove static force balance.
    """
    import h5py

    root = Path(data_root).expanduser().resolve()
    if Path(output).exists():
        raise FileExistsError("Candidate output already exists; choose a new path to preserve previous banks")
    source_metadata = json.loads((root / "metadata.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest.get("closed"):
        raise ValueError("Build candidates only from a closed/flushed dataset")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if not 0 <= min_contact_fingers <= 5:
        raise ValueError("min_contact_fingers must be between 0 and 5")
    for name, value in (("max_center_distance", max_center_distance), ("max_linear_speed", max_linear_speed), ("max_angular_speed", max_angular_speed)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be positive and finite")
    selected = _selected_sample_indices(sample_indices, split)
    declared_count = sum(int(shard["rows"]) for shard in manifest["shards"])
    if manifest.get("committed_rows") != declared_count:
        raise ValueError("Dataset manifest committed_rows mismatch")
    if selected is not None and selected.max() >= declared_count:
        raise ValueError("Sample index is outside the dataset")
    cfg = source_metadata["resolved_task_config"]["env"]
    object_names = {name for objects in source_metadata["objects_by_env"].values() for name in objects}
    if source_metadata.get("num_objects") != 1 or len(object_names) != 1:
        raise ValueError("Static grasp banks currently support one common object")
    texture = source_metadata.get("object_texture") or {}
    mesh_sha = texture.get("mesh_sha256")
    _check_hash("object_texture.mesh_sha256", mesh_sha)
    reference = np.asarray(cfg["objectPositionLocal"], dtype=np.float64)
    normal = np.asarray(cfg["palmNormalLocal"], dtype=np.float64)
    sensor_names = source_metadata["tactile_link_names"]
    finger_sensor_indices = [np.asarray([i for i, name in enumerate(sensor_names) if name.startswith(prefix)], dtype=np.int64)
                             for prefix in "TIMRL"]
    if min_contact_fingers and any(len(indices) == 0 for indices in finger_sensor_indices):
        raise ValueError("Cannot identify all five fingers from tactile sensor names")
    parts = {key: [] for key in STATE_ARRAYS + SOURCE_ARRAYS}
    count_offset = 0
    eligible_count = 0
    for shard in manifest["shards"]:
        rows = int(shard["rows"])
        global_indices = np.arange(count_offset, count_offset + rows, dtype=np.int64)
        choose = np.ones(rows, dtype=bool) if selected is None else np.isin(global_indices, selected)
        count_offset += rows
        if not choose.any():
            continue
        with h5py.File(root / shard["file"], "r") as handle:
            q = np.asarray(handle["state/joint_position"][:rows], dtype=np.float32)
            targets = np.asarray(handle["state/joint_targets"][:rows], dtype=np.float32)
            pose = np.asarray(handle["object/pose_hand"][:rows, 0], dtype=np.float32)
            velocity = np.asarray(handle["object/velocity_env"][:rows, 0], dtype=np.float32)
            finite = np.asarray(handle["quality/finite_state"][:rows], dtype=bool)
            done = np.asarray(handle["transition/done"][:rows], dtype=bool)
            terminal = np.asarray(handle["six_face/terminal"][:rows], dtype=bool)
            contact = np.asarray(handle["tactile/contact"][:rows], dtype=bool)
            quat_norm = np.linalg.norm(pose[:, 3:], axis=1)
            finite &= np.isfinite(q).all(1) & np.isfinite(targets).all(1) & np.isfinite(pose).all(1) & np.isfinite(velocity).all(1) & (quat_norm > 1e-8)
            center_distance = np.linalg.norm(pose[:, :3] - reference, axis=1)
            contact_count = sum(contact[:, indices].any(1).astype(np.int64) for indices in finger_sensor_indices)
            keep = choose & finite & ~done & ~terminal & (center_distance <= max_center_distance)
            keep &= ((pose[:, :3] * normal).sum(1) >= float(cfg["dropHeightLocal"]))
            keep &= (np.linalg.norm(velocity[:, :3], axis=1) <= max_linear_speed)
            keep &= (np.linalg.norm(velocity[:, 3:], axis=1) <= max_angular_speed)
            keep &= contact_count >= min_contact_fingers
            eligible_count += int(keep.sum())
            if not keep.any():
                continue
            pose = pose[keep].copy()
            pose[:, 3:] /= quat_norm[keep, None]
            parts["q"].append(q[keep])
            parts["targets"].append(targets[keep])
            parts["pose_hand"].append(pose)
            parts["source_sample_index"].append(global_indices[keep])
            for key, dataset_name in (("source_env_id", "env_id"), ("source_episode_id", "episode_id"), ("source_episode_step", "episode_step")):
                parts[key].append(np.asarray(handle["index/" + dataset_name][:rows], dtype=np.int64)[keep])
    if eligible_count == 0:
        raise ValueError("No candidates pass filters; inspect data before relaxing thresholds")
    arrays = {key: np.concatenate(parts[key]) for key in parts}
    chosen = _farthest_rotation_indices(arrays["pose_hand"][:, 3:].astype(np.float64), max_candidates, seed)
    arrays = {key: value[chosen] for key, value in arrays.items()}
    physics_keys = ("objectMass", "friction", "stiffness", "damping", "objectAngularDamping")
    metadata = {
        "schema_name": SCHEMA_NAME, "schema_version": SCHEMA_VERSION,
        "count": len(chosen), "pose_frame": "hand_BASE",
        "pose_layout": "position_xyz_m,quaternion_xyzw", "velocity_mode": "zero_on_reset",
        "joint_names": source_metadata["joint_names"], "object_name": next(iter(object_names)),
        "object_scale": source_metadata["object_scale"], "mesh_sha256": mesh_sha,
        "hand_urdf_sha256": source_metadata["hand_urdf_sha256"],
        "physics": {key: cfg[key] for key in physics_keys},
        "reference_center_hand": reference.tolist(),
        "validation_status": "candidate", "validation": None,
        "source": {"dataset_root": str(root), "run_id": root.name,
                   "manifest_sha256": _sha256(root / "manifest.json"),
                   "metadata_sha256": _sha256(root / "metadata.json"),
                   "checkpoint_sha256": source_metadata.get("checkpoint_sha256"),
                   "sample_indices_path": str(Path(sample_indices).resolve()) if sample_indices is not None else None,
                   "sample_indices_sha256": _sha256(sample_indices) if sample_indices is not None else None,
                   "sample_indices_split": split if sample_indices is not None else None},
        "screening": {"dataset_rows": declared_count, "selected_source_rows": declared_count if selected is None else len(selected),
                      "eligible_rows": eligible_count, "max_center_distance_m": max_center_distance,
                      "min_contact_fingers": min_contact_fingers, "max_linear_speed_m_s": max_linear_speed,
                      "max_angular_speed_rad_s": max_angular_speed, "nonterminal": True},
        "selection": {"method": "SO3_antipodal_farthest_point", "seed": seed, "max_candidates": max_candidates},
    }
    write_grasp_bank(output, arrays, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-candidates", help="CPU state-only screening, not simulator validation")
    build.add_argument("--data-root", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--max-candidates", type=int, default=512)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--max-center-distance", type=float, default=0.015)
    build.add_argument("--min-contact-fingers", type=int, default=2)
    build.add_argument("--max-linear-speed", type=float, default=0.05)
    build.add_argument("--max-angular-speed", type=float, default=1.5)
    build.add_argument("--sample-indices", type=Path)
    build.add_argument("--split", default="train")
    inspect = commands.add_parser("inspect", help="Validate schema and print metadata; explicitly permits candidates")
    inspect.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        _, metadata = load_grasp_bank(args.path, require_validated=False)
    else:
        metadata = build_candidates(args.data_root, args.output, max_candidates=args.max_candidates,
            seed=args.seed, max_center_distance=args.max_center_distance,
            min_contact_fingers=args.min_contact_fingers, max_linear_speed=args.max_linear_speed,
            max_angular_speed=args.max_angular_speed, sample_indices=args.sample_indices, split=args.split)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
