#!/usr/bin/env python3
"""Convert a CheatCode ROS bag into a LeRobot dataset.

This expects a bag containing:
  - /observations: aic_model_interfaces/msg/Observation
  - /aic_controller/pose_commands: aic_control_interfaces/msg/MotionUpdate

The observations already contain the three camera images, joint states, and
controller state. CheatCode commands Cartesian pose targets, so this script
turns consecutive pose targets into velocity-style actions compatible with the
current RunACT policy code.
"""

from __future__ import annotations

import argparse
import math
import shutil
from bisect import bisect_right
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rosbag2_py
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


OBS_TOPIC = "/observations"
ACTION_TOPIC = "/aic_controller/pose_commands"


def stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def image_to_numpy(image_msg: Any, scale: float) -> np.ndarray:
    """Convert sensor_msgs/Image to resized uint8 HWC numpy array."""
    channels = 3
    if image_msg.encoding in ("rgba8", "bgra8"):
        channels = 4

    image = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
        image_msg.height, image_msg.width, channels
    )
    if channels == 4:
        image = image[:, :, :3]

    if scale != 1.0:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(image)


def quat_wxyz_from_pose(pose: Any) -> np.ndarray:
    q = pose.orientation
    return np.array([q.w, q.x, q.y, q.z], dtype=np.float64)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Return axis-angle rotation vector for a unit quaternion in wxyz order."""
    norm = np.linalg.norm(q)
    if norm == 0.0:
        return np.zeros(3, dtype=np.float32)

    q = q / norm
    if q[0] < 0.0:
        q = -q

    vector = q[1:]
    vector_norm = np.linalg.norm(vector)
    if vector_norm < 1e-9:
        return np.zeros(3, dtype=np.float32)

    angle = 2.0 * math.atan2(vector_norm, q[0])
    return (vector / vector_norm * angle).astype(np.float32)


def pose_position(pose: Any) -> np.ndarray:
    p = pose.position
    return np.array([p.x, p.y, p.z], dtype=np.float64)


def action_from_pose_pair(prev_msg: Any, curr_msg: Any) -> np.ndarray:
    prev_t = stamp_to_sec(prev_msg.header.stamp)
    curr_t = stamp_to_sec(curr_msg.header.stamp)
    dt = curr_t - prev_t
    if dt <= 1e-6:
        return np.zeros(6, dtype=np.float32)

    linear = (pose_position(curr_msg.pose) - pose_position(prev_msg.pose)) / dt

    prev_q = quat_wxyz_from_pose(prev_msg.pose)
    curr_q = quat_wxyz_from_pose(curr_msg.pose)
    delta_q = quat_multiply(curr_q, quat_conjugate(prev_q))
    angular = quat_to_rotvec(delta_q) / dt

    return np.concatenate([linear.astype(np.float32), angular.astype(np.float32)])


def state_from_observation(obs_msg: Any) -> np.ndarray:
    tcp_pose = obs_msg.controller_state.tcp_pose
    tcp_vel = obs_msg.controller_state.tcp_velocity
    joint_positions = list(obs_msg.joint_states.position)
    if len(joint_positions) < 7:
        joint_positions.extend([0.0] * (7 - len(joint_positions)))

    return np.array(
        [
            tcp_pose.position.x,
            tcp_pose.position.y,
            tcp_pose.position.z,
            tcp_pose.orientation.x,
            tcp_pose.orientation.y,
            tcp_pose.orientation.z,
            tcp_pose.orientation.w,
            tcp_vel.linear.x,
            tcp_vel.linear.y,
            tcp_vel.linear.z,
            tcp_vel.angular.x,
            tcp_vel.angular.y,
            tcp_vel.angular.z,
            *obs_msg.controller_state.tcp_error,
            *joint_positions[:7],
        ],
        dtype=np.float32,
    )


def make_features(image_shape: tuple[int, int, int]) -> dict[str, dict[str, Any]]:
    return {
        "observation.images.left_camera": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.images.center_camera": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.images.right_camera": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (26,),
            "names": [
                "tcp_pose.position.x",
                "tcp_pose.position.y",
                "tcp_pose.position.z",
                "tcp_pose.orientation.x",
                "tcp_pose.orientation.y",
                "tcp_pose.orientation.z",
                "tcp_pose.orientation.w",
                "tcp_velocity.linear.x",
                "tcp_velocity.linear.y",
                "tcp_velocity.linear.z",
                "tcp_velocity.angular.x",
                "tcp_velocity.angular.y",
                "tcp_velocity.angular.z",
                "tcp_error.x",
                "tcp_error.y",
                "tcp_error.z",
                "tcp_error.rx",
                "tcp_error.ry",
                "tcp_error.rz",
                "joint_positions.0",
                "joint_positions.1",
                "joint_positions.2",
                "joint_positions.3",
                "joint_positions.4",
                "joint_positions.5",
                "joint_positions.6",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": [
                "linear.x",
                "linear.y",
                "linear.z",
                "angular.x",
                "angular.y",
                "angular.z",
            ],
        },
    }


def read_bag(bag_path: Path, storage_id: str) -> tuple[list[Any], list[Any]]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )

    topic_types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    missing = [topic for topic in (OBS_TOPIC, ACTION_TOPIC) if topic not in topic_types]
    if missing:
        raise RuntimeError(f"Bag is missing required topic(s): {missing}")

    msg_types = {
        topic: get_message(type_name)
        for topic, type_name in topic_types.items()
        if topic in (OBS_TOPIC, ACTION_TOPIC)
    }

    observations = []
    actions = []
    while reader.has_next():
        topic, data, _bag_time = reader.read_next()
        if topic == OBS_TOPIC:
            observations.append(deserialize_message(data, msg_types[topic]))
        elif topic == ACTION_TOPIC:
            msg = deserialize_message(data, msg_types[topic])
            # CheatCode uses position targets. Ignore any unrelated velocity commands.
            if getattr(msg.trajectory_generation_mode, "mode", None) == 1:
                actions.append(msg)

    return observations, actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--repo-id", default="local/cheatcode_demo")
    parser.add_argument("--task", default="insert the cable into the target port")
    parser.add_argument("--fps", default=20, type=int)
    parser.add_argument("--image-scale", default=0.25, type=float)
    parser.add_argument("--storage-id", default="sqlite3")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    observations, pose_commands = read_bag(args.bag, args.storage_id)
    if not observations:
        raise RuntimeError(f"No observations found on {OBS_TOPIC}")
    if len(pose_commands) < 2:
        raise RuntimeError(f"Need at least two pose commands on {ACTION_TOPIC}")

    first_image = image_to_numpy(observations[0].left_image, args.image_scale)
    features = make_features(first_image.shape)

    if args.overwrite and args.root.exists():
        shutil.rmtree(args.root)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.root,
        fps=args.fps,
        robot_type="ur5e_aic",
        features=features,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=12,
        vcodec="h264",
    )

    command_times = [stamp_to_sec(msg.header.stamp) for msg in pose_commands]
    added = 0

    try:
        for obs in observations:
            obs_time = stamp_to_sec(obs.left_image.header.stamp)
            cmd_idx = bisect_right(command_times, obs_time) - 1
            if cmd_idx <= 0:
                continue

            frame = {
                "observation.images.left_camera": image_to_numpy(
                    obs.left_image, args.image_scale
                ),
                "observation.images.center_camera": image_to_numpy(
                    obs.center_image, args.image_scale
                ),
                "observation.images.right_camera": image_to_numpy(
                    obs.right_image, args.image_scale
                ),
                "observation.state": state_from_observation(obs),
                "action": action_from_pose_pair(
                    pose_commands[cmd_idx - 1], pose_commands[cmd_idx]
                ),
                "task": args.task,
            }
            dataset.add_frame(frame)
            added += 1

        if added == 0:
            raise RuntimeError("No synchronized observation/action frames were added")

        dataset.save_episode()
    finally:
        dataset.finalize()

    print(f"Wrote {added} frames to {args.root} ({args.repo_id})")


if __name__ == "__main__":
    main()
