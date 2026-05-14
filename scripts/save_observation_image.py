#!/usr/bin/env python3
"""Save images embedded in /observations to files."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
import rosbag2_py
from aic_model_interfaces.msg import Observation
from rclpy.node import Node
from rclpy.serialization import deserialize_message


OBSERVATION_TOPIC = "/observations"


def _wrench_and_cmd_summary(msg: Observation) -> str:
    """Human-readable wrench + reference TCP command for the same observation sample."""
    w = msg.wrist_wrench.wrench
    ref = msg.controller_state.reference_tcp_pose
    p = ref.position
    o = ref.orientation
    return (
        f"wrench F=[{w.force.x:.5f},{w.force.y:.5f},{w.force.z:.5f}] "
        f"T=[{w.torque.x:.5f},{w.torque.y:.5f},{w.torque.z:.5f}] | "
        f"cmd ref_tcp pos=[{p.x:.5f},{p.y:.5f},{p.z:.5f}] "
        f"quat_xyzw=[{o.x:.5f},{o.y:.5f},{o.z:.5f},{o.w:.5f}]"
    )


class ObservationImageWriter:
    def __init__(self, camera: str, output: Path, interval_sec: float, max_frames: int):
        if camera not in {"left", "center", "right"}:
            raise ValueError("camera must be one of: left, center, right")

        self.camera = camera
        self.output = output
        self.interval_sec = interval_sec
        self.max_frames = max_frames
        self.last_save_stamp = -float("inf")
        self.saved_count = 0

    @property
    def done(self) -> bool:
        return self.max_frames > 0 and self.saved_count >= self.max_frames

    def output_path(self) -> Path:
        output = str(self.output)
        if "{" in output:
            return Path(
                output.format(
                    camera=self.camera,
                    index=self.saved_count,
                    timestamp=int(time.time()),
                )
            )

        if self.max_frames == 1:
            return self.output

        return self.output.with_name(
            f"{self.output.stem}_{self.saved_count:06d}{self.output.suffix}"
        )

    def save_from_observation(self, msg: Observation) -> tuple[Path | None, str | None]:
        if self.done:
            return None, None

        if self.camera == "left":
            image_msg = msg.left_image
        elif self.camera == "center":
            image_msg = msg.center_image
        else:
            image_msg = msg.right_image

        stamp = image_msg.header.stamp.sec + image_msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:
            stamp = time.monotonic()
        if stamp - self.last_save_stamp < self.interval_sec:
            return None, None

        channels = 4 if image_msg.encoding in {"rgba8", "bgra8"} else 3
        image = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
            image_msg.height, image_msg.width, channels
        )
        if channels == 4:
            image = image[:, :, :3]

        output_path = self.output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"Failed to write image to {output_path}")

        self.last_save_stamp = stamp
        self.saved_count += 1
        return output_path, _wrench_and_cmd_summary(msg)


class ObservationImageSaver(Node):
    def __init__(self, camera: str, output: Path, interval_sec: float, max_frames: int):
        super().__init__("observation_image_saver")
        self._writer = ObservationImageWriter(camera, output, interval_sec, max_frames)
        self._subscription = self.create_subscription(
            Observation,
            OBSERVATION_TOPIC,
            self._observation_callback,
            10,
        )
        self.get_logger().info(
            f"Saving {camera}_image from {OBSERVATION_TOPIC} every {interval_sec}s to {output}"
        )

    @property
    def done(self) -> bool:
        return self._writer.done

    def _observation_callback(self, msg: Observation) -> None:
        output_path, extra = self._writer.save_from_observation(msg)
        if output_path is not None:
            self.get_logger().info(
                f"Saved {self._writer.camera}_image to {output_path} | {extra}"
            )


def _bag_storage_options(bag_path: Path, storage_id: str) -> rosbag2_py.StorageOptions:
    """Resolve rosbag2 StorageOptions for a bag directory or a single uncompressed .mcap file.

    ``metadata.yaml`` often lists ``*.mcap.zstd`` segments; the MCAP plugin expects raw MCAP
    bytes. After decompressing segments to ``*.mcap``, pass the path to that file here so we
    open it directly and do not go through the bag directory (which would still open zstd).
    """
    resolved = bag_path.expanduser().resolve()
    if resolved.is_file():
        if resolved.name.lower().endswith(".mcap.zstd"):
            raise RuntimeError(
                f"{resolved} is a zstd-compressed MCAP segment. "
                "Decompress to raw MCAP (e.g. `zstd -d path.mcap.zstd`) and pass the resulting "
                "`.mcap` file to --bag, not the `.mcap.zstd` path."
            )
        if resolved.suffix.lower() == ".mcap":
            return rosbag2_py.StorageOptions(uri=str(resolved), storage_id="mcap")
    return rosbag2_py.StorageOptions(uri=str(resolved), storage_id=storage_id)


def save_from_bag(args: argparse.Namespace) -> None:
    writer = ObservationImageWriter(
        args.camera,
        args.output,
        args.interval_sec,
        args.max_frames,
    )

    reader = rosbag2_py.SequentialReader()
    storage_options = _bag_storage_options(args.bag, args.storage_id)
    reader.open(
        storage_options,
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )

    topic_names = {topic.name for topic in reader.get_all_topics_and_types()}
    if OBSERVATION_TOPIC not in topic_names:
        raise RuntimeError(f"Bag does not contain {OBSERVATION_TOPIC}")

    while reader.has_next() and not writer.done:
        topic, data, _timestamp = reader.read_next()
        if topic != OBSERVATION_TOPIC:
            continue

        msg = deserialize_message(data, Observation)
        output_path, extra = writer.save_from_observation(msg)
        if output_path is not None:
            print(f"Saved {writer.camera}_image to {output_path} | {extra}")

    print(f"Saved {writer.saved_count} frame(s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--camera",
        choices=["left", "center", "right"],
        default="left",
        help="Image field from /observations to save.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/jianwen/dataset/observation_{camera}_{index:06d}.png"),
        help=(
            "Output image path. May include {camera}, {index}, and {timestamp}, "
            "e.g. /tmp/{camera}_{index:06d}.png"
        ),
    )
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=1.0,
        help="Seconds between saved frames.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to save. Use 0 to run until Ctrl-C.",
    )
    parser.add_argument(
        "--bag",
        type=Path,
        default=None,
        help=(
            "Offline source: rosbag2 directory (metadata.yaml + segments), or path to a "
            "single uncompressed .mcap file (use this after zstd -d *.mcap.zstd when the "
            "bag metadata still points at .mcap.zstd)."
        ),
    )
    parser.add_argument(
        "--storage-id",
        default="mcap",
        help="rosbag2 storage id for --bag, usually 'mcap' or 'sqlite3'.",
    )
    args, ros_args = parser.parse_known_args()

    if args.bag is not None:
        save_from_bag(args)
        return

    rclpy.init(args=ros_args)
    node = ObservationImageSaver(
        args.camera,
        args.output,
        args.interval_sec,
        args.max_frames,
    )
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
