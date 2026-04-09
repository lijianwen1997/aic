#!/usr/bin/env python3

import sys
import time

import rclpy
from aic_control_interfaces.msg import MotionUpdate, TargetMode, TrajectoryGenerationMode
from aic_control_interfaces.srv import ChangeTargetMode
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class MoveToObservationPoseNode(Node):
    """Send one Cartesian pose target to place the camera view over board+cable."""

    def __init__(self):
        super().__init__("move_to_observation_pose_node")

        self.controller_namespace = self.declare_parameter(
            "controller_namespace", "aic_controller"
        ).value
        self.target_frame = self.declare_parameter("target_frame", "base_link").value

        # A safe default "look-at-workcell" pose.
        self.target_x = float(self.declare_parameter("target_x", -0.40).value)
        self.target_y = float(self.declare_parameter("target_y", 0.12).value)
        self.target_z = float(self.declare_parameter("target_z", 0.40).value)

        # Tool-down orientation.
        self.target_qx = float(self.declare_parameter("target_qx", -0.707).value)
        self.target_qy = float(self.declare_parameter("target_qy", -0.707).value)
        self.target_qz = float(self.declare_parameter("target_qz", 0.0).value)
        self.target_qw = float(self.declare_parameter("target_qw", 0.0).value)

        self.pose_pub = self.create_publisher(
            MotionUpdate, f"/{self.controller_namespace}/pose_commands", 10
        )
        self.change_mode_client = self.create_client(
            ChangeTargetMode, f"/{self.controller_namespace}/change_target_mode"
        )

    def wait_for_controller(self):
        while self.pose_pub.get_subscription_count() == 0:
            self.get_logger().info(
                f"Waiting for subscriber on /{self.controller_namespace}/pose_commands..."
            )
            time.sleep(1.0)

        while not self.change_mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(
                f"Waiting for service /{self.controller_namespace}/change_target_mode..."
            )

    def set_cartesian_mode(self):
        req = ChangeTargetMode.Request()
        req.target_mode.mode = TargetMode.MODE_CARTESIAN
        future = self.change_mode_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError("Failed to switch controller to Cartesian mode.")

    def build_motion_update(self) -> MotionUpdate:
        msg = MotionUpdate()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.target_frame
        msg.pose = Pose(
            position=Point(x=self.target_x, y=self.target_y, z=self.target_z),
            orientation=Quaternion(
                x=self.target_qx, y=self.target_qy, z=self.target_qz, w=self.target_qw
            ),
        )
        msg.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION

        # Moderate Cartesian impedance for smooth motion.
        msg.target_stiffness = [
            100.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            100.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            100.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            50.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            50.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            50.0,
        ]
        msg.target_damping = [
            40.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            40.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            40.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            15.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            15.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            15.0,
        ]
        msg.feedforward_wrench_at_tip = Wrench(
            force=Vector3(x=0.0, y=0.0, z=0.0),
            torque=Vector3(x=0.0, y=0.0, z=0.0),
        )
        msg.wrench_feedback_gains_at_tip = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return msg

    def run_once(self):
        self.wait_for_controller()
        self.set_cartesian_mode()
        msg = self.build_motion_update()
        self.pose_pub.publish(msg)
        self.get_logger().info(
            "Sent observation pose target in frame '%s': [%.3f, %.3f, %.3f], quat [%.3f, %.3f, %.3f, %.3f]"
            % (
                self.target_frame,
                self.target_x,
                self.target_y,
                self.target_z,
                self.target_qx,
                self.target_qy,
                self.target_qz,
                self.target_qw,
            )
        )


def main(args=None):
    node = None
    try:
        with rclpy.init(args=args):
            node = MoveToObservationPoseNode()
            node.run_once()
            # Keep alive briefly to ensure publication is transmitted.
            rclpy.spin_once(node, timeout_sec=1.0)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    main(sys.argv)
