#!/usr/bin/env python3

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image


class DetectBoardAndCableNode(Node):
    """Read center image and detect board and cable."""

    def __init__(self):
        super().__init__("detect_board_and_cable_node")

        self.image_topic = self.declare_parameter(
            "image_topic", "/center_camera/image"
        ).value
        self.image_timeout_sec = float(
            self.declare_parameter("image_timeout_sec", 10.0).value
        )
        self.output_path = self.declare_parameter(
            "output_path", "aic_model/fig"
        ).value
        self.board_sat_max = int(self.declare_parameter("board_sat_max", 55).value)
        self.board_val_min = int(self.declare_parameter("board_val_min", 40).value)
        self.board_val_max = int(self.declare_parameter("board_val_max", 220).value)
        self.orange_h_min = int(self.declare_parameter("orange_h_min", 8).value)
        self.orange_h_max = int(self.declare_parameter("orange_h_max", 35).value)
        self.orange_s_min = int(self.declare_parameter("orange_s_min", 50).value)
        self.orange_s_max = int(self.declare_parameter("orange_s_max", 255).value)
        self.orange_v_min = int(self.declare_parameter("orange_v_min", 60).value)
        self.orange_v_max = int(self.declare_parameter("orange_v_max", 255).value)
        self.restrict_cable_to_board = bool(
            self.declare_parameter("restrict_cable_to_board", False).value
        )

        self._latest_image_msg = None
        self.create_subscription(Image, self.image_topic, self._image_cb, 10)

    def _image_cb(self, msg: Image):
        self._latest_image_msg = msg

    def _wait_for_image(self) -> Image:
        start = time.time()
        while rclpy.ok() and (time.time() - start) < self.image_timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.2)
            if self._latest_image_msg is not None:
                return self._latest_image_msg
        raise TimeoutError(
            f"Timed out waiting for image on '{self.image_topic}' after {self.image_timeout_sec:.1f}s"
        )

    @staticmethod
    def _image_msg_to_bgr(msg: Image) -> np.ndarray:
        height, width = msg.height, msg.width
        if height == 0 or width == 0:
            raise ValueError("Received empty image.")

        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding in ("rgb8", "bgr8"):
            row_stride = msg.step
            raw = buf.reshape((height, row_stride))
            img = raw[:, : width * 3].reshape((height, width, 3))
            if msg.encoding == "rgb8":
                return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img

        if msg.encoding == "mono8":
            row_stride = msg.step
            raw = buf.reshape((height, row_stride))
            gray = raw[:, :width]
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        raise ValueError(f"Unsupported image encoding: {msg.encoding}")

    def _detect_board(self, bgr: np.ndarray):
        # Board prior: large, dark-ish, low-saturation rectangle.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = bgr.shape[:2]

        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Low-saturation "gray" candidate.
        gray_like = (sat <= self.board_sat_max).astype(np.uint8) * 255

        # Adaptive dark-region mask to separate board from bright floor/wall.
        _, dark_mask = cv2.threshold(
            val, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        gray_mask = cv2.bitwise_and(gray_like, dark_mask)
        gray_mask = cv2.morphologyEx(
            gray_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
            iterations=2,
        )
        gray_mask = cv2.morphologyEx(
            gray_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
            iterations=1,
        )

        contours, _ = cv2.findContours(
            gray_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_contour = None
        best_score = -1.0
        min_area = 0.08 * (h * w)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            if area > 0.75 * (h * w):
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            if ch <= 0:
                continue
            # Board is typically in upper part of image.
            cy = y + ch / 2.0
            if cy > 0.92 * h:
                continue

            aspect = cw / float(ch)
            # Board is roughly rectangular and not super slender.
            if aspect < 0.6 or aspect > 2.4:
                continue
            # Prefer contours that fill their rotated bounding rectangle.
            rect = cv2.minAreaRect(contour)
            (_, _), (rw, rh), _ = rect
            rect_area = float(rw * rh) + 1e-6
            fill_ratio = area / rect_area
            if fill_ratio < 0.42:
                continue
            # Strongly prefer the big rectangular blob (the board).
            score = area * fill_ratio
            if score > best_score:
                best_score = score
                best_contour = contour

        if best_contour is None:
            return None, None, gray_mask

        rect = cv2.minAreaRect(best_contour)
        box = cv2.boxPoints(rect).astype(np.int32)
        board_only_mask = np.zeros_like(gray_mask)
        cv2.drawContours(board_only_mask, [best_contour], -1, 255, thickness=-1)
        return best_contour, box, board_only_mask

    def _detect_cable(self, bgr: np.ndarray, board_contour):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        cable_mask = cv2.inRange(
            hsv,
            (self.orange_h_min, self.orange_s_min, self.orange_v_min),
            (self.orange_h_max, self.orange_s_max, self.orange_v_max),
        )
        # Remove weakly saturated bright grays that can leak into orange range.
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        strong_color = np.logical_and(sat >= self.orange_s_min, val >= self.orange_v_min)
        cable_mask = cv2.bitwise_and(cable_mask, (strong_color.astype(np.uint8) * 255))

        cable_mask = cv2.morphologyEx(
            cable_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            iterations=1,
        )
        cable_mask = cv2.morphologyEx(
            cable_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4)),
            iterations=1,
        )

        if self.restrict_cable_to_board and board_contour is not None:
            board_mask = np.zeros_like(cable_mask)
            cv2.drawContours(board_mask, [board_contour], -1, 255, thickness=-1)
            cable_mask = cv2.bitwise_and(cable_mask, board_mask)

        contours, _ = cv2.findContours(
            cable_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return None, cable_mask

        h, w = cable_mask.shape
        img_area = float(h * w)
        best = None
        best_area = -1.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 20 or area > 0.2 * img_area:
                continue
            if area > best_area:
                best_area = area
                best = contour
        return best, cable_mask

    def run(self):
        self.get_logger().info(f"Starting detect_board_and_cable node")
        # Wait for center image and run detections.
        msg = self._wait_for_image()
        bgr = self._image_msg_to_bgr(msg)
        board_contour, board_box, gray_mask = self._detect_board(bgr)
        cable_contour, cable_mask = self._detect_cable(bgr, board_contour)

        output_base = Path(self.output_path)
        # If a file path is provided, save into its parent directory.
        # Otherwise treat output_path as a directory.
        output_dir = output_base.parent if output_base.suffix else output_base
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_out = output_dir / "center_board_raw.png"
        if not cv2.imwrite(str(raw_out), bgr):
            raise RuntimeError(f"Failed to write raw image to '{raw_out}'")
        self.get_logger().info(f"Saved raw center image to: {raw_out}")
        gray_mask_out = output_dir / "center_board_gray_mask.png"
        if not cv2.imwrite(str(gray_mask_out), gray_mask):
            raise RuntimeError(f"Failed to write board gray mask to '{gray_mask_out}'")
        self.get_logger().info(f"Saved board gray mask to: {gray_mask_out}")
        cable_mask_out = output_dir / "center_cable_orange_mask.png"
        if not cv2.imwrite(str(cable_mask_out), cable_mask):
            raise RuntimeError(f"Failed to write cable orange mask to '{cable_mask_out}'")
        self.get_logger().info(f"Saved cable orange mask to: {cable_mask_out}")

        vis = bgr.copy()
        if board_contour is not None:
            cv2.drawContours(vis, [board_contour], -1, (0, 255, 0), 3)
            board_moments = cv2.moments(board_contour)
            if abs(board_moments["m00"]) > 1e-6:
                board_center = np.array(
                    [
                        int(board_moments["m10"] / board_moments["m00"]),
                        int(board_moments["m01"] / board_moments["m00"]),
                    ]
                )
            else:
                board_center = np.mean(board_contour.reshape(-1, 2), axis=0).astype(int)
            board_label = f"board ({board_center[0]}, {board_center[1]})"
            label_pt = (int(board_center[0]) + 10, int(board_center[1]) - 10)
            cv2.circle(vis, (int(board_center[0]), int(board_center[1])), 5, (0, 255, 0), -1)
            cv2.putText(
                vis,
                board_label,
                label_pt,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            self.get_logger().info("Board detected (green contour).")
        else:
            self.get_logger().warn("Board not detected.")

        if cable_contour is not None:
            cv2.drawContours(vis, [cable_contour], -1, (0, 0, 255), 2)
            moments = cv2.moments(cable_contour)
            if abs(moments["m00"]) > 1e-6:
                cable_cx = int(moments["m10"] / moments["m00"])
                cable_cy = int(moments["m01"] / moments["m00"])
            else:
                pts = cable_contour.reshape(-1, 2)
                cable_cx, cable_cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            cable_label = f"cable ({cable_cx}, {cable_cy})"
            cv2.circle(vis, (cable_cx, cable_cy), 5, (0, 0, 255), -1)
            cv2.putText(
                vis,
                cable_label,
                (cable_cx + 10, cable_cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            self.get_logger().info("Cable detected (red contour).")
        else:
            self.get_logger().warn("Cable not detected.")

        out = output_dir / "center_board_cable_detection.png"
        if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            out = out.with_suffix(".png")
        if not cv2.imwrite(str(out), vis):
            raise RuntimeError(f"Failed to write overlay image to '{out}'")
        self.get_logger().info(f"Saved detection overlay image to: {out}")


def main(args=None):
    
    node = None
    try:
        with rclpy.init(args=args):
            node = DetectBoardAndCableNode()
            node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    main(sys.argv)
