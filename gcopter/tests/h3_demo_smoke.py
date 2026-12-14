#!/usr/bin/env python3
"""在已加载的 ROS 2 工作空间中模拟 RViz 选点，核验 H3、FIRI 及重置。"""

import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import time

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty, String
from visualization_msgs.msg import MarkerArray


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".scratch/sweep_rviz_h3"
INPUTS = ROOT / "docs/validation/h3_volume"


def run_scene(scene, case, endpoints):
    """仅复用冻结起终点，由 mockamap 和在线搜索重新生成点云与路径。"""
    node = rclpy.create_node("h3_demo_smoke")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    state = {}

    def metrics(message):
        state["metrics"] = json.loads(message.data) if message.data else None

    def markers(key, message):
        state[key] = sum(len(marker.points) for marker in message.markers)

    node.create_subscription(String, "/direct_demo/status",
                             lambda msg: state.update(status=msg.data), qos)
    node.create_subscription(String, "/direct_demo/metrics", metrics, qos)
    node.create_subscription(String, "/direct_demo/comparison",
                             lambda msg: state.update(comparison=json.loads(msg.data)["state"]), qos)
    node.create_subscription(MarkerArray, "/direct_demo/corridor",
                             lambda msg: markers("mesh", msg), qos)
    node.create_subscription(MarkerArray, "/direct_demo/firi_corridor",
                             lambda msg: markers("firi_mesh", msg), qos)
    reset = node.create_publisher(Empty, "/direct_demo/reset", 1)
    goals = node.create_publisher(PoseStamped, "/move_base_simple/goal", 10)

    def wait(predicate):
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and process.poll() is None:
            rclpy.spin_once(node, timeout_sec=.1)
            if predicate():
                return
        raise RuntimeError(f"{scene}: {state}, see {log.name}")

    command = ["ros2", "launch", "gcopter", "direct_corridor.launch.py",
               f"scene:={scene}", "rviz:=false", "search_timeout:=3.0",
               f"output_dir:={OUTPUT / scene}"]
    with (OUTPUT / f"{scene}.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            wait(lambda: state.get("status") == "WAITING_FOR_START" and
                 goals.get_subscription_count() > 0)
            for index, line in enumerate(endpoints):
                message = PoseStamped()
                message.header.frame_id = "odom"
                point = message.pose.position
                point.x, point.y, point.z = map(float, line.split())
                message.pose.orientation.w = 1.
                goals.publish(message)
                if index == 0:
                    wait(lambda: state.get("status") == "WAITING_FOR_GOAL")

            wait(lambda: state.get("metrics"))
            result = state["metrics"]
            assert result["status"] == "PASS", result
            assert result["bounds_lower"] == case["bounds_lower"]
            assert result["shape_mode"] == "h3" and result["obstacle_model"] == "solid_voxels"
            assert result["representation"] == "hermite_cubic_v3" and result["continuity"] == 1
            assert result["jet_updates"] > 0 and result["joint_steps"] > 0
            assert result["corridor_ms"] > 0 and result["firi_ready"] and result["firi_ms"] > 0
            wait(lambda: state.get("mesh", 0) > 0 and state.get("firi_mesh", 0) > 0 and
                 state.get("comparison") == "READY")
            (OUTPUT / f"{scene}_smoke.json").write_text(json.dumps(state, indent=2))

            reset.publish(Empty())
            wait(lambda: state["mesh"] == state["firi_mesh"] == 0 and
                 state["comparison"] == "EMPTY" and state["status"] == "WAITING_FOR_START")
            print(f"{scene}: H3, FIRI and reset passed", flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=15)
            node.destroy_node()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((INPUTS / "inputs.json").read_text())["cases"]
    with rclpy.init(), tarfile.open(INPUTS / "inputs.tar.gz") as archive:
        for scene, index in (("perlin", 0), ("maze", 2)):
            case = cases[index]
            lines = archive.extractfile(Path(case["seed"]).name).read().splitlines()
            run_scene(scene, case, (lines[0], lines[-1]))


if __name__ == "__main__":
    main()
