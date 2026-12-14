#!/usr/bin/env python3
"""在已加载的 ROS 2 工作空间中模拟一对 RViz 选点，核验 H3、W、FIRI 及重置。"""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as GuidePath
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty, String
from visualization_msgs.msg import Marker, MarkerArray


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("GCOPTER_SMOKE_OUTPUT", ROOT / ".scratch/sweep_rviz_h3"))
INPUTS = ROOT / "docs/validation/h3_volume"


def run_scene(scene, case, endpoints):
    """仅复用冻结起终点，由 mockamap 和在线搜索重新生成点云与路径。"""
    node = rclpy.create_node("h3_demo_smoke")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    state = {}
    guide = []
    scene_dir = OUTPUT / scene
    previous_runs = set(scene_dir.glob("run_*"))

    def status(message):
        state["report"] = json.loads(message.data)
        state["status"] = state["report"]["status"]

    def metrics(message):
        state["metrics"] = json.loads(message.data) if message.data else None

    def markers(key, message):
        for marker in message.markers:
            if marker.action == Marker.DELETEALL:
                state[key] = 0
            elif marker.action == Marker.ADD and marker.type == Marker.TRIANGLE_LIST:
                assert marker.header.frame_id == "odom"
                assert len(marker.points) > 0 and len(marker.points) % 3 == 0
                state[key] = len(marker.points) // 3

    def guide_path(message):
        assert message.header.frame_id == "odom"
        guide.clear()
        for pose in message.poses:
            point = pose.pose.position
            guide.append((point.x, point.y, point.z))
        state["guide_points"] = len(guide)

    node.create_subscription(String, "/direct_demo/status", status, qos)
    node.create_subscription(String, "/direct_demo/metrics", metrics, qos)
    node.create_subscription(String, "/direct_demo/comparison",
                             lambda msg: state.update(comparison=json.loads(msg.data)["state"]), qos)
    node.create_subscription(MarkerArray, "/direct_demo/corridor",
                             lambda msg: markers("mesh", msg), qos)
    node.create_subscription(MarkerArray, "/direct_demo/smooth_union_corridor",
                             lambda msg: markers("w_mesh", msg), qos)
    node.create_subscription(GuidePath, "/direct_demo/smooth_union_guide", guide_path, qos)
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
               f"output_dir:={scene_dir}"]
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

            wait(lambda: state.get("metrics") and state.get("report") == state["metrics"])
            result = state["metrics"]
            run_dir, = set(scene_dir.glob("run_*")) - previous_runs
            request_dir = run_dir / "request_1"
            assert json.loads((request_dir / "metrics.json").read_text()) == result
            assert result["request"] == 1
            assert result["status"] == "PASS", result
            assert result["bounds_lower"] == case["bounds_lower"]
            assert result["shape_mode"] == "h3" and result["obstacle_model"] == "solid_voxels"
            assert result["representation"] == "hermite_cubic_v3" and result["continuity"] == 1
            assert result["jet_updates"] > 0 and result["joint_steps"] > 0
            assert result["corridor_ms"] > 0 and result["firi_ready"] and result["firi_ms"] > 0
            assert result["w_ready"] and result["w_status"] == "SUCCESS", result
            assert result["w_ms"] > 0 and result["w_mesh_ms"] > 0 and result["w_triangles"] > 0
            assert result["w_cells"] >= result["w_primary_cells"] > 0
            assert result["w_faces"] >= 6 * result["w_cells"] and result["w_blend_width"] > 0
            wait(lambda: state.get("mesh", 0) > 0 and state.get("firi_mesh", 0) > 0 and
                 state.get("w_mesh") == result["w_triangles"] and len(guide) > 1 and
                 state.get("comparison") == "READY")
            exported = (request_dir / "w_guide.xyz").read_text().splitlines()
            assert guide == [tuple(map(float, line.split())) for line in exported]
            assert math.dist(guide[0], result["start"]) < 1e-7
            assert math.dist(guide[-1], result["goal"]) < 1e-7
            (OUTPUT / f"{scene}_smoke.json").write_text(json.dumps(state, indent=2))

            reset.publish(Empty())
            wait(lambda: state["mesh"] == state["w_mesh"] == state["firi_mesh"] == 0 and
                 not guide and state["metrics"] is None and
                 state["comparison"] == "EMPTY" and state["status"] == "WAITING_FOR_START")
            print(f"{scene}: H3 {result['corridor_ms']:.2f} ms, W {result['w_ms']:.2f} ms, "
                  f"FIRI {result['firi_ms']:.2f} ms; W mesh {result['w_mesh_ms']:.2f} ms, "
                  f"{result['w_triangles']} triangles; reset passed", flush=True)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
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
