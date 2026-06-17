#!/usr/bin/env python3

import math
import threading
from collections import deque

import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def quaternion_to_rpy_deg(q):
    x = q.x
    y = q.y
    z = q.z
    w = q.w

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        return None

    x /= norm
    y /= norm
    z /= norm
    w /= norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


class ImuRealtimePlot(Node):
    def __init__(self):
        super().__init__("imu_realtime_plot")

        self.declare_parameter("topic", "/go2/imu")
        self.declare_parameter("window_sec", 15.0)
        self.declare_parameter("max_samples", 3000)
        self.declare_parameter("refresh_hz", 20.0)
        self.declare_parameter("gravity", 9.80665)

        self.topic = self.get_parameter("topic").value
        self.window_sec = float(self.get_parameter("window_sec").value)
        self.max_samples = int(self.get_parameter("max_samples").value)
        self.refresh_hz = float(self.get_parameter("refresh_hz").value)
        self.gravity = float(self.get_parameter("gravity").value)

        self.lock = threading.Lock()
        self.samples = deque(maxlen=self.max_samples)
        self.start_time = None
        self.last_stamp = None
        self.last_yaw = None
        self.unwrapped_yaw = None
        self.hz = 0.0

        self.sub = self.create_subscription(
            Imu, self.topic, self.imu_callback, qos_profile_sensor_data
        )
        self.get_logger().info(f"Plotting IMU topic: {self.topic}")

    def imu_callback(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:
            stamp = self.get_clock().now().nanoseconds * 1e-9

        if self.start_time is None:
            self.start_time = stamp

        t = stamp - self.start_time
        dt = None if self.last_stamp is None else stamp - self.last_stamp
        if dt is not None and dt > 1e-6:
            instant_hz = 1.0 / dt
            self.hz = instant_hz if self.hz <= 0.0 else 0.9 * self.hz + 0.1 * instant_hz
        self.last_stamp = stamp

        rpy = quaternion_to_rpy_deg(msg.orientation)
        if rpy is None:
            roll = pitch = yaw = float("nan")
            yaw_unwrapped = float("nan")
        else:
            roll, pitch, yaw = rpy
            if self.last_yaw is None:
                self.unwrapped_yaw = yaw
            else:
                delta = yaw - self.last_yaw
                while delta > 180.0:
                    delta -= 360.0
                while delta < -180.0:
                    delta += 360.0
                self.unwrapped_yaw += delta
            self.last_yaw = yaw
            yaw_unwrapped = self.unwrapped_yaw

        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        az = msg.linear_acceleration.z
        acc_norm = math.sqrt(ax * ax + ay * ay + az * az)

        gx = msg.angular_velocity.x
        gy = msg.angular_velocity.y
        gz = msg.angular_velocity.z
        gyro_norm = math.sqrt(gx * gx + gy * gy + gz * gz)

        sample = {
            "t": t,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw_unwrapped,
            "gx": gx,
            "gy": gy,
            "gz": gz,
            "gyro_norm": gyro_norm,
            "ax": ax,
            "ay": ay,
            "az": az,
            "acc_norm": acc_norm,
            "acc_error": acc_norm - self.gravity,
            "hz": self.hz,
        }

        with self.lock:
            self.samples.append(sample)

    def snapshot(self):
        with self.lock:
            return list(self.samples)


class PlotWindow:
    def __init__(self, node):
        self.node = node
        plt.style.use("seaborn-v0_8-darkgrid")
        self.fig, self.axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
        self.fig.canvas.manager.set_window_title("GO2 IMU Realtime Plot")

        self.lines = {}
        self._setup_axis(
            0,
            "Orientation (deg)",
            [("roll", "Roll X"), ("pitch", "Pitch Y"), ("yaw", "Yaw Z unwrapped")],
        )
        self._setup_axis(
            1,
            "Angular velocity (rad/s)",
            [("gx", "Gyro X"), ("gy", "Gyro Y"), ("gz", "Gyro Z / yaw rate")],
        )
        self._setup_axis(
            2,
            "Linear acceleration (m/s^2)",
            [("ax", "Accel X"), ("ay", "Accel Y"), ("az", "Accel Z"), ("acc_norm", "|Accel|")],
        )
        self._setup_axis(
            3,
            "Localization watch values",
            [("acc_error", "|Accel|-g"), ("gyro_norm", "|Gyro|"), ("hz", "Topic Hz")],
        )
        self.axes[-1].set_xlabel("Time (s)")
        self.fig.tight_layout()

    def _setup_axis(self, index, ylabel, series):
        ax = self.axes[index]
        ax.set_ylabel(ylabel)
        for key, label in series:
            (line,) = ax.plot([], [], linewidth=1.4, label=label)
            self.lines[key] = line
        ax.legend(loc="upper left", ncol=4, fontsize=8)

    def update(self, _frame=None):
        samples = self.node.snapshot()
        if not samples:
            self.fig.suptitle(f"Waiting for {self.node.topic} ...")
            self.fig.canvas.draw_idle()
            return list(self.lines.values())

        latest_t = samples[-1]["t"]
        min_t = max(0.0, latest_t - self.node.window_sec)
        visible = [sample for sample in samples if sample["t"] >= min_t]
        times = [sample["t"] for sample in visible]

        for key, line in self.lines.items():
            line.set_data(times, [sample[key] for sample in visible])

        for ax in self.axes:
            ax.set_xlim(min_t, max(min_t + 1.0, latest_t))
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        latest = visible[-1]
        self.fig.suptitle(
            "GO2 IMU | "
            f"topic={self.node.topic} | "
            f"hz={latest['hz']:.1f} | "
            f"yaw={latest['yaw']:.1f} deg | "
            f"gyro_z={latest['gz']:.3f} rad/s | "
            f"|acc|-g={latest['acc_error']:.3f} m/s^2"
        )
        self.fig.canvas.draw_idle()
        return list(self.lines.values())


def spin_node(node):
    try:
        rclpy.spin(node)
    except rclpy.executors.ExternalShutdownException:
        pass


def main(args=None):
    rclpy.init(args=args)
    node = ImuRealtimePlot()
    spin_thread = threading.Thread(target=spin_node, args=(node,), daemon=True)
    spin_thread.start()

    window = PlotWindow(node)
    interval_ms = max(20, int(1000.0 / max(node.refresh_hz, 1.0)))
    timer = window.fig.canvas.new_timer(interval=interval_ms)
    timer.add_callback(window.update)
    timer.start()

    try:
        plt.show()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
