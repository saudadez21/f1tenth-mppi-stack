"""Convert ROS rear-axle odometry into the controller's state."""

from math import atan2, hypot, isfinite


def state_from_odometry(message, frame):
    if message.header.frame_id != frame:
        raise ValueError(f"pose frame {message.header.frame_id!r} does not match raceline frame {frame!r}")
    position = message.pose.pose.position
    orientation = message.pose.pose.orientation
    q = (orientation.x, orientation.y, orientation.z, orientation.w)
    norm = hypot(*q)
    speed = message.twist.twist.linear.x
    if not all(isfinite(value) for value in (position.x, position.y, speed, norm)) or norm == 0:
        raise ValueError("non-finite odometry or invalid orientation")
    x, y, z, w = (value / norm for value in q)
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return position.x, position.y, yaw, speed
