#!/usr/bin/env python3

'''This executable is responsilbe for initializing the Oak-D Lite camera and 
publishing images to the ROS2 workspace.'''

import depthai as dai
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

def main():
    rclpy.init()
    node = Node("deploy_camera")
    rgb_image_publisher = node.create_publisher(
        Image, 
        "head_camera/image", 
        qos_profile_sensor_data)

    with dai.Pipeline() as pipeline:
        cam = pipeline.create(dai.node.Camera).build()
        queue = cam.requestOutput((640, 480), fps=15).createOutputQueue(
            maxSize=1, #Only hold one frame at a time
            blocking=False) # Drop oldest frame when a new one comes through
        pipeline.start()

        while rclpy.ok() and pipeline.isRunning():
            frame = queue.get().getCvFrame()
            msg = CvBridge().cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "camera"
            rgb_image_publisher.publish(msg)


if __name__ == "__main__":
    main()