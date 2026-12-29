#!/usr/bin/env python3

'''This executable is responsilbe for initializing the Oak-D Lite camera and 
publishing images to the ROS2 workspace.'''

import depthai as dai
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
import numpy as np

def main():
    rclpy.init()
    node = Node("deploy_camera")
    rgb_publisher = node.create_publisher(
        Image, 
        "head_camera/image", 
        qos_profile_sensor_data)

    depth_publisher = node.create_publisher(
        Image,
        "head_camera/depth_image", 
        qos_profile_sensor_data
    )

    with dai.Pipeline() as pipeline: # With statement shuts down pipeline when node is killed

        # use saved calibration instead of automatically calibrating
        pipeline.setAutoCalibrationMode(dai.Pipeline.AutoCalibrationMode.OFF)

        rgb_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        left_stereo_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right_stereo_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

        # Create stereo device and request data from left and right stereo cams
        stereo = pipeline.create(dai.node.StereoDepth)
        left_stereo_cam.requestOutput((640, 400), fps=15).link(stereo.left)
        right_stereo_cam.requestOutput((640, 400), fps=15).link(stereo.right)

        # Align Depth image with RGB image
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(640, 480)
        stereo.setSubpixel(True)

        # doubles the maximum disparity search range to half the min depth (from ~40 to ~20)
        stereo.setExtendedDisparity(True)

        # apply filter range
        stereo.initialConfig.postProcessing.thresholdFilter.minRange = 50  # Minimum depth in mm
        stereo.initialConfig.postProcessing.thresholdFilter.maxRange = 2000  # Maximum depth in mm

        # Software confidence to filter out low confidence particles
        stereo.initialConfig.costMatching.enableSwConfidenceThresholding = True
        stereo.initialConfig.costMatching.confidenceThreshold = 100  # Adjust based on desired filtration level



        # Create output queues for images
        rgb_queue = rgb_cam.requestOutput((640, 480), fps=15).createOutputQueue(
            maxSize=1, # Only hold one frame at a time
            blocking=False) # Drop oldest frame when a new one comes through
        
        depth_queue = stereo.depth.createOutputQueue(
            maxSize=1,
            blocking=False
        )

        # Start camera
        pipeline.start()

        bridge = CvBridge()

        while rclpy.ok() and pipeline.isRunning():
            rgb_frame = rgb_queue.get().getCvFrame() # Get most recent frame
            rgb_msg = bridge.cv2_to_imgmsg(rgb_frame, encoding="bgr8")
            rgb_msg.header.stamp = node.get_clock().now().to_msg()
            rgb_msg.header.frame_id = "camera"
            rgb_publisher.publish(rgb_msg)

            depth_frame = depth_queue.get().getCvFrame() # Get most recent frame
            depth_m = depth_frame.astype(np.float32) / 1000.0 # convert data type from uint16 and convert depth measurements to meters
            depth_m[depth_frame == 0] = np.nan  # remove depth particles measured as 0m
            depth_msg = bridge.cv2_to_imgmsg(depth_m, encoding="32FC1") # 32FC1 is equivalent to gazebo sim R_FLOAT32 for consistency
            depth_msg.header.stamp = node.get_clock().now().to_msg()
            depth_msg.header.frame_id = "camera"
            depth_publisher.publish(depth_msg)


if __name__ == "__main__":
    main()