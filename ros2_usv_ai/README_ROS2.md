# ROS 2 Camera AI on Raspberry Pi 5

This export uses the Camera AI runtime files from the Pi and the message package from its ROS 2 Jazzy workspace.

| Direction | Topic | Message type |
| --- | --- | --- |
| Published by the AI node | /usv/env_state | usv_interfaces/msg/EnvironmentState |
| Received by the AI node | /usv/camera_mount_state | usv_interfaces/msg/MountPoseState |

Keep the project directories together. The AI node resolves config.yaml and the models directory relative to the project root. See the root HUONG_DAN.txt and requirements_pi5.txt for the camera environment and dependencies.

On the original Pi, source ROS 2 Jazzy and the existing workspace, then run these commands from the export root using the Camera AI Python environment.

    source /opt/ros/jazzy/setup.bash
    source ~/ros2_ws/install/setup.bash
    python3 ros2_usv_ai/usv_ai_node.py --source picam

For a fresh workspace, put ros2_usv_ai/usv_interfaces in its src directory, build usv_interfaces with colcon, and source the resulting install/setup.bash. If your workspace already contains usv_interfaces, use a single copy and check that it defines the message types listed above.
