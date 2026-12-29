# Ban tin trang thai moi truong tu Camera AI gui len /usv/env_state (interfaces.docx)
# header.stamp = capture_stamp (lay luc doc frame truoc khi suy luan AI)
# header.frame_id = "camera_link" (ROS FLU: +X tien, +Y TRAI, +Z len)
uint8 STATUS_READY=0
uint8 STATUS_RUNNING=1
uint8 STATUS_DEGRADED=2
uint8 STATUS_FAULT=3

std_msgs/Header header
uint8 system_status
bool person_alert
usv_interfaces/DetectedObject[] objects
usv_interfaces/ShorelineContour[] shoreline_contours
bool mask_valid
