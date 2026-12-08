# Source this in every terminal before using ROS 2:  source ~/robot_starter_bimanual/setup.bash
source /opt/ros/jazzy/setup.bash
source ~/zed_ws/install/setup.bash
# The arms' control boxes talk ROS 2 on domain 2 over CycloneDDS.
export ROS_DOMAIN_ID=2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/robot_starter_bimanual/cyclonedds.xml
