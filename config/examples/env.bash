# 本机环境（不入 git），由 setup_env.bash 自动加载。
# 两台电脑在同一网络时使用不同的 ROS_DOMAIN_ID（0–101），避免话题/服务互相串扰。
# export ROS_DOMAIN_ID=0
# 同交换机、不同网段的腕部相机：指定网卡和相机网段内空闲的本机 IPv4 地址。
# export WRIST_CAMERA_INTERFACE=eno1
# export WRIST_CAMERA_SOURCE_IP=192.168.1.121
