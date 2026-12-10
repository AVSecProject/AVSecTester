cmake_minimum_required(VERSION 3.14)
project(avsectester_sensor_kit_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf config DESTINATION share/${PROJECT_NAME})
ament_package()
