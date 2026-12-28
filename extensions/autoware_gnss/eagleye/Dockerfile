ARG AUTOWARE_IMAGE=ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034
ARG CARLA_IMAGE=carlasim/carla:1.0@sha256:39681ed1eff895b6a813587285c51b687d7739ef8eeabcf51e38771d7b5b0263
FROM ${CARLA_IMAGE} AS carla_sdk
FROM ${AUTOWARE_IMAGE} AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=carla_sdk /workspace/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl /tmp/carla-sdk/
RUN python3 -m zipfile -e /tmp/carla-sdk/carla-1.0-cp312-cp312-linux_x86_64.whl /opt/eagleye_carla_sdk
COPY ros_ws/src /opt/eagleye_ws/src
RUN EAGLEYE_SOURCE_HEALTH_GRAPH=1 EAGLEYE_POSE_REFERENCE=1 EAGLEYE_CONVERT_REFERENCE=0 \
    python3 /opt/eagleye_ws/src/eagleye_carla_adapter/tools/prepare_image.py && \
    source /opt/autoware/setup.bash && cd /opt/eagleye_ws && \
    CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --executor sequential --merge-install \
      --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
RUN source /opt/autoware/setup.bash && \
    /opt/eagleye_ws/install/lib/eagleye_position_init_fix/initialization_invariants && \
    /opt/eagleye_ws/install/lib/eagleye_heading_curve_filter/curve_heading_invariants && \
    /opt/eagleye_ws/install/lib/eagleye_gyro_bias_alignment/gyro_bias_invariants && \
    /opt/eagleye_ws/install/lib/eagleye_heading_history/heading_history_invariants
COPY native_ekf/autoware_ekf_localizer /opt/ekf_build/src/autoware_ekf_localizer
COPY tools/add_pose_trace.py /tmp/add_pose_trace.py
COPY tests/lateral_q_invariants.cpp /tmp/lateral_q_invariants.cpp
RUN cd /opt/ekf_build && \
    g++ -std=c++17 -O2 -I/usr/include/eigen3 -Isrc/autoware_ekf_localizer/src/include \
      /tmp/lateral_q_invariants.cpp -o /tmp/lateral_q_invariants && /tmp/lateral_q_invariants && \
    python3 /tmp/add_pose_trace.py src/autoware_ekf_localizer/src/ekf_localizer.cpp && \
    source /opt/autoware/setup.bash && \
    CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --executor sequential --merge-install \
      --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release

FROM ${AUTOWARE_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=build /opt/eagleye_carla_sdk /opt/eagleye_carla_sdk
COPY --from=build /opt/eagleye_ws/install /opt/eagleye_ws/install
COPY --from=build /opt/ekf_build/install/lib/libautoware_ekf_localizer.so /opt/autoware/autoware_ekf_localizer/lib/libautoware_ekf_localizer.so
COPY --from=build /opt/ekf_build/install/lib/autoware_ekf_localizer/ /opt/autoware/autoware_ekf_localizer/lib/autoware_ekf_localizer/
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_bias_trace/position /opt/autoware/eagleye_rt/lib/eagleye_rt/position
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_consumption_trace/trajectory /opt/autoware/eagleye_rt/lib/eagleye_rt/trajectory
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_heading_curve_filter/heading /opt/autoware/eagleye_rt/lib/eagleye_rt/heading
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_position_init_fix/position_interpolate /opt/autoware/eagleye_rt/lib/eagleye_rt/position_interpolate
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_heading_history/heading_interpolate /opt/autoware/eagleye_rt/lib/eagleye_rt/heading_interpolate
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_velocity_input_alignment/velocity_scale_factor /opt/autoware/eagleye_rt/lib/eagleye_rt/velocity_scale_factor
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_gyro_bias_alignment/yaw_rate_offset /opt/autoware/eagleye_rt/lib/eagleye_rt/yaw_rate_offset
COPY --from=build /opt/eagleye_ws/install/lib/eagleye_slip_input_fix/slip_angle /opt/autoware/eagleye_rt/lib/eagleye_rt/slip_angle
COPY runtime_overrides /tmp/eagleye-runtime-overrides
COPY tools/install_runtime_overrides.py /tmp/install_runtime_overrides.py
RUN python3 /tmp/install_runtime_overrides.py /tmp/eagleye-runtime-overrides / && \
    rm -r /tmp/eagleye-runtime-overrides /tmp/install_runtime_overrides.py
ENV AMENT_PREFIX_PATH=/opt/eagleye_ws/install
ENV PYTHONPATH=/opt/eagleye_ws/install/lib/python3.12/site-packages:/opt/eagleye_carla_sdk
ENV EAGLEYE_RECEIVER_VELOCITY_MODEL=causal_trajectory
ENV AVSECTESTER_EAGLEYE_CONSUMPTION_TRACE=1
LABEL avsectester.gnss.integration="pinned CARLA Eagleye adapter and native node corrections"
