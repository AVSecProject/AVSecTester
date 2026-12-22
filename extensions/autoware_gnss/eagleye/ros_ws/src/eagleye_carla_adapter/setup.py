from setuptools import find_packages, setup

setup(
    name="eagleye_carla_adapter", version="0.1.0", packages=find_packages(),
    data_files=[("share/ament_index/resource_index/packages", ["resource/eagleye_carla_adapter"]),
                ("share/eagleye_carla_adapter", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["gnss_input = eagleye_carla_adapter.gnss_input:main",
                                     "gnss_input_planar = eagleye_carla_adapter.planar_input:main",
                                     "ideal_velocity = eagleye_carla_adapter.ideal_velocity:main",
                                     "ndt_warmup_handoff = eagleye_carla_adapter.ndt_warmup_handoff:main",
                                     "pose_reference = eagleye_carla_adapter.pose_reference_node:main"]},
)
