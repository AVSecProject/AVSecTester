from setuptools import setup


package_name = "avsectester_carla_radar_driver"
setup(
    name=package_name,
    version="0.1.0",
    description="CARLA radar point cloud to radar tracks driver",
    license="MIT",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    entry_points={"console_scripts": ["carla_radar_driver = avsectester_carla_radar_driver.node:main"]},
)
