from glob import glob

from setuptools import find_packages, setup

name = "dsrl_rescue_bridge"
setup(
    name=name, version="0.1.0", packages=find_packages(), zip_safe=True, install_requires=["setuptools"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + name]), ("share/" + name, ["package.xml"]),
                ("share/" + name + "/launch", glob("launch/*.launch.py")), ("share/" + name + "/config", glob("config/*.yaml"))],
    maintainer="Jungwon Kim", maintainer_email="kimjw624@snu.ac.kr", license="MIT",
    description="PX4 offboard bridge of the DSRL-Rescue safety filter.",
    entry_points={"console_scripts": ["rescue_node = dsrl_rescue_bridge.rescue_node:main",
                                      "thrust_calib = dsrl_rescue_bridge.thrust_calib_node:main",
                                      "fake_px4 = dsrl_rescue_bridge.fake_px4:main",
                                      "fake_tracker = dsrl_rescue_bridge.fake_tracker:main"]})
