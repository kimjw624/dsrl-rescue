from glob import glob

from setuptools import find_packages, setup

name = "dsrl_rescue_camera"
setup(
    name=name, version="0.1.0", packages=find_packages(), zip_safe=True, install_requires=["setuptools"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + name]), ("share/" + name, ["package.xml"]),
                ("share/" + name + "/launch", glob("launch/*.launch.py")), ("share/" + name + "/config", glob("config/*"))],
    maintainer="Jungwon Kim", maintainer_email="kimjw624@snu.ac.kr", license="MIT",
    description="Positions of obstacles that carry an ArUco marker, from one Raspberry Pi camera.",
    entry_points={"console_scripts": ["markers = dsrl_rescue_camera.markers_node:main",
                                      "calibrate = dsrl_rescue_camera.calibrate_node:main",
                                      "tape = dsrl_rescue_camera.tape_node:main",
                                      "fake_camera = dsrl_rescue_camera.fake_camera:main"]})
