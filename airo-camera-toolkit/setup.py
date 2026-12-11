import pathlib

import setuptools

root_folder = pathlib.Path(__file__).parents[1]
setuptools.setup(
    name="airo_camera_toolkit",
    version="2026.12.0",
    description="Interfaces and common functionality to work with RGB(D) cameras for robotic manipulation at the Ghent University AI and Robotics Lab",
    long_description=(pathlib.Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Thomas Lips",
    author_email="thomas.lips@ugent.be",
    python_requires=">=3.11",
    install_requires=[
        "numpy>=2.0",
        "opencv-contrib-python==4.10.0.84",  # contrib required for cv2.ximgproc (stereo disparity) and GUI functions (cv2.imshow)
        "matplotlib",
        "rerun-sdk>=0.23.4",
        "click",
        "open3d",
        "loguru",
        "Pillow",
        # >=1.7.0 for the zenoh.shm API (ShmProvider.default_backend, GarbageCollect) used by the multiprocess module
        "eclipse-zenoh>=1.7.0",
        "airo-typing>=2026.1.0",
        "airo-spatial-algebra>=2026.1.0",
        "airo-dataset-tools>=2026.1.0",
    ],
    extras_require={"hand-eye-calibration": ["airo-robots"], "luxonis": ["depthai>=3.0"]},
    packages=setuptools.find_packages(exclude=["test"]),
    entry_points={
        "console_scripts": [
            "airo-camera-toolkit = airo_camera_toolkit.cli:cli",
        ],
    },
    package_data={"airo_camera_toolkit": ["py.typed"]},
)
