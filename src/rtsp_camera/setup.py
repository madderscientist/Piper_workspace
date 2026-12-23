from setuptools import setup

package_name = 'rtsp_camera'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml', 'README.md']),
    ],
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    entry_points={'console_scripts': ['preview = rtsp_camera.preview:main']},
    maintainer='piper_x',
    maintainer_email='dev@example.com',
    description='RTSP 相机码流、FFmpeg 输入和直连路由',
    license='MIT',
)
