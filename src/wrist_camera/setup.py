from setuptools import setup

package_name = 'wrist_camera'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name, 'wrist_camera.calibration'],
    package_data={'wrist_camera.calibration': ['static/*.html', 'static/*.css', 'static/*.js']},
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml', 'README.md']),
        (f'share/{package_name}/config', ['config/board.yaml']),
    ],
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    zip_safe=False,
    maintainer='piper_x',
    maintainer_email='dev@example.com',
    description='PiPER-X 腕部相机绑定、统一取图、ChArUco 内参与手眼标定',
    license='MIT',
    entry_points={
        'console_scripts': [
            'calibrate = wrist_camera.calibration.calib:main',
            'make_board = wrist_camera.calibration.make_board:main',
        ],
    },
)
