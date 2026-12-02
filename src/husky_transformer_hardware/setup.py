from glob import glob
from setuptools import find_packages, setup

name = 'husky_transformer_hardware'
setup(name=name, version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+name]),
                  ('share/'+name, ['package.xml']),
                  ('share/'+name+'/launch', glob('launch/*.launch.py')),
                  ('share/'+name+'/config', glob('config/*.yaml'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='alice', maintainer_email='xuyaoalice@gmail.com',
      description='Controller-disabled physical Transformer coordination and bench validation',
      license='TODO: License declaration',
      entry_points={'console_scripts': [
          'hardware_state = husky_transformer_hardware.hardware_state_node:main',
          'hardware_coordinator = husky_transformer_hardware.hardware_coordinator:main']})
