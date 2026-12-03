from glob import glob
from setuptools import find_packages, setup
name = 'husky_transformer_bridge'
setup(name=name, version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+name]),
                  ('share/'+name, ['package.xml']), ('share/'+name+'/launch', glob('launch/*.launch.py')),
                  ('share/'+name+'/config', glob('config/*.yaml')),],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='alice', maintainer_email='xuyaoalice@gmail.com',
      description='Isolated Transformer policy interface for Husky',
      license='TODO: License declaration',
      entry_points={'console_scripts': ['policy_bridge = husky_transformer_bridge.ros_bridge:main',
          'transformer_policy = husky_transformer_bridge.transformer_policy_node:main',
          'sim_executor = husky_transformer_bridge.sim_executor:main',
          'sim_coordinator = husky_transformer_bridge.sim_coordinator:main',
          'husky_sim_adapter = husky_transformer_bridge.husky_sim_adapter:main',
          'nav2_executor = husky_transformer_bridge.nav2_executor:main',
          'grass_camera = husky_transformer_bridge.grass_camera:main',
          'grass_mask = husky_transformer_bridge.grass_mask:main',
            'gps_map_odom = husky_transformer_bridge.gps_map_odom:main']})
