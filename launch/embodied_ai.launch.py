<?xml version="1.0"?>
<launch>
  <!-- Embodied AI Navigation Launch File -->
  
  <!-- Arguments -->
  <arg name="algorithm" default="qlearning" doc="RL algorithm to use"/>
  <arg name="env_type" default="discrete" doc="Environment type"/>
  <arg name="episodes" default="1000" doc="Number of training episodes"/>
  <arg name="grid_size" default="10" doc="Grid size for environment"/>
  <arg name="render" default="false" doc="Enable rendering"/>
  <arg name="log_level" default="info" doc="Log level"/>
  
  <!-- Node parameters -->
  <param name="algorithm" value="$(var algorithm)"/>
  <param name="env_type" value="$(var env_type)"/>
  <param name="episodes" value="$(var episodes)"/>
  <param name="grid_size" value="$(var grid_size)"/>
  <param name="render" value="$(var render)"/>
  
  <!-- Embodied AI Training Node -->
  <node pkg="embodied_ai" exec="embodied_ai_node" name="embodied_ai_trainer" output="screen">
    <param name="use_sim_time" value="false"/>
    <param name="log_level" value="$(var log_level)"/>
  </node>
  
  <!-- RViz2 for visualization (if rendering enabled) -->
  <group if="$(var render)">
    <node pkg="rviz2" exec="rviz2" name="rviz2" args="-d $(find embodied_ai)/config/navigation.rviz"/>
  </group>
  
  <!-- TF2 static transforms -->
  <node pkg="tf2_ros" exec="static_transform_publisher" name="map_to_odom" 
        args="0 0 0 0 0 0 map odom"/>
  
  <!-- Safety monitor node -->
  <node pkg="embodied_ai" exec="safety_monitor" name="safety_monitor" output="screen">
    <param name="max_velocity" value="1.0"/>
    <param name="max_acceleration" value="2.0"/>
    <param name="emergency_stop_distance" value="0.5"/>
  </node>
  
</launch>
