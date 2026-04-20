import os
import sys
import numpy as np
import open3d as o3d
import torch
import json
from flask import Flask, request, jsonify
from PIL import Image
import io
import pickle
import argparse

# Import AnyGrasp modules
from gsnet import AnyGrasp
from graspnetAPI import GraspGroup

from scipy.spatial.transform import Rotation as R
import time


app = Flask(__name__)

# Global configuration
config = {
    "checkpoint_path": "log/checkpoint_detection.tar",
    "max_gripper_width": 0.06,
    "gripper_height": 0.03,
    "top_down_grasp": True,
    "debug": True,
    "num_point": 500000,
    "voxel_size": 0.01,
    "default_workspace": {
        "x_range": [-0.75, 0.75],
        "y_range": [-0.45, 0.45],
        "z_range": [0.2, 0.5]
    }
}


# Global AnyGrasp model
anygrasp_model = None

def init_anygrasp_model():
    """Initialize AnyGrasp model"""
    global anygrasp_model
    if anygrasp_model is not None:
        return anygrasp_model

    # Create argument parser and set configs
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_path', default=config["checkpoint_path"])
    parser.add_argument('--max_gripper_width', type=float, default=config["max_gripper_width"])
    parser.add_argument('--gripper_height', type=float, default=config["gripper_height"])
    parser.add_argument('--top_down_grasp', action='store_true', default=config["top_down_grasp"])
    parser.add_argument('--debug', action='store_true', default=config["debug"])
    cfgs = parser.parse_args([])
    cfgs.max_gripper_width = max(0, min(0.1, cfgs.max_gripper_width))

    # Initialize AnyGrasp model
    model = AnyGrasp(cfgs)
    model.load_net()
    
    anygrasp_model = model
    return model

# Initialize AnyGrasp model
anygrasp = init_anygrasp_model()

def _apply_transform(points, T):
    """Apply transformation to points: points: (N,3)  T: (4,4)  return: (N,3)"""
    pts_h = np.hstack((points, np.ones((points.shape[0], 1))))
    pts_t = (T @ pts_h.T).T
    return pts_t[:, :3]

def filter_pointcloud_by_workspace(cloud_points, cloud_colors, workspace_bounds):
    """
    Filter point cloud by workspace bounds.
    :param cloud_points: Point cloud coordinates (N, 3)
    :param cloud_colors: Point cloud colors (N, 3)
    :param workspace_bounds: Workspace boundaries {"x_range": [min, max], "y_range": [min, max], "z_range": [min, max]}
    :return: Filtered point cloud coordinates and colors
    """
    x_min, x_max = workspace_bounds["x_range"]
    y_min, y_max = workspace_bounds["y_range"]
    z_min, z_max = workspace_bounds["z_range"]
    
    mask_x = (cloud_points[:, 0] >= x_min) & (cloud_points[:, 0] <= x_max)
    mask_y = (cloud_points[:, 1] >= y_min) & (cloud_points[:, 1] <= y_max)
    mask_z = (cloud_points[:, 2] >= z_min) & (cloud_points[:, 2] <= z_max)
    
    workspace_mask = mask_x & mask_y & mask_z
    
    filtered_points = cloud_points[workspace_mask]
    filtered_colors = cloud_colors[workspace_mask]
    
    print(f"Point cloud count in workspace: {len(filtered_points)}")
    
    if len(filtered_points) == 0:
        raise ValueError(f"No point cloud data within workspace bounds. Check range settings: {workspace_bounds}")
    
    return filtered_points, filtered_colors, workspace_mask

def process_point_cloud(depth_image_front, depth_image_side,
                        color_image_front, color_image_side, 
                        front_camera_intrinsics, side_camera_intrinsics,
                        front_camera_extrinsics, side_camera_extrinsics,
                        factor_depth, workspace_bounds):
    """Process depth and color images to point cloud"""

    # Use default workspace bounds if not specified
    if workspace_bounds is None:
        workspace_bounds = config["default_workspace"]

    # Generate point clouds from depth images
    # Front camera
    fx_front, fy_front = front_camera_intrinsics[0][0], front_camera_intrinsics[1][1]
    cx_front, cy_front = front_camera_intrinsics[0][2], front_camera_intrinsics[1][2]
    
    # Side camera
    fx_side, fy_side = side_camera_intrinsics[0][0], side_camera_intrinsics[1][1]
    cx_side, cy_side = side_camera_intrinsics[0][2], side_camera_intrinsics[1][2]
    
    # Generate point clouds for front camera
    xmap_front, ymap_front = np.arange(depth_image_front.shape[1]), np.arange(depth_image_front.shape[0])
    xmap_front, ymap_front = np.meshgrid(xmap_front, ymap_front)
    points_z_front = depth_image_front / factor_depth
    
    try:
        points_x_front = (xmap_front - cx_front) / fx_front * points_z_front
        points_y_front = (ymap_front - cy_front) / fy_front * points_z_front
    except:
        points_x_front = (xmap_front - cx_front) / fx_front * points_z_front.squeeze()
        points_y_front = (ymap_front - cy_front) / fy_front * points_z_front.squeeze()

    # Generate point clouds for side camera
    xmap_side, ymap_side = np.arange(depth_image_side.shape[1]), np.arange(depth_image_side.shape[0])
    xmap_side, ymap_side = np.meshgrid(xmap_side, ymap_side)
    points_z_side = depth_image_side / factor_depth
    points_x_side = (xmap_side - cx_side) / fx_side * points_z_side
    points_y_side = (ymap_side - cy_side) / fy_side * points_z_side

    # Create point clouds
    cloud_front = np.stack([points_x_front, points_y_front, points_z_front], axis=-1)
    cloud_side = np.stack([points_x_side, points_y_side, points_z_side], axis=-1)

    # Create valid point masks (all depth > 0)
    mask_front = (depth_image_front > 0)
    cloud_masked_front = cloud_front[mask_front]
    color_masked_front = color_image_front[mask_front]
    
    mask_side = (depth_image_side > 0)
    cloud_masked_side = cloud_side[mask_side]
    color_masked_side = color_image_side[mask_side]

    # Transform side camera points to front camera coordinate system
    T_cam_side2front = np.linalg.inv(front_camera_extrinsics) @ side_camera_extrinsics
    cloud_masked_side_turn_to_front = _apply_transform(cloud_masked_side, T_cam_side2front)

    # Combine point clouds
    cloud_masked = np.concatenate((cloud_masked_side_turn_to_front, cloud_masked_front), axis=0)
    color_masked = np.concatenate((color_masked_side, color_masked_front), axis=0)

    # Transform to world coordinate system
    T_cam2world = front_camera_extrinsics
    
    # Apply additional transformations
    Rx180 = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1]
    ])
    Tz2 = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0.8],
        [0, 0, 0, 1]
    ])
    T_cam2world = Tz2 @ Rx180 @ T_cam2world
    
    cloud_masked = _apply_transform(cloud_masked, T_cam2world)

    # Workspace bounds for world coordinates (simulation environment)
    workspace_bounds_world = {
        "x_range": [-0.5, 0.5],
        "y_range": [-0.5, 0.5],
        "z_range": [-1, 1]
    }
    
    # Filter points by workspace bounds
    cloud_masked, color_masked, workspace_mask = filter_pointcloud_by_workspace(
        cloud_masked, color_masked, workspace_bounds_world
    )
    
    cloud_sampled = cloud_masked
    color_sampled = color_masked
    
    # Create Open3D point cloud object
    o3d_cloud = o3d.geometry.PointCloud()
    o3d_cloud.points = o3d.utility.Vector3dVector(cloud_sampled.astype(np.float32))
    o3d_cloud.colors = o3d.utility.Vector3dVector(color_sampled.astype(np.float32))
    
    return cloud_sampled, color_sampled, o3d_cloud, Tz2 @ Rx180

def get_grasps(anygrasp, points, colors, lims=None):
    """Generate grasp poses from point cloud using AnyGrasp"""
    # Set default limits if none provided
    if lims is None:
        lims = [-1, 1, -1, 1, -1, 1]
    
    # Get grasps using AnyGrasp
    gg_start_time = time.time()
    gg, cloud = anygrasp.get_grasp(
        points, 
        colors, 
        lims=lims, 
        apply_object_mask=True, 
        dense_grasp=True, 
        collision_detection=True
    )

    gg_1, cloud_1 = anygrasp.get_grasp(
        points[1::2], 
        colors[1::2], 
        lims=lims, 
        apply_object_mask=False, 
        dense_grasp=False, 
        collision_detection=True
    )
    gg_2, cloud_2 = anygrasp.get_grasp(
        points[::2], 
        colors[::2], 
        lims=lims, 
        apply_object_mask=False, 
        dense_grasp=False, 
        collision_detection=True
    )
    gg_3, cloud_3 = anygrasp.get_grasp(
        points[1::2], 
        colors[1::2], 
        lims=lims, 
        apply_object_mask=True, 
        dense_grasp=False, 
        collision_detection=True
    )
    gg.add(gg_1)
    gg.add(gg_2)
    gg.add(gg_3)
    print(f"Model inference time: {time.time() - gg_start_time:.2f}s")
    
    if len(gg) == 0:
        print('No grasp detected after collision detection!')
        return GraspGroup(), cloud
    
    # NMS and sort by score
    gg = gg.nms().sort_by_score()
    gg = gg[:]
    
    # Visualization if debug is enabled
    vis_time_start = time.time()
    if config["debug"]:
        vis_grasps(gg, cloud)
    print(f"Visualization time: {time.time() - vis_time_start}s")
    
    return gg, cloud

def vis_grasps(gg, cloud):
    """Visualize grasps and save to files"""
    gg.nms()
    gg.sort_by_score()
    gg = gg[:150]
    grippers = gg.to_open3d_geometry_list()
    
    # Save point cloud
    o3d.io.write_point_cloud("output_pointcloud.ply", cloud)
    
    # Save grippers as a combined mesh
    combined_mesh = o3d.geometry.TriangleMesh()
    for mesh in grippers:
        combined_mesh += mesh
    o3d.io.write_triangle_mesh("output_gripper.ply", combined_mesh)

def vis_grasps_nearest(gg, idx):
    """Visualize nearest grasp and save to file"""
    gg.nms()
    gg.sort_by_score()
    gg = gg[:]
    grippers = gg.to_open3d_geometry_list()
    grippers = grippers[idx]
    
    # Save grippers as a combined mesh
    combined_mesh = o3d.geometry.TriangleMesh()
    for mesh in [grippers]:
        combined_mesh += mesh
    o3d.io.write_triangle_mesh("output_gripper_nearest.ply", combined_mesh)

def check_rotation_matrix(R):
    """Check if rotation matrix is valid (orthogonal and det=1)"""
    should_be_identity = R @ R.T
    identity_error = np.linalg.norm(should_be_identity - np.eye(3))
    det = np.linalg.det(R)
    return identity_error < 1e-6 and abs(det - 1) < 1e-6

def transform_grasp_to_world(grasp, extrinsic):
    """
    Transform grasp pose from camera to world coordinate system, handling rotation and translation separately.
    :param grasp: Grasp pose [scores,widths,heights,depths,rotation_matrix(9),translations(3),grasp_id]
    :param extrinsic: Camera extrinsic matrix (4x4)
    :return: World grasp pose and quaternion, RPY
    """
    # Extract rotation matrix and position from 17D array
    rotation_matrix = grasp[4:13].reshape(3, 3)
    if not check_rotation_matrix(rotation_matrix):
        raise ValueError("Invalid rotation matrix in grasp data. Please check the input grasp data.")
    
    position = grasp[13:16]

    # Extract rotation and translation from extrinsic
    extrinsic_rotation = extrinsic[:3, :3]
    extrinsic_translation = extrinsic[:3, 3]

    # Apply 180 degree rotation around X for gripper orientation
    Rx_180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1]
    ])
    R_new = Rx_180 @ rotation_matrix

    r = R.from_matrix(R_new)
    rpy = r.as_euler('xyz', degrees=False)

    # World rotation: extrinsic_rotation * adjusted_rotation
    world_rotation_matrix = R_new

    # World position: extrinsic_translation + extrinsic_rotation * position
    world_position = extrinsic_translation + np.matmul(extrinsic_rotation, position)

    # Convert to quaternion [qw, qx, qy, qz]
    world_rotation_quat = R.from_matrix(world_rotation_matrix).as_quat()
    world_rotation = [world_rotation_quat[3], world_rotation_quat[0], world_rotation_quat[1], world_rotation_quat[2]]

    # Build new grasp array
    world_grasp = grasp.copy()
    world_grasp[4:13] = world_rotation_matrix.flatten()
    world_grasp[13:16] = world_position

    return world_grasp, world_rotation, rpy

def find_nearest_grasp_radius(target_position, grasps, extrinsic, radius=0.05):
    """
    Find the highest-scoring grasp pose within a radius of the target position.
    :param target_position: Target position [x, y, z]
    :param grasps: GraspGroup object
    :param extrinsic: Camera extrinsic matrix
    :param radius: Search radius (meters), default 0.05m
    :return: Best grasp pose and its index
    """
    grasp_array = grasps.grasp_group_array
    
    # Transform target position from world to camera coordinate system
    target_homogeneous = np.append(target_position, 1)
    extrinsic_inv = np.linalg.inv(extrinsic)
    camera_target = np.dot(extrinsic_inv, target_homogeneous)[:3]
    
    distances = np.linalg.norm(grasp_array[:, 13:16] - camera_target, axis=1)

    neighborhood_mask = (distances < radius)
    neighborhood_grasp = grasp_array[neighborhood_mask]

    if len(neighborhood_grasp) == 0:
        print("No grasp found within the specified radius.")
        nearest_index = np.argmin(distances)
        nearest_grasp = grasp_array[nearest_index]
        # Use target position for simulation
        nearest_grasp[13:16] = camera_target
        world_grasp = transform_grasp_to_world(nearest_grasp, extrinsic)
        return world_grasp[0], nearest_index
    
    scores = neighborhood_grasp[:, 0] 
    best_local_idx = np.argmax(scores)
    best_grasp = neighborhood_grasp[best_local_idx]
    original_idx = np.where(neighborhood_mask)[0][best_local_idx]
    world_grasp = transform_grasp_to_world(best_grasp, extrinsic)
    
    return world_grasp[0], original_idx

def parse_workspace_bounds(workspace_str):
    """
    Parse workspace bounds string.
    :param workspace_str: JSON formatted workspace bounds string
    :return: Workspace bounds dictionary
    """
    if not workspace_str:
        return None
    
    try:
        workspace = json.loads(workspace_str)
        
        # Validate required keys
        required_keys = ["x_range", "y_range", "z_range"]
        for key in required_keys:
            if key not in workspace:
                raise ValueError(f"Missing required key: {key}")
            if not isinstance(workspace[key], list) or len(workspace[key]) != 2:
                raise ValueError(f"{key} must be a list with two elements [min, max]")
            if workspace[key][0] >= workspace[key][1]:
                raise ValueError(f"{key} minimum value must be less than maximum value")
        
        return workspace
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Workspace parameter JSON parsing failed: {e}")
    except Exception as e:
        raise ValueError(f"Workspace parameter format error: {e}")

@app.route('/match_grasp', methods=['POST'])
def match_grasp():
    """Handle grasp matching request"""
    global anygrasp
    try:
        time_start = time.time()
        print("Starting processing!")
        
        # Get input data
        data = request.form
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        # Parse target position
        target_position = np.array(json.loads(data.get('target_position', [])))
        if target_position.size == 0:
            return jsonify({"error": "Target position is required"}), 400
            
        # Read front camera data
        depth_file_front = request.files['depth_image_front']
        rgb_file_front = request.files['rgb_image_front']

        # Read side camera data
        depth_file_side = request.files['depth_image_side']
        rgb_file_side = request.files['rgb_image_side']

        print(f"Data reading time: {time.time() - time_start}s")
        if not all([depth_file_front, rgb_file_front, depth_file_side, rgb_file_side]):
            return jsonify({"error": "Both front/side depth and RGB images are required"}), 400
        
        # Parse depth images (keep pickle format)
        depth_image_front = pickle.loads(depth_file_front.read())
        depth_image_side = pickle.loads(depth_file_side.read())

        # Parse RGB images (from BytesIO, PNG format, normalized)
        rgb_bytes_front = rgb_file_front.read()
        rgb_image_front = np.array(Image.open(io.BytesIO(rgb_bytes_front)).convert("RGB")) / 255.0
        
        rgb_bytes_side = rgb_file_side.read()
        rgb_image_side = np.array(Image.open(io.BytesIO(rgb_bytes_side)).convert("RGB")) / 255.0
        
        print(f"Image parsing time: {time.time() - time_start}s")
        
        # Parse camera parameters
        camera_params = json.loads(data.get('camera_params', '{}'))
        if not camera_params:
            return jsonify({"error": "Camera parameters are required"}), 400
        
        # Extract front and side intrinsics/extrinsics
        front_intrinsic = np.array(camera_params.get('intrinsics', [])[0])
        front_extrinsic = np.array(camera_params.get('extrinsics', [])[0])
        side_intrinsic = np.array(camera_params.get('intrinsics', [])[1])
        side_extrinsic = np.array(camera_params.get('extrinsics', [])[1])
        
        if any(arr.size == 0 for arr in [front_intrinsic, front_extrinsic, side_intrinsic, side_extrinsic]):
            return jsonify({"error": "Incomplete camera intrinsic/extrinsic parameters"}), 400
        
        # Depth factor
        factor_depth = json.loads(data.get('factor_depth', 1000.0))

        # Parse workspace
        workspace_bounds = None
        workspace_str = data.get('workspace_bounds', '')
        if workspace_str:
            try:
                workspace_bounds = parse_workspace_bounds(workspace_str)
                print(f"Using custom workspace: {workspace_bounds}")
            except ValueError as e:
                return jsonify({"error": f"Workspace parameter error: {str(e)}"}), 400
        else:
            print(f"Using default workspace: {config['default_workspace']}")

        preprocess_time_start = time.time()
        print(f"Data parsing time: {time.time() - time_start}s")
        points, colors, o3d_cloud, extrinsic = process_point_cloud(
            depth_image_front=depth_image_front,
            depth_image_side=depth_image_side,
            color_image_front=rgb_image_front,
            color_image_side=rgb_image_side,
            front_camera_intrinsics=front_intrinsic,
            side_camera_intrinsics=side_intrinsic,
            front_camera_extrinsics=front_extrinsic,
            side_camera_extrinsics=side_extrinsic,
            factor_depth=factor_depth,
            workspace_bounds=workspace_bounds
        )
        print(f"Point cloud preprocessing time: {time.time() - preprocess_time_start}s")
        
        # Workspace limits for AnyGrasp (simulation environment)
        workspace_bounds_world = {
            "x_range": [-1, 1],
            "y_range": [-1, 1],
            "z_range": [-1, 1]
        }
        lims = [
            workspace_bounds_world["x_range"][0], workspace_bounds_world["x_range"][1],
            workspace_bounds_world["y_range"][0], workspace_bounds_world["y_range"][1],
            workspace_bounds_world["z_range"][0], workspace_bounds_world["z_range"][1]
        ]
        
        # Generate grasp poses
        points = points.astype(np.float32)
        colors = colors.astype(np.float32)
        grasps, cloud = get_grasps(anygrasp, points, colors, lims)
        
        if len(grasps) == 0:
            return jsonify({"error": "No valid grasps detected"}), 404
        
        # Find nearest grasp pose
        find_nearest_time_start = time.time()
        nearest_grasp, nearest_idx = find_nearest_grasp_radius(target_position, grasps, extrinsic, radius=0.03)
        print(f"Nearest grasp search time: {time.time() - find_nearest_time_start}s")
        
        # Adjust RPY angles
        rpy = nearest_grasp[2].astype(float)
        if rpy[1] > 1.02 and rpy[1] < 1.92:
            target_pitch = 1.56
            pitch_error = rpy[1] - target_pitch
            
            rpy[1] = target_pitch
            
            # Fuzzy logic compensation (simplified)
            if abs(pitch_error) > 0.3:
                compensation_factor = 0.7
            elif abs(pitch_error) > 0.1:
                compensation_factor = 0.5
            else:
                compensation_factor = 0.3
            
            compensation = -compensation_factor * pitch_error
            roll_new = rpy[0] - rpy[2]
            
            # Normalize angle
            if roll_new > np.pi/2:
                roll_new -= np.pi
                if roll_new > np.pi/2:
                    roll_new -= np.pi
            elif roll_new < -np.pi/2:
                roll_new += np.pi
                if roll_new < -np.pi/2:
                    roll_new += np.pi
                
            rpy[0] = roll_new
            rpy[2] = 0

        nearest_grasp = nearest_grasp.astype(float)
        nearest_grasp[15] -= 0.0025  # Lower grasp by 0.5cm
        vis_grasps_nearest(grasps, nearest_idx)
        print(f"Total grasp processing time: {time.time() - time_start}s")
        
        # Build response
        quat = nearest_grasp[1]  # Quaternion [qw, qx, qy, qz]
        response = {
            "position": nearest_grasp[13:16].tolist(),
            "orientation": {
                "quaternion": quat,
                "rpy": rpy.tolist()
            },
            "score": nearest_grasp[0],
            "width": nearest_grasp[1],
            "metrics": {
                "distance": float(np.linalg.norm(nearest_grasp[13:16] - target_position))
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        import traceback
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "ok", "model_loaded": anygrasp_model is not None})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the grasp matching service")
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host IP address')
    parser.add_argument('--port', type=int, default=4499, help='Port number')
    args = parser.parse_args()
    
    app.run(host=args.host, port=args.port, debug=False)
