import streamlit as st
from parameters import *
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from utils import resize_frame_to_360p, get_optimal_device

# Try to import DepthAnything V2, with fallback
try:
    from dependencies.DA.depth_anything_v2.dpt import DepthAnythingV2
    DEPTH_ANYTHING_AVAILABLE = True
except ImportError:
    try:
        # Try alternative import paths
        from depth_anything_v2.dpt import DepthAnythingV2
        DEPTH_ANYTHING_AVAILABLE = True
    except ImportError:
        DEPTH_ANYTHING_AVAILABLE = False
        st.warning("""
        ⚠️ **DepthAnything V2 not available**

        Using fallback depth estimation based on edge detection and gradient analysis.
        For better results, install DepthAnything V2 dependencies.
        """)

        # Fallback depth estimation class
        class DepthAnythingV2:
            def __init__(self, **kwargs):
                # Accept any kwargs for compatibility
                _ = kwargs  # Suppress unused warning
                self.device = 'cpu'

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

            def load_state_dict(self, state_dict):
                # Accept state_dict for compatibility
                _ = state_dict  # Suppress unused warning
                pass

            def infer_image(self, image):
                """Fallback depth estimation using enhanced edge detection and gradient analysis"""
                if len(image.shape) == 3:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                else:
                    gray = image

                # Enhanced depth estimation using multiple techniques
                # 1. Edge detection
                edges = cv2.Canny(gray, 50, 150)

                # 2. Gradient magnitude
                grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)

                # 3. Combine edges and gradients
                combined = cv2.addWeighted(edges.astype(np.float32), 0.6,
                                         gradient_magnitude.astype(np.float32), 0.4, 0)

                # 4. Apply Gaussian blur for smoother depth map
                depth_map = cv2.GaussianBlur(combined, (21, 21), 0)

                # 5. Invert so closer objects appear brighter
                depth_map = 255 - depth_map

                # 6. Ensure we have some variation in the depth map
                if np.max(depth_map) == np.min(depth_map):
                    # Create artificial depth variation if image is uniform
                    h, w = depth_map.shape
                    y, x = np.ogrid[:h, :w]
                    center_y, center_x = h // 2, w // 2
                    distance_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    depth_map = 255 - (distance_from_center / np.max(distance_from_center) * 100)

                # 7. Normalize to 0-255 range and ensure proper data type
                depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)

                return depth_map.astype(np.float32)

st.set_page_config(page_title="Depth Analysis", layout="wide")

st.title("Depth Analysis")    
with st.expander("Why Depth Analysis?", expanded=True):
    st.success("Depth estimation is a critical computer vision technique that involves calculating the distance of objects from a camera using visual data. This is often achieved through methods like stereo vision, where images from two slightly different viewpoints are analyzed, or through monocular approaches that leverage deep learning models to infer depth from a single image. The result is typically a depth map, which provides a pixel-by-pixel representation of the scene's distance from the camera. This information is invaluable in various applications that require an understanding of the spatial layout of the environment.")
    st.info("In the context of smart traffic systems, depth estimation offers significant advantages. One of the key benefits is enhanced vehicle detection. By accurately determining the distance of vehicles from the camera, depth maps help differentiate between various objects in the scene, improving the accuracy of tracking and classification systems. This leads to more reliable data for traffic management, such as monitoring vehicle types, speeds, and movements. \n\nAdditionally, depth estimation can play a crucial role in collision avoidance. By continuously analyzing the distance between vehicles, a smart traffic system can predict potential collisions and take proactive measures to prevent accidents. This could involve adjusting traffic signals, warning drivers through connected vehicle systems, or even initiating emergency braking in autonomous vehicles.")


run = st.button("Run Application", type="primary", use_container_width=True)
message = st.empty()

if run:

    with st.expander("Depth Analysis", expanded=True):
        section_A = st.columns(2)
        with section_A[0]:
            sec_A_1 = st.empty()
        with section_A[1]:
            sec_A_2 = st.empty()

        section_B = st.columns(2)
        with section_B[0]:
            sec_B_1 = st.empty()
        with section_B[1]:
            sec_B_2 = st.empty()

    # Intelligent device selection for depth analysis
    DEVICE, device_info = get_optimal_device("auto")
    message.info(f"🧠 Depth Analysis using: {device_info['name']}")

    try:
        if DEPTH_ANYTHING_AVAILABLE:
            # Try to load the full DepthAnything V2 model
            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
            }
            encoder = 'vitb' # or 'vits', 'vitb', 'vitg'
            model = DepthAnythingV2(**model_configs[encoder])

            # Try to load the model weights
            try:
                model.load_state_dict(torch.load(f'dependencies/depth_anything_v2_vitb.pth', map_location=DEVICE))
                model = model.to(DEVICE).eval()
                message.success(f"✅ DepthAnything V2 model loaded successfully on {DEVICE}")
            except FileNotFoundError:
                message.warning("⚠️ Model weights not found. Using fallback depth estimation.")
                model = DepthAnythingV2()  # Use fallback
                DEPTH_ANYTHING_AVAILABLE = False
        else:
            # Use fallback model
            model = DepthAnythingV2()
            message.info(f"🔄 Using fallback depth estimation on {DEVICE}")
            st.info("""
            **Fallback Depth Estimation Active**

            Using enhanced edge detection and gradient analysis for depth estimation.
            This provides a reasonable approximation of scene depth based on:
            - Edge detection using Canny algorithm
            - Gradient magnitude calculation
            - Gaussian smoothing for realistic depth maps
            """)

    except Exception as e:
        message.error(f"Error loading depth model: {str(e)}")
        # Create fallback model as last resort
        model = DepthAnythingV2()
        message.warning("⚠️ Using basic fallback depth estimation")

    # loop through the frames
    try:
        capture = cv2.VideoCapture("rtsp://arjun.badola:AB%23ai2025@10.0.102.54:554/")
        if not capture.isOpened():
            message.error("Failed to connect to the video stream. Please check the camera connection.")
            st.stop()
    except Exception as e:
        message.error(f"Error initializing video capture: {str(e)}")
        st.stop()

    image_index = 0
    import time
    fps_counter = 0
    fps_timer = time.time()

    while capture.isOpened():
        try:
            ret, image = capture.read()
            if not ret:
                message.warning("Failed to read frame from video stream")
                capture.release()
                break
        except Exception as e:
            message.error(f"Error reading frame: {str(e)}")
            capture.release()
            break
        image_index+=1 # increment the image index
        image = resize_frame_to_360p(image)

        if image_index % int(FRAME_RATE/2) != 0:
            continue

        depth = model.infer_image(image.copy())

        # Proper normalization to [0.0, 1.0] range with edge case handling
        depth_min = np.min(depth)
        depth_max = np.max(depth)

        if depth_max > depth_min:
            # Normal case: normalize to [0, 1]
            depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            # Edge case: all values are the same, create a uniform depth map
            depth_normalized = np.ones_like(depth) * 0.5

        # Ensure values are strictly in [0, 1] range
        depth_normalized = np.clip(depth_normalized, 0.0, 1.0)

        sec_A_1.image(image, channels="BGR", use_container_width=True)
        sec_A_2.image(depth_normalized, use_container_width=True, clamp=True)

        # Apply colormap and ensure proper format for display
        depth_colored_inferno = plt.cm.inferno(depth_normalized)
        # Remove alpha channel if present and ensure [0,1] range
        if depth_colored_inferno.shape[-1] == 4:
            depth_colored_inferno = depth_colored_inferno[:, :, :3]
        depth_colored_inferno = np.clip(depth_colored_inferno, 0.0, 1.0)
        sec_B_1.image(depth_colored_inferno, use_container_width=True, clamp=True)

        depth_colored_twilight = plt.cm.twilight(depth_normalized)
        # Remove alpha channel if present and ensure [0,1] range
        if depth_colored_twilight.shape[-1] == 4:
            depth_colored_twilight = depth_colored_twilight[:, :, :3]
        depth_colored_twilight = np.clip(depth_colored_twilight, 0.0, 1.0)
        sec_B_2.image(depth_colored_twilight, use_container_width=True, clamp=True)

        # Track FPS
        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            message.success(f"🎯 Depth Analysis - Processing FPS: {fps_counter} | Frame: {image_index}")
            fps_counter = 0
            fps_timer = time.time()

    # release the video capture
    capture.release()
