import streamlit as st
from parameters import *
import cv2
import torch
import numpy as np
from dependencies.DA.depth_anything_v2.dpt import DepthAnythingV2
import matplotlib.pyplot as plt
from utils import resize_frame_to_360p, get_optimal_device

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
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        encoder = 'vitb' # or 'vits', 'vitb', 'vitg'
        model = DepthAnythingV2(**model_configs[encoder])
        model.load_state_dict(torch.load(f'dependencies/depth_anything_v2_vitb.pth', map_location=DEVICE))
        model = model.to(DEVICE).eval()
        message.success(f"Depth model loaded successfully on {DEVICE}")
    except Exception as e:
        message.error(f"Error loading depth model: {str(e)}")
        st.stop()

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
        depth_normalized = depth / np.max(depth)  # Normalize to [0.0, 1.0] range
        
        sec_A_1.image(image, channels="BGR", use_container_width=True)
        sec_A_2.image(depth_normalized, use_container_width=True)

        depth_colored = plt.cm.inferno(depth_normalized)
        sec_B_1.image(depth_colored, use_container_width=True)

        depth_colored = plt.cm.twilight(depth_normalized)
        sec_B_2.image(depth_colored, use_container_width=True)

    # release the video capture
    capture.release()
