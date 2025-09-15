import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import time

from collections import defaultdict, deque
from queue import Queue
from threading import Thread, Event

import supervision as sv

# ----------------------------------------------------------
#                 HELPER FUNCTIONS (SAME AS BEFORE)
# ----------------------------------------------------------
from utils import (
    create_heatmap, ViewTransformer, resize_frame_to_360p,
    get_optimal_device, get_inference_settings,
    load_model_with_fallback, clear_gpu_memory, get_memory_usage
)
from parameters import *

# ----------------------------------------------------------
#                 SESSION STATE INITIALIZATION
# ----------------------------------------------------------
# Initialize session state variables if they don't exist
# This ensures the page works even if users navigate directly here
if "detection_mode" not in st.session_state:
    # Set default values based on the first available model set
    first_model_set = list(MODEL_SETS.keys())[0]
    st.session_state["model_map"] = MODEL_SETS[first_model_set][0]
    st.session_state["detection_mode"] = list(st.session_state["model_map"].keys())[0]

if "device" not in st.session_state:
    st.session_state["device"] = "CPU"

if "confidence" not in st.session_state:
    st.session_state["confidence"] = 0.3

if "iou" not in st.session_state:
    st.session_state["iou"] = 0.5

if "selected_classes" not in st.session_state:
    # Get the first model set's class map
    first_model_set = list(MODEL_SETS.keys())[0]
    class_map = MODEL_SETS[first_model_set][1]
    st.session_state["class_map"] = class_map
    st.session_state["selected_classes"] = list(class_map.keys())

if "line_params" not in st.session_state:
    st.session_state["line_params"] = []

if "zone_params" not in st.session_state:
    # Default zone parameters (you may need to adjust these)
    st.session_state["zone_params"] = [(100, 100, 200, 100, 200, 200, 100, 200, 100, 100)]

if "speed_width_buffer" not in st.session_state:
    st.session_state["speed_width_buffer"] = 10

if "speed_height_buffer" not in st.session_state:
    st.session_state["speed_height_buffer"] = 10

if "frame0" not in st.session_state:
    # Create a default frame if none exists
    st.session_state["frame0"] = np.zeros((360, 640, 3), dtype=np.uint8)

def frame_grabber(rtsp_link, frame_queue, stop_event, target_fps=10):
    """
    Continuously read frames from the RTSP stream and put only every nth frame
    in the queue such that the effective frame rate is close to 'target_fps'.
    """
    cap = None
    try:
        cap = cv2.VideoCapture(rtsp_link)
        if not cap.isOpened():
            print(f"Error: Could not open video stream: {rtsp_link}")
            return

        skip_factor = max(1, 30//target_fps)  # If ~30 FPS, process 1 out of every 6 => ~5 FPS
        frame_count = 0

        while not stop_event.is_set():
            try:
                ret, frame = cap.read()
                if not ret:
                    print("Warning: Failed to read frame from video stream")
                    break

                frame_count += 1
                if frame_count % skip_factor != 0:
                    continue

                # Optionally resize
                frame = resize_frame_to_360p(frame)
                if not frame_queue.full():
                    frame_queue.put(frame)
            except Exception as e:
                print(f"Error processing frame: {str(e)}")
                break

    except Exception as e:
        print(f"Error initializing video capture: {str(e)}")
    finally:
        if cap is not None:
            cap.release()

@st.cache_data
def load_model(det_mode, _device="cpu"):
    """Load and cache the model depending on the detection mode with enhanced error handling."""
    try:
        # Clear GPU memory before loading
        clear_gpu_memory()

        model_type = st.session_state["model_map"][det_mode][0]
        model_path = st.session_state["model_map"][det_mode][1]

        # Use enhanced model loading with fallback
        model = load_model_with_fallback(model_path, model_type, _device)

        if model is None:
            st.error("Failed to load any model. Please check your model files.")
            return None

        # Display memory usage
        memory_info = get_memory_usage()
        if memory_info["gpu_percent"] > 0:
            st.info(f"🧠 Model loaded. GPU Memory: {memory_info['gpu_memory']} ({memory_info['gpu_percent']:.1f}%)")

        return model
    except Exception as e:
        st.error(f"Critical error loading model: {str(e)}")
        return None


# ----------------------------------------------------------
#               STREAMLIT PAGE CONFIG & TITLE
# ----------------------------------------------------------
st.set_page_config(page_title="📊 Real-time Analytics", layout="wide")

# Custom CSS for analysis dashboard
st.markdown("""
<style>
    .analysis-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }

    .status-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        margin: 0.25rem;
    }

    .status-running {
        background: linear-gradient(45deg, #4CAF50, #45a049);
        color: white;
    }

    .status-stopped {
        background: linear-gradient(45deg, #f44336, #da190b);
        color: white;
    }

    .status-processing {
        background: linear-gradient(45deg, #ff9800, #f57c00);
        color: white;
    }

    .dashboard-section {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# Page header
st.markdown("""
<div class="analysis-header">
    <h1>📊 Real-time Traffic Analytics</h1>
    <p>AI-powered monitoring and analysis dashboard</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
#           CONTROL PANEL & STATUS
# ----------------------------------------------------------
st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)

# Initialize session state
if 'analysis_running' not in st.session_state:
    st.session_state['analysis_running'] = False

# Control buttons
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    run_app = st.button("🚀 Start Analysis", type="primary", use_container_width=True)
with col2:
    stop_app = st.button("⏹️ Stop Analysis", type="secondary", use_container_width=True)

# Handle button clicks immediately
if stop_app:
    st.session_state['analysis_running'] = False
    st.success("🛑 Analysis stopped by user")
    st.rerun()

if run_app and not stop_app:
    st.session_state['analysis_running'] = True
    st.success("🚀 Analysis started!")

with col3:
    # System status indicator with real-time update
    status_color = "🟢" if st.session_state['analysis_running'] else "🔴"
    status_text = "Running" if st.session_state['analysis_running'] else "Stopped"
    status_bg = 'linear-gradient(45deg, #4CAF50, #45a049)' if st.session_state['analysis_running'] else 'linear-gradient(45deg, #f44336, #da190b)'

    st.markdown(f"""
    <div style="text-align: center; padding: 15px; border-radius: 12px;
                background: {status_bg};
                color: white; font-weight: bold; font-size: 16px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.2);
                border: 2px solid rgba(255,255,255,0.3);">
        {status_color} System Status: {status_text}
    </div>
    """, unsafe_allow_html=True)

    # Additional status metrics
    if st.session_state['analysis_running']:
        st.markdown("""
        <div style="margin-top: 10px; text-align: center; font-size: 12px; color: #666;">
            ⚡ Real-time processing active
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="margin-top: 10px; text-align: center; font-size: 12px; color: #666;">
            💤 System idle
        </div>
        """, unsafe_allow_html=True)

message = st.empty()
st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------------
#                ANALYTICS DASHBOARD SECTIONS
# ----------------------------------------------------------
st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)
with st.expander("📊 Analytics Dashboard", expanded=True):
    st.markdown("""
    <div class="metric-card">
        <h3>📈 Real-time Traffic Insights</h3>
        <p>Live analytics and visualizations from AI-powered traffic monitoring</p>
    </div>
    """, unsafe_allow_html=True)

    section_dashboard_A = st.columns(2)
    with section_dashboard_A[0]:
        st.markdown("#### 🚗 Vehicle Distribution")
        sec_dash_A_1 = st.empty()
    with section_dashboard_A[1]:
        st.markdown("#### 🛣️ Lane-wise Analysis")
        sec_dash_A_2 = st.empty()

    section_dashboard_B = st.columns(2)
    with section_dashboard_B[0]:
        st.markdown("#### 📊 Traffic Volume")
        sec_dash_B_1 = st.empty()
    with section_dashboard_B[1]:
        st.markdown("#### 🚦 Lane Traffic Flow")
        sec_dash_B_2 = st.empty()

    section_dashboard_C = st.columns(2)
    with section_dashboard_C[0]:
        st.markdown("#### ⚡ Speed Analysis by Type")
        sec_dash_C_1 = st.empty()
    with section_dashboard_C[1]:
        st.markdown("#### 📈 Speed Trends")
        sec_dash_C_2 = st.empty()
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)
with st.expander("🎯 Vehicle Tracking", expanded=True):
    st.markdown("""
    <div class="metric-card">
        <h3>🎯 Real-time Object Tracking</h3>
        <p>Advanced AI tracking with trajectory visualization</p>
    </div>
    """, unsafe_allow_html=True)

    section_B = st.columns(2)
    with section_B[0]:
        st.markdown("#### 🎥 Live Tracking View")
        flow_section_1 = st.empty()
    with section_B[1]:
        st.markdown("#### 🌙 Enhanced Tracking View")
        flow_section_2 = st.empty()
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)
with st.expander("📊 Traffic Flow Analysis", expanded=True):
    st.markdown("""
    <div class="metric-card">
        <h3>📊 Flow Estimation & Counting</h3>
        <p>Intelligent vehicle counting and flow analysis</p>
    </div>
    """, unsafe_allow_html=True)

    section_C = st.columns(2)
    with section_C[0]:
        st.markdown("#### 🏷️ Vehicle Classification")
        count_section_1 = st.empty()
    with section_C[1]:
        st.markdown("#### 📏 Counting Lines")
        count_section_2 = st.empty()
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)
with st.expander("🔥 Traffic Density Heatmap", expanded=True):
    st.markdown("""
    <div class="metric-card">
        <h3>🔥 Density Analysis</h3>
        <p>Heat mapping for traffic congestion visualization</p>
    </div>
    """, unsafe_allow_html=True)

    section_D = st.columns(2)
    with section_D[0]:
        st.markdown("#### 📍 Live Density Map")
        sec_D_1 = st.empty()
    with section_D[1]:
        st.markdown("#### 🔥 Historical Heatmap")
        sec_D_2 = st.empty()
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="dashboard-section">', unsafe_allow_html=True)
with st.expander("⚡ Speed Monitoring", expanded=True):
    st.markdown("""
    <div class="metric-card">
        <h3>⚡ Speed Analysis</h3>
        <p>Real-time speed detection and monitoring</p>
    </div>
    """, unsafe_allow_html=True)

    section_E = st.columns(2)
    with section_E[0]:
        st.markdown("#### 🏷️ Speed Classification")
        sec_E_1 = st.empty()
    with section_E[1]:
        st.markdown("#### ⚡ Speed Visualization")
        sec_E_2 = st.empty()
st.markdown('</div>', unsafe_allow_html=True)


def run_inference_loop(
    model,
    device,
    frame_queue,
    stop_event,
    frame0_shape,
    st_widgets,
    flush_time=30
):
    """
    Main inference + visualization loop.  
    Restarts after `flush_time` seconds, flushing all data/tracker states.
    """
    (
        sec_dash_A_1, sec_dash_A_2,
        sec_dash_B_1, sec_dash_B_2,
        sec_dash_C_1, sec_dash_C_2,
        flow_section_1, flow_section_2,
        count_section_1, count_section_2,
        sec_D_1, sec_D_2,
        sec_E_1, sec_E_2,
        message
    ) = st_widgets

    # ------------------ PREPARE BACKEND ------------------
    # get the detection settings
    confidence_threshold = st.session_state["confidence"]
    iou_threshold        = st.session_state["iou"]

    selected_classes     = st.session_state["selected_classes"]
    classID = [st.session_state["class_map"][cls] for cls in selected_classes]
    id_cls_map = {v: k for k, v in st.session_state["class_map"].items()}

    # Re-initialize the tracker
    tracker = sv.ByteTrack()
    tracker.reset()

    # set up line zones
    line_params = st.session_state["line_params"]
    line_zones = []
    line_annotators = []
    for i, line in enumerate(line_params):
        start_pt = sv.Point(line[0], line[1])
        end_pt   = sv.Point(line[2], line[3])
        lz       = sv.LineZone(start_pt, end_pt, triggering_anchors=[sv.Position.CENTER])
        line_zones.append(lz)
        line_annotators.append(
            sv.LineZoneAnnotator(
                color=sv.Color(161, 255, 70),
                text_scale=0.5,
                custom_in_text=f"Lane {i+1} [Out]",
                custom_out_text=f"Lane {i+1} [In]",
                text_thickness=1
            )
        )

    # set up heatmap
    heatmapAnnotator = SUPERVISION_ANNOTATORS["Heatmap"]
    track_history    = defaultdict(lambda: [])
    last_positions   = {}
    heatmap          = np.zeros(frame0_shape, dtype=np.float32)

    # setup for speed analysis
    coordinates_for_speed  = defaultdict(lambda: deque(maxlen=FRAME_RATE))
    (x1, y1, x2, y2, x3, y3, x4, y4, bredth, length) = st.session_state["zone_params"][0]
    width_buffer  = st.session_state["speed_width_buffer"]
    height_buffer = st.session_state["speed_height_buffer"]

    SOURCE = np.array([
        [x1-width_buffer, y1-height_buffer],
        [x2-width_buffer, y2-height_buffer],
        [x4-width_buffer, y4-height_buffer],
        [x3-width_buffer, y3-height_buffer]
    ])
    TARGET_WIDTH  = bredth
    TARGET_HEIGHT = length
    TARGET = np.array([
        [0, 0],
        [TARGET_WIDTH - 1, 0],
        [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
        [0, TARGET_HEIGHT - 1],
    ])
    view_transformer       = ViewTransformer(source=SOURCE, target=TARGET)
    bounding_box_annotator = SUPERVISION_ANNOTATORS["Boxes"]

    # data setup for visualization
    vehicle_distribution_map           = {}
    vehicle_in_scene_map               = {}
    lane_wise_vehicle_distribution_maps = []
    lane_wise_vehicle_in_scene_maps     = []
    for _ in range(len(line_zones)):
        lane_wise_vehicle_distribution_maps.append({})
        lane_wise_vehicle_in_scene_maps.append({})
    vehicle_speed_class_map            = {}
    vehicle_speed_time_map             = {}

    # ----------------- MAIN LOOP: PROCESS INFERENCE ------------------
    image_index = 0
    fps_counter = 0
    fps_timer   = time.time()

    # We'll track the start time for the flush window
    session_start_time = time.time()

    # Read frames until `stop_event` or we exceed flush_time
    while not stop_event.is_set():
        # Check if analysis should be stopped
        if not st.session_state.get('analysis_running', False):
            message.warning("🛑 Analysis stopped by user request")
            break

        # Check flush time
        if time.time() - session_start_time >= flush_time:
            # Stop and flush everything by returning.
            # The caller can re-invoke this function to restart from scratch.
            message.info("🔄 Flushing data & restarting the routine...")
            break

        # Try to get a frame from the queue
        try:
            frame = frame_queue.get(timeout=2.0)
        except:
            st.warning("No frames received in the last 2 seconds. Stopping this session...")
            break

        if frame is None:
            break

        # --------------- START PROCESSING ---------------
        image_index += 1

        # Perform detection with optimized settings
        results = model.track(
            frame,
            conf=confidence_threshold,
            iou=iou_threshold,
            device=device,
            classes=classID,
            max_det=inference_settings["max_det"],
            half=inference_settings["half"],
            agnostic_nms=inference_settings["agnostic_nms"]
        )
        detections = sv.Detections.from_ultralytics(results[0])
        detections = tracker.update_with_detections(detections)

        # ---------- (1) VEHICLE TRACKING DISPLAY ----------
        # Flow on original image
        annotated_flow = SUPERVISION_ANNOTATORS["Dot"].annotate(frame.copy(), detections=detections)
        annotated_flow = SUPERVISION_ANNOTATORS["Trace"].annotate(annotated_flow, detections=detections)
        flow_section_1.image(annotated_flow, channels="BGR", use_container_width=True)

        # Flow on dark background
        overlay = frame.copy()
        output  = frame.copy()
        alpha   = 0.9
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)

        annotated_flow_dark = SUPERVISION_ANNOTATORS["Dot"].annotate(output, detections=detections)
        annotated_flow_dark = SUPERVISION_ANNOTATORS["Trace"].annotate(annotated_flow_dark, detections=detections)
        flow_section_2.image(annotated_flow_dark, channels="BGR", use_container_width=True)

        # ---------- (2) VEHICLE FLOW ESTIMATION ----------
        label_annotator = sv.LabelAnnotator(
            text_scale=0.5,
            text_thickness=1,
            text_padding=5,
            text_position=sv.Position.TOP_CENTER
        )
        _labels = [f"{id_cls_map[cls].upper()}" for cls in detections.class_id]
        annotated_label = label_annotator.annotate(frame.copy(), detections=detections, labels=_labels)
        count_section_1.image(annotated_label, channels="BGR", use_container_width=True)
        sec_E_1.image(annotated_label, channels="BGR", use_container_width=True)

        # Line zone detection
        annotated_line = frame.copy()
        for idx, (line_zone, line_annotator) in enumerate(zip(line_zones, line_annotators)):
            trigger = line_zone.trigger(detections=detections)
            annotated_line = line_annotator.annotate(annotated_line, line_counter=line_zone)
            
            for isIn, isOut, cls_id in zip(trigger[0], trigger[1], detections.class_id):
                if isIn or isOut:
                    v_class = id_cls_map[cls_id].upper()
                    vehicle_distribution_map[v_class] = vehicle_distribution_map.get(v_class, 0) + 1

                    lane_wise_vehicle_distribution_maps[idx][v_class] = \
                        lane_wise_vehicle_distribution_maps[idx].get(v_class, 0) + 1

            # Record vehicles in scene per second
            if image_index % FRAME_RATE == 0:
                in_out_count = line_zone.in_count + line_zone.out_count
                current_sec  = image_index // FRAME_RATE
                prev_sec     = current_sec - 1

                if prev_sec in lane_wise_vehicle_in_scene_maps[idx]:
                    lane_wise_vehicle_in_scene_maps[idx][current_sec] = (
                        in_out_count - lane_wise_vehicle_in_scene_maps[idx][prev_sec]
                    )
                else:
                    lane_wise_vehicle_in_scene_maps[idx][current_sec] = in_out_count

        count_section_2.image(annotated_line, channels="BGR", use_container_width=True)

        if image_index % FRAME_RATE == 0:
            vehicle_in_scene_map[image_index // FRAME_RATE] = len(detections.class_id)

        # ---------- (3) VEHICLE DENSITY (HEATMAP) ----------
        annotated_density = heatmapAnnotator.annotate(frame.copy(), detections=detections)
        sec_D_1.image(annotated_density, channels="BGR", use_container_width=True)

        trck_ids = [tid for tid in detections.tracker_id]
        overlay_heat, heatmap, track_history, last_positions = create_heatmap(
            results, trck_ids, track_history, last_positions, frame.copy(), heatmap
        )
        sec_D_2.image(overlay_heat, channels="BGR", use_container_width=True)

        # ---------- (4) SPEED ANALYSIS ----------
        points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        points = view_transformer.transform_points(points=points).astype(int)
        for tracker_id, [_, y] in zip(detections.tracker_id, points):
            coordinates_for_speed[tracker_id].append(y)

        labels = []
        total_speed = 0
        total_count = 0

        for tracker_id, class_id in zip(detections.tracker_id, detections.class_id):
            if len(coordinates_for_speed[tracker_id]) < FRAME_RATE / 2:
                labels.append("Analyzing...")
            else:
                coordinate_start = coordinates_for_speed[tracker_id][-1]
                coordinate_end   = coordinates_for_speed[tracker_id][0]
                distance         = abs(coordinate_start - coordinate_end)
                t_time           = len(coordinates_for_speed[tracker_id]) / FRAME_RATE
                speed            = distance / t_time * 3.6  # to km/h

                labels.append(f"{int(speed)} km/h")

                cls_name = id_cls_map[class_id].upper()
                if cls_name not in vehicle_speed_class_map:
                    vehicle_speed_class_map[cls_name] = [speed, 1]
                else:
                    vehicle_speed_class_map[cls_name][0] += speed
                    vehicle_speed_class_map[cls_name][1] += 1

                total_speed += speed
                total_count += 1

        if image_index % FRAME_RATE == 0:
            current_sec = image_index // FRAME_RATE
            if total_count > 0:
                vehicle_speed_time_map[current_sec] = total_speed / total_count
            else:
                vehicle_speed_time_map[current_sec] = 0

        annotated_speed = bounding_box_annotator.annotate(
            scene=frame.copy(), detections=detections
        )
        annotated_speed = label_annotator.annotate(
            scene=annotated_speed, detections=detections, labels=labels
        )
        sec_E_2.image(annotated_speed, channels="BGR", use_container_width=True)

        # ---------- (5) DASHBOARD UPDATES (PIE, HIST, etc.) -----------
        # We only update the charts once every second (i.e. each time we cross `image_index % FRAME_RATE == 0`)
        if image_index % FRAME_RATE == 0:
            # (a) Vehicle distribution total
            types_list = list(vehicle_distribution_map.keys())
            count_list = list(vehicle_distribution_map.values())
            if len(types_list) > 0:
                df = pd.DataFrame(list(zip(types_list, count_list)), columns=["Type", "Count"])
                fig = px.pie(df, values='Count', names='Type', title='Vehicle Distribution', hole=0.3)
                sec_dash_A_1.plotly_chart(fig, use_container_width=True, key=f"vehicle_distribution_pie_{image_index}")

            # (b) Vehicle distribution in lanes
            types_list_combined = []
            count_list_combined = []
            lane_list_combined  = []
            for i, lane_map in enumerate(lane_wise_vehicle_distribution_maps):
                for k, v in lane_map.items():
                    types_list_combined.append(k)
                    count_list_combined.append(v)
                    lane_list_combined.append(f"Lane {i+1}")

            if types_list_combined:
                df = pd.DataFrame(
                    list(zip(types_list_combined, count_list_combined, lane_list_combined)),
                    columns=["Type", "Count", "Lane"]
                )
                fig = px.histogram(df, x='Type', y='Count', color='Lane',
                                   title='Vehicle Distribution by Lanes', barmode='group')
                sec_dash_A_2.plotly_chart(fig, use_container_width=True, key=f"vehicle_distribution_lanes_{image_index}")

            # (c) Vehicle in scene total
            if len(vehicle_in_scene_map) > 0:
                time_list  = list(vehicle_in_scene_map.keys())
                count_list = list(vehicle_in_scene_map.values())
                df = pd.DataFrame(list(zip(time_list, count_list)), columns=["Time", "Count"])
                fig = px.line(df, x='Time', y='Count', title='Vehicle In Scene', markers=True)
                sec_dash_B_1.plotly_chart(fig, use_container_width=True, key=f"vehicle_in_scene_total_{image_index}")

            # (d) Vehicle in scene in lanes
            time_list_combined  = []
            count_list_combined = []
            lane_list           = []
            for i, lane_time_map in enumerate(lane_wise_vehicle_in_scene_maps):
                for t, c in lane_time_map.items():
                    time_list_combined.append(t)
                    count_list_combined.append(c)
                    lane_list.append(f"Lane {i+1}")

            if time_list_combined:
                df = pd.DataFrame(
                    list(zip(time_list_combined, count_list_combined, lane_list)),
                    columns=["Time", "Count", "Lane"]
                )
                fig = px.funnel(df, x='Time', y='Count', color='Lane',
                                title='Vehicle In Scene by Lanes')
                sec_dash_B_2.plotly_chart(fig, use_container_width=True, key=f"vehicle_in_scene_lanes_{image_index}")

            # (e) Vehicle speed class wise
            if len(vehicle_speed_class_map) > 0:
                types_list = list(vehicle_speed_class_map.keys())
                speed_list = [
                    vehicle_speed_class_map[cls][0] / vehicle_speed_class_map[cls][1]
                    for cls in types_list
                ]
                df = pd.DataFrame(list(zip(types_list, speed_list)), columns=["Type", "Avg. Speed"])
                fig = px.bar_polar(df, r='Avg. Speed', theta='Type',
                                   title='Vehicle Speed Analysis',
                                   labels={'Type': 'Type', 'Avg. Speed': 'Speed (km/h)'},
                                   color='Type')
                sec_dash_C_1.plotly_chart(fig, use_container_width=True, key=f"vehicle_speed_class_{image_index}")

            # (f) Vehicle speed time wise
            if len(vehicle_speed_time_map) > 0:
                time_list  = list(vehicle_speed_time_map.keys())
                speed_list = list(vehicle_speed_time_map.values())
                df = pd.DataFrame(list(zip(time_list, speed_list)), columns=["Time", "Avg. Speed"])
                fig = px.area(df, x='Time', y='Avg. Speed',
                              title='Vehicle Speed Analysis',
                              labels={'Time': 'Time (s)', 'Avg. Speed': 'Avg. Speed (km/h)'})
                sec_dash_C_2.plotly_chart(fig, use_container_width=True, key=f"vehicle_speed_time_{image_index}")

        # Count FPS and update status
        fps_counter += 1
        if (time.time() - fps_timer) >= 1.0:
            # Update session state to ensure status remains active
            st.session_state['analysis_running'] = True
            message.success(f"🚀 Analysis Running - Processing FPS: {fps_counter} | Frame: {image_index}")
            fps_counter = 0
            fps_timer   = time.time()

    # End of loop => either flush time exceeded or no frames.
    # We'll close gracefully here.
    stop_event.set()

    # Update session state when analysis completes
    st.session_state['analysis_running'] = False


# ----------------------------------------------------------
#                    MAIN STREAMLIT LOGIC
# ----------------------------------------------------------
#           MAIN ANALYSIS LOGIC
# ----------------------------------------------------------
if st.session_state['analysis_running'] and run_app and not stop_app:
    # -------------------------------------
    # 1. INTELLIGENT DEVICE SELECTION & MODEL LOADING
    # -------------------------------------
    selected_device = st.session_state["device"]

    # Get optimal device with intelligent fallback
    if selected_device == "GPU":
        device, device_info = get_optimal_device("gpu")
    else:
        device, device_info = get_optimal_device("cpu")

    # Display device information
    if device_info["type"] == "cuda":
        message.success(f"🚀 Using {device_info['name']} with {device_info['memory']}")
    elif device_info["type"] == "mps":
        message.success(f"🍎 Using {device_info['name']}")
    else:
        message.info(f"💻 Using {device_info['name']}")

    # Load model with device optimization
    det_mode = st.session_state["detection_mode"]
    model = load_model(det_mode, device)

    # Get inference settings optimized for the device
    inference_settings = get_inference_settings(device)

    # RTSP link or video path
    rtsp_link = "rtsp://arjun.badola:AB%23ai2025@10.0.102.54:554/"

    # If you have an initial frame shape from st.session_state["frame0"], 
    # or any known fallback shape, do that. Example:
    if "frame0" in st.session_state:
        # shape for the heatmap => (height, width, channels)
        fallback_shape = st.session_state["frame0"].shape
    else:
        # In case there's no initial frame, use some default
        fallback_shape = (360, 640, 3)  # (H, W, C)

    while True:
        # 2. Start the thread to read frames
        frame_queue = Queue(maxsize=10)
        stop_event  = Event()
        grabber_thread = Thread(
            target=frame_grabber,
            args=(rtsp_link, frame_queue, stop_event, 10),  
            daemon=True
        )
        grabber_thread.start()

        # 3. Run the inference loop for 10 seconds, then flush & restart
        run_inference_loop(
            model=model,
            device=device,
            frame_queue=frame_queue,
            stop_event=stop_event,
            frame0_shape=fallback_shape,
            # Pack all placeholders needed for function
            st_widgets=(
                sec_dash_A_1, sec_dash_A_2,
                sec_dash_B_1, sec_dash_B_2,
                sec_dash_C_1, sec_dash_C_2,
                flow_section_1, flow_section_2,
                count_section_1, count_section_2,
                sec_D_1, sec_D_2,
                sec_E_1, sec_E_2,
                message
            ),
            flush_time=350  
        )

        # 4. Stop the frame thread & join
        stop_event.set()
        grabber_thread.join()

        if stop_app:
            break

    message.info("🔄 Analysis completed successfully.")

else:
    # Show status when analysis is not running
    if not st.session_state['analysis_running']:
        message.info("📊 Ready to start analysis. Click '🚀 Start Analysis' to begin real-time monitoring.")
    elif stop_app:
        message.warning("🛑 Analysis was stopped. Click '🚀 Start Analysis' to restart.")
