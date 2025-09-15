
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import time
from queue import Queue
from threading import Thread, Event
from collections import defaultdict, deque

# Import your custom modules
from ultralytics import YOLOWorld
import supervision as sv
from parameters import (
    MODEL_MAP_SET_TEXT, 
    SUPERVISION_ANNOTATORS, 
    FRAME_RATE
)
from utils import (
    create_heatmap, ViewTransformer, resize_frame_to_360p,
    get_optimal_device, optimize_model_for_device, get_inference_settings
)

# ----------------------------------------------------------
#                  HELPER FUNCTIONS
# ----------------------------------------------------------
def frame_grabber(rtsp_link, frame_queue, stop_event, target_fps=5):
    """
    Continuously read frames from the RTSP stream and put only every nth frame
    in the queue such that the effective frame rate is close to 'target_fps'.
    """
    cap = cv2.VideoCapture(rtsp_link)

    # If your camera is ~30 FPS, we'll skip frames so that the output is ~5 FPS.
    # You can also dynamically compute this skip factor if you read the camera's
    # actual FPS using cap.get(cv2.CAP_PROP_FPS).
    skip_factor = max(1, 30 // target_fps)  # Use target_fps to calculate skip factor

    frame_count = 0

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            # If there's a read failure, you might break or re-try 
            break

        frame_count += 1

        # Only process every nth frame
        if frame_count % skip_factor != 0:
            continue

        # Optionally resize to speed up inference
        frame = resize_frame_to_360p(frame)

        frame_queue.put(frame)

    cap.release()

@st.cache_data
def load_text_model(model_key, classes):
    """
    Load and cache your YOLOWorld model based on selected model size.
    Then set the text prompt classes.
    """
    try:
        model_path = MODEL_MAP_SET_TEXT[model_key]  # e.g., "YOLO-World/text-model-large.pt"
        model = YOLOWorld(model_path)
        model.set_classes(classes)
        return model
    except ImportError as e:
        if "clip" in str(e).lower():
            st.error("""
            🚨 **Missing CLIP Dependency**

            The CLIP library is required for text-based detection. Please install it using:
            ```bash
            pip install git+https://github.com/openai/CLIP.git
            ```
            """)
        else:
            st.error(f"Import error: {e}")
        return None
    except Exception as e:
        st.error(f"Error loading YOLOWorld model: {e}")
        # Fallback to regular YOLO model
        try:
            from ultralytics import YOLO
            fallback_model = YOLO("yolov8n.pt")
            st.warning("⚠️ Using fallback YOLO model instead of YOLOWorld")
            return fallback_model
        except Exception as fallback_error:
            st.error(f"Fallback model loading failed: {fallback_error}")
            return None

# ----------------------------------------------------------
#               STREAMLIT PAGE CONFIG & TITLE
# ----------------------------------------------------------
st.set_page_config(page_title="Text Based Analysis", layout="wide")
st.title("Analysis Dashboard")

# ----------------------------------------------------------
#               DETECTOR SETUP EXPANDER
# ----------------------------------------------------------
with st.expander("Detector Setup", expanded=True):
    detector_setting_col = st.columns(2)
    with detector_setting_col[0]:
        text_prompt = st.text_input(
            "What Do You Want To Detect", 
            "Red Car, Blue Car", 
            help="Enter the classes you want to detect, separated by commas."
        )
        text_confidence = st.slider(
            "Set the Confidence Threshold", 
            0.0, 1.0, 0.3, 0.01, 
            help="Minimum probability to be considered a valid detection."
        )
    with detector_setting_col[1]:
        st.session_state["text_model_size"] = st.selectbox(
            "Select the Model Size", 
            list(MODEL_MAP_SET_TEXT.keys()),
            help="Select your text-based model size."
        )
        text_iou = st.slider(
            "Set the IoU Threshold", 
            0.0, 1.0, 0.5, 0.01, 
            help="Minimum overlap for bounding boxes to be considered the same object."
        )

# ----------------------------------------------------------
#         BUTTONS TO START/STOP THE APPLICATION
# ----------------------------------------------------------
run_app = st.button("Run Application", type="secondary", use_container_width=True)
stop_app = st.button("Stop Application", type="secondary", use_container_width=True)
message = st.empty()

# ----------------------------------------------------------
#         DASHBOARD / VISUALIZATION PLACEHOLDERS
# ----------------------------------------------------------
with st.expander("Dashboard", expanded=True):
    st.info("This section displays the analysis results on the video frames.")
    section_dashboard_A = st.columns(2)   
    with section_dashboard_A[0]:
        sec_dash_A_1 = st.empty()
    with section_dashboard_A[1]:
        sec_dash_A_2 = st.empty()

    section_dashboard_B = st.columns(2)
    with section_dashboard_B[0]:
        sec_dash_B_1 = st.empty()
    with section_dashboard_B[1]:
        sec_dash_B_2 = st.empty()

    section_dashboard_C = st.columns(2)
    with section_dashboard_C[0]:
        sec_dash_C_1 = st.empty()
    with section_dashboard_C[1]:
        sec_dash_C_2 = st.empty()



with st.expander("Object(s) Tracking", expanded=True):
    st.info("This section displays the tracking results on the video frames.")
    section_B = st.columns(2)
    with section_B[0]:
        flow_section_1 = st.empty()
    with section_B[1]:
        flow_section_2 = st.empty()

with st.expander("Object(s) Flow Estimation", expanded=True):
    st.info("This section displays the flow estimation results on the video frames.")
    section_C = st.columns(2)
    with section_C[0]:
        count_section_1 = st.empty()
    with section_C[1]:
        count_section_2 = st.empty()

with st.expander("Object(s) Density Analysis", expanded=True):
    st.info("This section displays the density analysis results on the video frames.")
    section_D = st.columns(2)
    with section_D[0]:
        sec_D_1 = st.empty()
    with section_D[1]:
        sec_D_2 = st.empty()

with st.expander("Object(s) Speed Analysis", expanded=True):
    st.info("This section displays the speed analysis results on the video frames.")
    section_E = st.columns(2)
    with section_E[0]:
        sec_E_1 = st.empty()
    with section_E[1]:
        sec_E_2 = st.empty()

# ----------------------------------------------------------
#           RUN APPLICATION LOGIC (MULTI-THREAD)
# ----------------------------------------------------------
if run_app and not stop_app:
    # ------------------ PREPARE BACKEND ------------------
    # 1) Detection & Device Setup
    selected_device = st.session_state["device"]  # e.g., "CPU" or "GPU"
    detection_classes = [cls.strip() for cls in text_prompt.split(",")]
    id_cls_map = {i: c.strip().upper() for i, c in enumerate(detection_classes)}

    # Intelligent device selection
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

    # Load and optimize model
    model_size_key = st.session_state["text_model_size"]
    model = load_text_model(model_size_key, detection_classes)

    # Check if model loading failed
    if model is None:
        st.error("❌ Failed to load text-based detection model. Please check dependencies and try again.")
        st.stop()

    model = optimize_model_for_device(model, device)

    # Get inference settings
    inference_settings = get_inference_settings(device)

    # 2) Initialize tracker
    tracker = sv.ByteTrack()
    tracker.reset()

    # 3) Line Zones for counting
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
                text_scale=0.8,
                custom_in_text=f"Lane {i+1} [In]",
                custom_out_text=f"Lane {i+1} [Out]",
                text_thickness=1
            )
        )

    # 4) Heatmap
    heatmapAnnotator = SUPERVISION_ANNOTATORS["Heatmap"]
    track_history    = defaultdict(lambda: [])
    last_positions   = {}
    # We take a placeholder frame from session state, or handle otherwise
    # (In your code, "frame0" might exist from earlier logic.)
    _im      = st.session_state["frame0"]
    heatmap  = np.zeros((_im.shape[0], _im.shape[1], 3), dtype=np.float32)

    # 5) Speed Analysis Setup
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

    # 6) Data Structures for Visualization
    vehicle_distribution_map           = {}
    vehicle_in_scene_map               = {}
    lane_wise_vehicle_distribution_maps = []
    lane_wise_vehicle_in_scene_maps     = []
    for _ in range(len(line_zones)):
        lane_wise_vehicle_distribution_maps.append({})
        lane_wise_vehicle_in_scene_maps.append({})
    vehicle_speed_class_map            = {}
    vehicle_speed_time_map             = {}

    # -------------------------------------------------------
    #       MULTI-THREADING SETUP FOR FRAME CAPTURE
    # -------------------------------------------------------
    frame_queue = Queue(maxsize=10)  # limit queue size to prevent memory issues
    stop_event  = Event()

    # RTSP Link (or local file):
    rtsp_link = "rtsp://arjun.badola:AB%23ai2025@10.0.102.54:554/"
    
    # Start Frame Grabber Thread
    grabber_thread = Thread(
        target=frame_grabber, 
        args=(rtsp_link, frame_queue, stop_event), 
        daemon=True
    )
    grabber_thread.start()

    # -------------------------------------------------------
    #                MAIN PROCESSING LOOP
    # -------------------------------------------------------
    image_index = 0
    fps_counter = 0
    t0          = time.time()

    while True:
        if stop_app:
            # If user hits "Stop Application", break
            break

        # Dequeue a frame (wait max 2 seconds)
        try:
            frame = frame_queue.get(timeout=2.0)
        except:
            st.warning("No frames received in the last 2 seconds. Exiting...")
            break

        if frame is None:
            # Means the grabber thread is done or gave up
            break

        image_index += 1
        _image = frame.copy()

        # -------- 1) Run inference (predict) with optimized settings --------
        results = model.predict(
            source=_image,
            conf=text_confidence,
            iou=text_iou,
            device=device,
            max_det=inference_settings["max_det"],
            half=inference_settings["half"],
            agnostic_nms=inference_settings["agnostic_nms"]
        )
        detections = sv.Detections.from_ultralytics(results[0])
        # Tracker update
        detections = tracker.update_with_detections(detections)

        # # -------- 2) Visualize Detection Columns --------
        # for i in range(num_detection_columns):
        #     annotated_frame = SUPERVISION_ANNOTATORS[st.session_state["annotators"][i]].annotate(
        #         _image.copy(), detections=detections
        #     )
        #     detection_sections[i].image(annotated_frame, channels="BGR", use_column_width=True)

        # -------- 3) Tracking Visualization (Flow) --------
        # (a) On original image
        annotated_flow = SUPERVISION_ANNOTATORS["Dot"].annotate(_image.copy(), detections=detections)
        annotated_flow = SUPERVISION_ANNOTATORS["Trace"].annotate(annotated_flow, detections=detections)
        flow_section_1.image(annotated_flow, channels="BGR", use_container_width=True)

        # (b) On dark overlay
        overlay = _image.copy()
        output  = _image.copy()
        alpha   = 0.9
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], overlay.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
        annotated_flow_dark = SUPERVISION_ANNOTATORS["Dot"].annotate(output, detections=detections)
        annotated_flow_dark = SUPERVISION_ANNOTATORS["Trace"].annotate(annotated_flow_dark, detections=detections)
        flow_section_2.image(annotated_flow_dark, channels="BGR", use_container_width=True)

        # -------- 4) Object(s) Counting / Flow Estimation --------
        label_annotator = sv.LabelAnnotator(
            text_scale=0.5, text_thickness=1, 
            text_padding=5, text_position=sv.Position.TOP_CENTER
        )
        _labels = [f"{id_cls_map[cls_id]}" for cls_id in detections.class_id]
        annotated_count = label_annotator.annotate(_image.copy(), detections=detections, labels=_labels)
        count_section_1.image(annotated_count, channels="BGR", use_container_width=True)
        sec_E_1.image(annotated_count, channels="BGR", use_container_width=True)

        # (a) Line Zone Counting
        annotated_line = _image.copy()
        for idx, (line_zone, line_annotator) in enumerate(zip(line_zones, line_annotators)):
            trigger = line_zone.trigger(detections=detections)
            annotated_line = line_annotator.annotate(annotated_line, line_counter=line_zone)

            # Update distribution maps if line is triggered
            for isIn, isOut, cls_id in zip(trigger[0], trigger[1], detections.class_id):
                if isIn or isOut:
                    v_class = id_cls_map[cls_id]
                    vehicle_distribution_map[v_class] = vehicle_distribution_map.get(v_class, 0) + 1
                    lane_wise_map = lane_wise_vehicle_distribution_maps[idx]
                    lane_wise_map[v_class] = lane_wise_map.get(v_class, 0) + 1

            if image_index % FRAME_RATE == 0:
                in_out_count = line_zone.in_count + line_zone.out_count
                curr_sec     = image_index // FRAME_RATE
                prev_sec     = curr_sec - 1
                lane_map     = lane_wise_vehicle_in_scene_maps[idx]
                if prev_sec in lane_map:
                    lane_map[curr_sec] = in_out_count - lane_map[prev_sec]
                else:
                    lane_map[curr_sec] = in_out_count

        count_section_2.image(annotated_line, channels="BGR", use_container_width=True)

        # Update "vehicles in scene" count once per second
        if image_index % FRAME_RATE == 0:
            vehicle_in_scene_map[image_index // FRAME_RATE] = len(detections.class_id)

        # -------- 5) Density Analysis (Heatmap) --------
        annotated_density = heatmapAnnotator.annotate(_image.copy(), detections=detections)
        sec_D_1.image(annotated_density, channels="BGR", use_container_width=True)

        trck_ids = [tid for tid in detections.tracker_id]
        overlay_heat, heatmap, track_history, last_positions = create_heatmap(
            results, trck_ids, track_history, last_positions, _image.copy(), heatmap
        )
        sec_D_2.image(overlay_heat, channels="BGR", use_container_width=True)

        # -------- 6) Speed Analysis --------
        points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        points = view_transformer.transform_points(points=points).astype(int)
        for tid, [_, y] in zip(detections.tracker_id, points):
            coordinates_for_speed[tid].append(y)

        labels      = []
        total_speed = 0
        total_count = 0

        for tid, cls_id in zip(detections.tracker_id, detections.class_id):
            coords = coordinates_for_speed[tid]
            if len(coords) < FRAME_RATE / 2:
                labels.append("Analysing...")
            else:
                coordinate_start = coords[-1]
                coordinate_end   = coords[0]
                distance         = abs(coordinate_start - coordinate_end)
                t_time           = len(coords) / FRAME_RATE
                speed_kmh        = distance / t_time * 3.6
                labels.append(f"{int(speed_kmh)} km/h")

                cls_name = id_cls_map[cls_id]
                if cls_name not in vehicle_speed_class_map:
                    vehicle_speed_class_map[cls_name] = [speed_kmh, 1]
                else:
                    vehicle_speed_class_map[cls_name][0] += speed_kmh
                    vehicle_speed_class_map[cls_name][1] += 1

                total_speed += speed_kmh
                total_count += 1

        # Update speed time map once per second
        if image_index % FRAME_RATE == 0:
            current_sec = image_index // FRAME_RATE
            if total_count > 0:
                vehicle_speed_time_map[current_sec] = total_speed / total_count
            else:
                vehicle_speed_time_map[current_sec] = 0

        annotated_speed = bounding_box_annotator.annotate(_image.copy(), detections=detections)
        annotated_speed = label_annotator.annotate(annotated_speed, detections=detections, labels=labels)
        sec_E_2.image(annotated_speed, channels="BGR", use_container_width=True)

        # -------- 7) Update Dashboard Visualizations Periodically --------
        # Update the heavy Plotly charts once per second (or every N frames)
        if image_index % FRAME_RATE == 0:
            # (a) Object(s) distribution total
            types_list = list(vehicle_distribution_map.keys())
            count_list = list(vehicle_distribution_map.values())
            if len(types_list) > 0:
                df_dist = pd.DataFrame(zip(types_list, count_list), columns=["Type", "Count"])
                fig_dist = px.pie(df_dist, values='Count', names='Type', title='Object(s) Distribution', hole=0.3)
                sec_dash_A_1.plotly_chart(fig_dist, use_container_width=True, key=f"text_dist_{image_index}")

            # (b) Object(s) distribution by lanes
            types_list_combined = []
            count_list_combined = []
            lane_list           = []
            for i in range(len(lane_wise_vehicle_distribution_maps)):
                lane_dict = lane_wise_vehicle_distribution_maps[i]
                for k, v in lane_dict.items():
                    types_list_combined.append(k)
                    count_list_combined.append(v)
                    lane_list.append(f"Lane {i+1}")
            if types_list_combined:
                df_lane = pd.DataFrame(zip(types_list_combined, count_list_combined, lane_list), 
                                       columns=["Type", "Count", "Lane"])
                fig_lane = px.histogram(
                    df_lane, x='Type', y='Count', color='Lane',
                    title='Object(s) Distribution by Lanes', barmode='group'
                )
                sec_dash_A_2.plotly_chart(fig_lane, use_container_width=True, key=f"text_lane_{image_index}")

            # (c) Object(s) in scene (total)
            time_list  = list(vehicle_in_scene_map.keys())
            count_list = list(vehicle_in_scene_map.values())
            if time_list:
                df_scene = pd.DataFrame(zip(time_list, count_list), columns=["Time", "Count"])
                fig_scene = px.line(
                    df_scene, x='Time', y='Count', 
                    title='Object(s) In Scene', markers=True
                )
                sec_dash_B_1.plotly_chart(fig_scene, use_container_width=True, key=f"text_scene_{image_index}")

            # (d) Object(s) in scene by lanes
            time_list_combined = []
            count_list_combined = []
            lane_list_times = []
            for i in range(len(lane_wise_vehicle_in_scene_maps)):
                lane_time_map = lane_wise_vehicle_in_scene_maps[i]
                for t, c in lane_time_map.items():
                    time_list_combined.append(t)
                    count_list_combined.append(c)
                    lane_list_times.append(f"Lane {i+1}")
            if time_list_combined:
                df_lane_time = pd.DataFrame(
                    zip(time_list_combined, count_list_combined, lane_list_times),
                    columns=["Time", "Count", "Lane"]
                )
                fig_lane_time = px.funnel(
                    df_lane_time, x='Time', y='Count', color='Lane',
                    title='Object(s) In Scene by Lanes'
                )
                sec_dash_B_2.plotly_chart(fig_lane_time, use_container_width=True, key=f"text_lane_time_{image_index}")

            # (e) Object(s) speed class wise
            if vehicle_speed_class_map:
                cls_names  = list(vehicle_speed_class_map.keys())
                avg_speeds = [
                    vehicle_speed_class_map[c][0] / vehicle_speed_class_map[c][1]
                    for c in cls_names
                ]
                df_speed_cls = pd.DataFrame(zip(cls_names, avg_speeds), columns=["Type", "Avg. Speed"])
                fig_speed_cls = px.bar_polar(
                    df_speed_cls, r='Avg. Speed', theta='Type',
                    title='Object(s) Speed Analysis', labels={'Type': 'Type', 'Avg. Speed': 'Speed (km/h)'},
                    color='Type'
                )
                sec_dash_C_1.plotly_chart(fig_speed_cls, use_container_width=True, key=f"text_speed_cls_{image_index}")

            # (f) Object(s) speed time wise
            time_list_spd  = list(vehicle_speed_time_map.keys())
            speed_list_spd = list(vehicle_speed_time_map.values())
            if time_list_spd:
                df_spd_time = pd.DataFrame(zip(time_list_spd, speed_list_spd), columns=["Time", "Avg. Speed"])
                fig_spd_time = px.area(
                    df_spd_time, x='Time', y='Avg. Speed', 
                    title='Object(s) Speed Analysis',
                    labels={'Time': 'Time (s)', 'Avg. Speed': 'Avg. Speed (km/h)'}
                )
                sec_dash_C_2.plotly_chart(fig_spd_time, use_container_width=True, key=f"text_speed_time_{image_index}")

        # Compute approximate FPS (optional)
        fps_counter += 1
        if time.time() - t0 >= 1.0:  # once a second
            message.info(f"Processing FPS: {fps_counter}")
            fps_counter = 0
            t0 = time.time()

    # --------------- CLEANUP ---------------
    stop_event.set()
    grabber_thread.join()
    message.info("Application Stopped.")

elif stop_app:
    st.warning("Application was stopped. Click 'Run Application' to start again.")
