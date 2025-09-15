import streamlit as st
from parameters import *
from ultralytics import YOLO
import cv2
import supervision as sv
import plotly.express as px
import pandas as pd
from utils import (
    resize_frame_to_360p, get_optimal_device,
    optimize_model_for_device, get_inference_settings
)

st.set_page_config(page_title="Accident Monitoring", layout="wide")

st.title("Accident Monitoring")    


with st.expander("Settings", expanded=True):
    st.info("Select the model set, mode, device, confidence threshold, and IoU threshold.")
    col_0 = st.columns(2)
    with col_0[0]:
        # conficence threshold    
        confidence_threshold = st.slider("Set the Confidence Threshold", 0.0, 1.0, 0.5, 0.01, help="Setting the confidence threshold determines the minimum probability required for a bounding box to be considered a valid detection, filtering out less certain predictions.")
    with col_0[1]:
        iou_threshold = st.slider("Set the IoU Threshold", 0.0, 1.0, 0.7, 0.01, help="Setting the IoU threshold determines the minimum overlap required between two bounding boxes to be considered the same object.")

    # st.info("Select the annotators to display the detection results on the dashboard and the classes to detect in the video.")
    # selected_annotators = st.multiselect("Configure Detection Dashboard", ["Boxes", "", "Corners", "Color", "Circle", "Ellipse", "Percentage Bar"], ["Color", "Corners"], help="Select the annotators to display the detection results on the dashboard.")

    # _classes = list(MODEL_SET_ACCIDENT_CLS_MAP.keys())
    # selected_classes = st.multiselect("Classes to Detect", _classes, _classes, help="Select the classes to detect in the video.")

#endregion

run = st.button("Run Application", type="primary", use_container_width=True)
message = st.empty()

#region Dashboard setup
with st.expander("Dashboard", expanded=True):
    st.info("This section displays the analysis results on the video frames.")
    section_dashboard_A = st.columns(1)   
    with section_dashboard_A[0]:
        sec_dash_A_1 = st.empty()
#endregion

#region UI setup for the page
with st.expander("Accident Detection", expanded=True):
    st.info("This section displays the detection results on the video frames.")
    num_detection_columns = 2
    section_A = st.columns(num_detection_columns)
    detection_sections = []
    for i in range(num_detection_columns):
        detection_sections.append(section_A[i].empty())
#endregion

if run:
    # Intelligent device selection
    selected_device = st.session_state.get("device", "CPU")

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
    model = YOLO(MODEL_SET_ACCIDENT["Small"])
    model = optimize_model_for_device(model, device)

    # Get inference settings
    inference_settings = get_inference_settings(device)

    classID = []
    for cls in MODEL_SET_ACCIDENT_CLS_MAP.keys():
        classID.append(MODEL_SET_ACCIDENT_CLS_MAP[cls])   
    id_cls_map = {v: k for k, v in MODEL_SET_ACCIDENT_CLS_MAP.items()}

    vehicle_distribution_map_time = {}

    tracker = sv.ByteTrack()
    tracker.reset()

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
        
        #region dashboard update for each frame

        # vehicle distribution map time
        time_list = list(vehicle_distribution_map_time.keys())
        accdent_types = list(MODEL_SET_ONLY_ACCIDENT_CLS_MAP.keys())
        accident_instances = []
        for accident_type in accdent_types:
            instances = []
            for time in time_list:
                if accident_type in vehicle_distribution_map_time[time]:
                    instances.append(vehicle_distribution_map_time[time][accident_type])
                else:
                    instances.append(0)
            accident_instances.append(instances)
        data = {
            'Time': time_list
        }
        for i, accident_type in enumerate(accdent_types):
            data[accident_type] = accident_instances[i]
        df = pd.DataFrame(data)
        # Melt the DataFrame for easier plotting
        df_melted = df.melt(id_vars=['Time'], var_name='Accident Type', value_name='Instances')
        fig = px.bar(df_melted, x='Time', y='Instances', color='Accident Type', barmode='group',
                        labels={'Instances': 'Number of Instances', 'Time': 'Time'},
                        title='Accident Instances Over Time')
        sec_dash_A_1.plotly_chart(fig, use_container_width=True, key=f"accident_chart_{image_index}")
    
        #endregion

        # perform detection with optimized settings
        _image = image.copy()
        results = model.track(
            _image,
            conf=confidence_threshold,
            iou=iou_threshold,
            device=device,
            classes=classID,
            max_det=inference_settings["max_det"],
            half=inference_settings["half"],
            agnostic_nms=inference_settings["agnostic_nms"]
        )

        # get the detections
        detections = sv.Detections.from_ultralytics(results[0])
        # update the tracker
        detections = tracker.update_with_detections(detections)

        #region show the detections
        label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1, text_padding=5, text_position=sv.Position.TOP_CENTER)
        _labels = [f"{id_cls_map[cls].upper()}" for cls in detections.class_id]
        annotated_frame = label_annotator.annotate(_image.copy(), detections=detections, labels=_labels)
        detection_sections[0].image(annotated_frame, channels="BGR", use_container_width=True)

        annotated_frame = SUPERVISION_ANNOTATORS["Color"].annotate(_image.copy(), detections=detections)
        detection_sections[1].image(annotated_frame, channels="BGR", use_container_width=True)
        #endregion

        # update the vehicle distribution map
        if image_index % FRAME_RATE == 0:
            instances = {}
            for class_id in detections.class_id:
                class_name = id_cls_map[class_id]
                if class_name not in instances:
                    instances[class_name] = 1
                else:
                    instances[class_name] += 1
            vehicle_distribution_map_time[image_index // FRAME_RATE] = instances

    # release the video capture
    capture.release()
