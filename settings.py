import streamlit as st
from parameters import *
import cv2
from utils import resize_frame_to_360p

st.set_page_config(page_title="🔧 Dashboard Settings", layout="wide")

# Custom CSS for this page
st.markdown("""
<style>
    .settings-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }

    .settings-section {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .feature-card {
        background: linear-gradient(145deg, #2d3748 0%, #4a5568 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .metric-container {
        display: flex;
        justify-content: space-around;
        margin: 1rem 0;
    }

    .metric-box {
        text-align: center;
        padding: 1rem;
        background: rgba(102, 126, 234, 0.1);
        border-radius: 10px;
        border: 1px solid rgba(102, 126, 234, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Page header
st.markdown("""
<div class="settings-header">
    <h1>🔧 Dashboard Configuration</h1>
    <p>Configure your AI-powered traffic monitoring system</p>
</div>
""", unsafe_allow_html=True)

# System status
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🎥 Camera Status", "Connected", "✅ Online")
with col2:
    st.metric("🧠 AI Models", "Loaded", "⚡ Ready")
with col3:
    st.metric("📊 Analytics", "Active", "🔄 Processing")

# camera = cv2.VideoCapture(0)
try:
    camera = cv2.VideoCapture("rtsp://arjun.badola:AB%23ai2025@10.0.102.54:554/")
    if not camera.isOpened():
        st.error("Failed to connect to the video stream. Please check the camera connection.")
        camera = None
except Exception as e:
    st.error(f"Error initializing camera: {str(e)}")
    camera = None

def capture_frame():
    if camera is None:
        st.error("Camera not initialized.")
        return None

    try:
        ret, frame = camera.read()
        if ret:
            # Convert the frame from BGR to RGB for displaying in Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        else:
            st.error("Failed to capture image from the webcam.")
            return None
    except Exception as e:
        st.error(f"Error capturing frame: {str(e)}")
        return None

if "frame0" not in st.session_state:
    captured_image = None
    for i in range(50):
        captured_image = capture_frame()
        if captured_image is not None:
            captured_image = resize_frame_to_360p(captured_image)
            break

    if captured_image is not None:
        st.session_state["frame0"] = cv2.cvtColor(captured_image, cv2.COLOR_RGB2BGR)
    else:
        st.error("Failed to capture initial frame. Using default frame.")
        # Create a default black frame
        import numpy as np
        st.session_state["frame0"] = np.zeros((360, 640, 3), dtype=np.uint8)

# check if the video file is uploaded
if st.session_state["frame0"] is not None:

    # Model Settings Section
    st.markdown('<div class="settings-section">', unsafe_allow_html=True)
    with st.expander("🤖 AI Model Configuration", expanded=True):
        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Detection Parameters</h3>
            <p>Fine-tune your AI model's detection sensitivity and performance</p>
        </div>
        """, unsafe_allow_html=True)

        col_0 = st.columns(2)
        with col_0[0]:
            st.session_state["confidence"] = st.slider(
                "🎯 Confidence Threshold",
                0.0, 1.0, 0.3, 0.01,
                help="Higher values = fewer but more accurate detections"
            )
        with col_0[1]:
            st.session_state["iou"] = st.slider(
                "🔗 IoU Threshold",
                0.0, 1.0, 0.5, 0.01,
                help="Controls overlap tolerance between detections"
            )

        st.markdown("### 🧠 Model Selection")
        col_A = st.columns(3)
        with col_A[0]:
            selected_model_set = st.selectbox(
                "📊 Model Set",
                list(MODEL_SETS.keys()),
                help="Choose the AI model optimized for your camera type"
            )
        with col_A[1]:
            st.session_state["model_map"] = MODEL_SETS[selected_model_set][0]
            st.session_state["detection_mode"] = st.selectbox(
                "⚡ Performance Mode",
                list(st.session_state["model_map"].keys()),
                help="Balance between speed and accuracy"
            )
        with col_A[2]:
            # Enhanced device selection with auto-detection
            import torch
            available_devices = ["CPU"]
            if torch.cuda.is_available():
                available_devices.insert(0, "GPU")
                default_device = "GPU"
            else:
                default_device = "CPU"

            st.session_state["device"] = st.selectbox(
                "💻 Processing Device",
                available_devices,
                index=available_devices.index(default_device),
                help="GPU recommended for better performance"
            )

            # Device status indicator
            if st.session_state["device"] == "GPU" and torch.cuda.is_available():
                st.success(f"🚀 GPU Ready: {torch.cuda.get_device_name()}")
            elif st.session_state["device"] == "GPU" and not torch.cuda.is_available():
                st.warning("⚠️ GPU selected but not available, will fallback to CPU")
            else:
                st.info("💻 Using CPU processing")
    st.markdown('</div>', unsafe_allow_html=True)

    # Detector Settings Section
    st.markdown('<div class="settings-section">', unsafe_allow_html=True)
    with st.expander("🎨 Detection Visualization", expanded=True):
        st.markdown("""
        <div class="feature-card">
            <h3>🎨 Visual Annotations</h3>
            <p>Customize how detections are displayed on your video feed</p>
        </div>
        """, unsafe_allow_html=True)

        st.session_state["annotators"] = st.multiselect(
            "🖼️ Annotation Styles",
            ["Boxes", "Corners", "Color", "Circle", "Ellipse", "Percentage Bar"],
            ["Color", "Corners"],
            help="Choose how to highlight detected objects"
        )

        st.markdown("""
        <div class="feature-card">
            <h3>🚗 Object Classes</h3>
            <p>Select which types of vehicles and objects to detect</p>
        </div>
        """, unsafe_allow_html=True)

        st.session_state["class_map"] = MODEL_SETS[selected_model_set][1]
        _classes = list(st.session_state["class_map"].keys())

        # Create columns for better class selection layout
        col1, col2 = st.columns(2)
        with col1:
            st.session_state["selected_classes"] = st.multiselect(
                "🚦 Vehicle Types to Detect",
                _classes,
                _classes,
                help="Select specific vehicle types for detection"
            )
        with col2:
            # Show selected classes count
            st.metric("Selected Classes", len(st.session_state["selected_classes"]), f"of {len(_classes)} total")

            # Quick selection buttons
            if st.button("🚗 Select All Vehicles"):
                st.session_state["selected_classes"] = _classes
                st.rerun()
            if st.button("🚛 Heavy Vehicles Only"):
                heavy_vehicles = [cls for cls in _classes if any(keyword in cls.lower() for keyword in ['truck', 'bus', 'van'])]
                st.session_state["selected_classes"] = heavy_vehicles
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # Flow Estimation Settings
    st.markdown('<div class="settings-section">', unsafe_allow_html=True)
    with st.expander("📊 Traffic Flow Analysis", expanded=True):
        st.markdown("""
        <div class="feature-card">
            <h3>📈 Counting Lines Configuration</h3>
            <p>Set up virtual lines to count vehicles crossing specific areas</p>
        </div>
        """, unsafe_allow_html=True)

        frame0 = st.session_state["frame0"].copy()
        line_params = []

        col_B = st.columns(2)

        with col_B[0]:
            st.markdown("### ⚙️ Line Configuration")
            num_lines = st.number_input(
                "🔢 Number of Detection Lines",
                1, 3, 1, 1,
                help="More lines = more detailed traffic analysis"
            )

            line_info = []
            im = frame0.copy()
            im_width = im.shape[1]
            im_height = im.shape[0]

            for i in range(num_lines):
                st.markdown(f"#### 📏 Line {i+1} Coordinates")
                line_cols = st.columns(4)
                line_info.append(line_cols)

            for i in range(num_lines):
                with st.container():
                    x1 = line_info[i][0].slider(
                        "Start X", 0, im_width - int(0.1 * im_width), 0, 1, key=f"x1_{i}"
                    )
                    y1 = line_info[i][1].slider(
                        "Start Y", 0, im_height - int(0.1 * im_height), 100, 1, key=f"y1_{i}"
                    )
                    x2 = line_info[i][2].slider(
                        "End X", int(0.1 * im_width), im_width, im_width, 1, key=f"x2_{i}"
                    )
                    y2 = line_info[i][3].slider(
                        "End Y", int(0.1 * im_height), im_height, im_height//2, 1, key=f"y2_{i}"
                    )
                    line_params.append([x1, y1, x2, y2])

        with col_B[1]:
            st.markdown("### 🎥 Live Preview")
            im = frame0.copy()
            colors = [(161, 255, 170), (255, 161, 170), (170, 161, 255)]

            for idx, line in enumerate(line_params):
                x1, y1, x2, y2 = line
                color = colors[idx % len(colors)]
                cv2.line(im, (x1, y1), (x2, y2), color, 3)
                # Add line labels
                mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.putText(im, f"Line {idx+1}", (mid_x-20, mid_y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            st.image(im, channels="BGR", use_container_width=True, caption="Detection lines overlay")

            # Line statistics
            if line_params:
                st.markdown("#### 📊 Line Statistics")
                for idx, line in enumerate(line_params):
                    x1, y1, x2, y2 = line
                    length = ((x2-x1)**2 + (y2-y1)**2)**0.5
                    st.metric(f"Line {idx+1} Length", f"{length:.0f} pixels")

        st.session_state["line_params"] = line_params
    st.markdown('</div>', unsafe_allow_html=True)

    #region Speed Estimation Settings
    with st.expander("Speed Estimation Settings", expanded=True):
        st.info("Select the number of detection regions and configure the regions to estimate the speed of the objects.")

        frame0 = st.session_state["frame0"].copy()
        zone_params = []

        col_C = st.columns(2)
        img_for_zone = frame0.copy()
        # add black padding to the image with width and height of 10% of the image size
        height_buffer = int(0.4 * img_for_zone.shape[0])
        width_buffer = int(0.4 * img_for_zone.shape[1])
        img_for_zone = cv2.copyMakeBorder(img_for_zone, height_buffer, height_buffer, width_buffer, width_buffer, cv2.BORDER_CONSTANT, value=[255, 255, 255])

        with col_C[0]:
            # num_zones = st.number_input("Number of detection Lines", 1, 3, 1, 1, help="Select the number of zones to estimate the speed of the objects.")
            zone_info = []
            im = img_for_zone.copy()

            im_width = im.shape[1]
            im_height = im.shape[0]
            for i in range(1):
                zone_info.append(st.columns(4))
                zone_info.append(st.columns(2))
            for i in range(1):
                # x1 = zone_info[i][0].slider("X Top Left", 0, im_width - int(0.1 * im_width), width_buffer, 1, key=f"x11_{i}")
                # y1 = zone_info[i][1].slider("Y Top Left", 0, im_height - int(0.1 * im_height), height_buffer, 1, key=f"y11_{i}")
                # x2 = zone_info[i][2].slider("X Top Right", int(0.1 * im_width), im_width, im_width-width_buffer, 1, key=f"x12_{i}")
                # y2 = zone_info[i][3].slider("Y Top Right", int(0.1 * im_height), im_height, height_buffer, 1, key=f"y12_{i}")
                # x3 = zone_info[i][0].slider("X Bottom Left", 0, im_width - int(0.1 * im_width), width_buffer, 1, key=f"x21_{i}")
                # y3 = zone_info[i][1].slider("Y Bottom Left", 0, im_height - int(0.1 * im_height), im_height-height_buffer, 1, key=f"y21_{i}")
                # x4 = zone_info[i][2].slider("X Bottom Right", int(0.1 * im_width), im_width, im_width-width_buffer, 1, key=f"x22_{i}")
                # y4 = zone_info[i][3].slider("Y Bottom Right", int(0.1 * im_height), im_height, im_height-height_buffer, 1, key=f"y22_{i}")
                # bredth = zone_info[i+1][0].slider("Bredth of Road in Meters", 1, 200, 20, 1, key=f"bredth_{i}")
                # length = zone_info[i+1][1].slider("Length of Road in Meters", 1, 500, 100, 1, key=f"length_{i}")
                x1 = zone_info[i][0].slider("X Top Left", 0, im_width - int(0.1 * im_width), 600, 1, key=f"x11_{i}")
                y1 = zone_info[i][1].slider("Y Top Left", 0, im_height - int(0.1 * im_height), 227, 1, key=f"y11_{i}")
                x2 = zone_info[i][2].slider("X Top Right", int(0.1 * im_width), im_width, 772, 1, key=f"x12_{i}")
                y2 = zone_info[i][3].slider("Y Top Right", int(0.1 * im_height), im_height, 243, 1, key=f"y12_{i}")
                x3 = zone_info[i][0].slider("X Bottom Left", 0, im_width - int(0.1 * im_width), 20, 1, key=f"x21_{i}")
                y3 = zone_info[i][1].slider("Y Bottom Left", 0, im_height - int(0.1 * im_height), 362, 1, key=f"y21_{i}")
                x4 = zone_info[i][2].slider("X Bottom Right", int(0.1 * im_width), im_width, 813, 1, key=f"x22_{i}")
                y4 = zone_info[i][3].slider("Y Bottom Right", int(0.1 * im_height), im_height, 555, 1, key=f"y22_{i}")
                bredth = zone_info[i+1][0].slider("Bredth of Road in Meters", 1, 200, 20, 1, key=f"bredth_{i}")
                length = zone_info[i+1][1].slider("Length of Road in Meters", 1, 500, 20, 1, key=f"length_{i}")
                zone_params.append([x1, y1, x2, y2, x3, y3, x4, y4, bredth, length])
        
        with col_C[1]:
            im = img_for_zone.copy()
            _colors = [(108, 66, 245), (245, 121, 69), (142, 245, 51)]
            # draw the zones on the image
            for zone_idx, zone in enumerate(zone_params):
                x1, y1, x2, y2, x3, y3, x4, y4 = zone[:8]
                cv2.line(im, (x1, y1), (x2, y2), _colors[zone_idx%len(_colors)], 3)
                cv2.line(im, (x2, y2), (x4, y4), _colors[zone_idx%len(_colors)], 3)
                cv2.line(im, (x4, y4), (x3, y3), _colors[zone_idx%len(_colors)], 3)
                cv2.line(im, (x3, y3), (x1, y1), _colors[zone_idx%len(_colors)], 3)                
            st.image(im, channels="BGR", use_container_width=True)

        st.session_state["zone_params"] = zone_params
        st.session_state["speed_width_buffer"] = width_buffer
        st.session_state["speed_height_buffer"] = height_buffer
    #endregion

    # #region Dashboard Settings
    # st.info("Dashboard Settings")
    # st.info("Select the components to display on the dashboard.")   
    # col_C = st.columns(4)
    # with col_C[0]:
    #     st.session_state["show_detection"] = st.checkbox("Show Detection", value=True)
    # with col_C[1]:
    #     st.session_state["show_tracking"] = st.checkbox("Show Tracking", value=True)
    # with col_C[2]:
    #     st.session_state["show_counting"] = st.checkbox("Show Counting", value=True)
    # with col_C[3]:
    #     st.session_state["show_density"] = st.checkbox("Show Density", value=True)
    # st.write("---")
    # #endregion

    # Action Section
    st.markdown('<div class="settings-section">', unsafe_allow_html=True)
    st.markdown("""
    <div class="feature-card">
        <h3>🚀 Ready to Start Analysis?</h3>
        <p>All configurations are set. Launch the real-time traffic analysis dashboard!</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        run = st.button(
            "🚀 Launch Analysis Dashboard",
            type="primary",
            use_container_width=True,
            help="Start real-time traffic monitoring and analysis"
        )
    st.markdown('</div>', unsafe_allow_html=True)

    if run:
        st.success("🎯 Launching Analysis Dashboard...")
        st.balloons()
        # switch to the analysis page
        st.switch_page("analysis.py")
else:
    # if the video file is not uploaded
    st.error("📷 Camera initialization required. Please check camera connection.")