from PIL import Image
import numpy as np
import cv2
import os
import torch
import logging

def get_optimal_device(preferred_device="auto"):
    """
    Intelligently select the best available device for processing.

    Args:
        preferred_device (str): "auto", "cpu", "gpu", or "cuda"

    Returns:
        tuple: (device_string, device_info)
    """
    device_info = {
        "type": "cpu",
        "name": "CPU",
        "memory": "System RAM",
        "available": True
    }

    try:
        if preferred_device.lower() in ["auto", "gpu", "cuda"]:
            if torch.cuda.is_available():
                device_info.update({
                    "type": "cuda",
                    "name": f"GPU: {torch.cuda.get_device_name()}",
                    "memory": f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB",
                    "available": True
                })
                return "cuda", device_info
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device_info.update({
                    "type": "mps",
                    "name": "Apple Silicon GPU",
                    "memory": "Unified Memory",
                    "available": True
                })
                return "mps", device_info

        # Fallback to CPU
        return "cpu", device_info

    except Exception as e:
        logging.warning(f"Device detection error: {e}")
        return "cpu", device_info

def optimize_model_for_device(model, device):
    """
    Optimize model settings based on the target device.

    Args:
        model: The model to optimize
        device (str): Target device ("cpu", "cuda", "mps")

    Returns:
        model: Optimized model
    """
    try:
        model = model.to(device)

        if device == "cuda":
            # Enable CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            # Use half precision if supported
            if hasattr(model, 'half'):
                try:
                    model = model.half()
                except:
                    pass  # Fallback to full precision
        elif device == "cpu":
            # CPU optimizations
            torch.set_num_threads(min(4, torch.get_num_threads()))

        return model
    except Exception as e:
        logging.warning(f"Model optimization error: {e}")
        return model

def get_inference_settings(device):
    """
    Get optimal inference settings based on device capabilities.

    Args:
        device (str): Target device

    Returns:
        dict: Inference settings
    """
    if device == "cuda":
        return {
            "batch_size": 8,
            "max_det": 1000,
            "half": True,
            "augment": False,
            "agnostic_nms": True
        }
    elif device == "mps":
        return {
            "batch_size": 4,
            "max_det": 500,
            "half": False,
            "augment": False,
            "agnostic_nms": True
        }
    else:  # CPU
        return {
            "batch_size": 1,
            "max_det": 300,
            "half": False,
            "augment": False,
            "agnostic_nms": False
        }

def clear_gpu_memory():
    """Clear GPU memory cache to prevent memory issues."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception as e:
        logging.warning(f"GPU memory clear error: {e}")

def get_memory_usage():
    """Get current memory usage information."""
    memory_info = {"cpu_percent": 0, "gpu_percent": 0, "gpu_memory": "N/A"}

    try:
        import psutil
        memory_info["cpu_percent"] = psutil.virtual_memory().percent
    except ImportError:
        pass

    try:
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            gpu_allocated = torch.cuda.memory_allocated(0)
            memory_info["gpu_percent"] = (gpu_allocated / gpu_memory) * 100
            memory_info["gpu_memory"] = f"{gpu_allocated / 1e9:.1f}GB / {gpu_memory / 1e9:.1f}GB"
    except Exception:
        pass

    return memory_info

def load_model_with_fallback(model_path, model_type="yolo", device="auto"):
    """
    Load model with intelligent fallback and error handling.

    Args:
        model_path (str): Path to the model file
        model_type (str): Type of model ("yolo", "detr", "world")
        device (str): Target device

    Returns:
        model: Loaded model or None if failed
    """
    try:
        # Clear memory before loading
        clear_gpu_memory()

        # Import required modules
        from ultralytics import YOLO, RTDETR
        try:
            from ultralytics import YOLOWorld
        except ImportError:
            YOLOWorld = None

        # Load model based on type
        if model_type == "detr":
            model = RTDETR(model_path)
        elif model_type == "world" and YOLOWorld is not None:
            model = YOLOWorld(model_path)
        else:
            model = YOLO(model_path)

        # Optimize for device
        device_str, _ = get_optimal_device(device)
        model = optimize_model_for_device(model, device_str)

        logging.info(f"Successfully loaded {model_type} model on {device_str}")
        return model

    except Exception as e:
        logging.error(f"Error loading model {model_path}: {e}")

        # Fallback to basic YOLO model
        try:
            from ultralytics import YOLO
            fallback_model = YOLO("yolov8n.pt")  # Lightweight fallback
            device_str, _ = get_optimal_device("cpu")  # Force CPU for fallback
            fallback_model = optimize_model_for_device(fallback_model, device_str)
            logging.warning("Using fallback YOLOv8n model on CPU")
            return fallback_model
        except Exception as fallback_error:
            logging.error(f"Fallback model loading failed: {fallback_error}")
            return None

def monitor_inference_performance(func):
    """Decorator to monitor inference performance and memory usage."""
    def wrapper(*args, **kwargs):
        import time
        start_time = time.time()

        try:
            result = func(*args, **kwargs)
            end_time = time.time()

            # Log performance metrics
            inference_time = end_time - start_time
            if inference_time > 1.0:  # Only log slow inferences
                memory_info = get_memory_usage()
                logging.info(f"Inference time: {inference_time:.3f}s, GPU memory: {memory_info['gpu_memory']}")

            return result
        except Exception as e:
            logging.error(f"Inference error: {e}")
            raise

    return wrapper

class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        source = source.astype(np.float32)
        target = target.astype(np.float32)
        self.m = cv2.getPerspectiveTransform(source, target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points

        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(reshaped_points, self.m)
        return transformed_points.reshape(-1, 2)

def video2images(video_path, image_path, size, resize=False):
    cap = cv2.VideoCapture(video_path)
    i = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if resize:
            frame = cv2.resize(frame, size)
        cv2.imwrite(image_path + str(i).zfill(10) + '.jpg', frame)
        i += 1
    cap.release()

def images2video(image_path, video_path):
    images = [img for img in os.listdir(image_path)]
    images.sort()
    frame = cv2.imread(os.path.join(image_path, images[0]))
    height, width, _ = frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')
    out = cv2.VideoWriter(video_path, fourcc, frameSize=(width, height), fps=30)
    for image in images:
        frame = cv2.imread(os.path.join(image_path, image))
        out.write(frame)
    out.release()

def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def create_heatmap(results, track_ids, track_history, last_positions, frame, heatmap):
    boxes = results[0].boxes.xywh.cpu()

    for box, track_id in zip(boxes, track_ids):
        x_center, y_center, width, height = box
        current_position = (float(x_center), float(y_center))

        top_left_x = int(x_center - width / 2)
        top_left_y = int(y_center - height / 2)
        bottom_right_x = int(x_center + width / 2)
        bottom_right_y = int(y_center + height / 2)

        top_left_x = max(0, top_left_x)
        top_left_y = max(0, top_left_y)
        bottom_right_x = min(heatmap.shape[1], bottom_right_x)
        bottom_right_y = min(heatmap.shape[0], bottom_right_y)

        track = track_history[track_id]
        track.append(current_position)
        if len(track) > 1200:
            track.pop(0)

        last_position = last_positions.get(track_id)
        if last_position and calculate_distance(last_position, current_position) > 5:
            heatmap[top_left_y:bottom_right_y, top_left_x:bottom_right_x] += 1

        last_positions[track_id] = current_position

    heatmap_blurred = cv2.GaussianBlur(heatmap, (15, 15), 0)

    heatmap_norm = cv2.normalize(heatmap_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    alpha = 0.7
    if frame.shape != heatmap_color.shape:
        heatmap_color = cv2.resize(heatmap_color, (frame.shape[1], frame.shape[0]))
    overlay = cv2.addWeighted(frame, 1 - alpha, heatmap_color, alpha, 0)

    return overlay, heatmap, track_history, last_positions
       
def resize_frame_to_360p(frame):
    # Convert the OpenCV frame (BGR) to a PIL image (RGB)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    # image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize the image to 360p while maintaining aspect ratio
    image.thumbnail((640, 360))
    # image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    # Convert the PIL image back to OpenCV format (BGR)

    resized_frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # return image
    return resized_frame

