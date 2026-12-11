
import streamlit as st
import cv2
import tempfile
import os
from collections import Counter
from ultralytics import YOLO

st.set_page_config(
    page_title="Vehicle Detection & Tracking",
    layout="wide"
)

st.title(" Vehicle Detection & Tracking")
st.caption("Powered by YOLO11 and ByteTrack")

st.markdown("""
Detect and track vehicles in uploaded videos.
View tracking IDs, vehicle statistics and download processed footage.
""")

# Vehicle classes in the COCO dataset
VEHICLE_CLASSES = {
    "Car": 2,
    "Motorcycle": 3,
    "Bus": 5,
    "Truck": 7
}

# Sidebar settings
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.20,
    step=0.05
)

image_size = st.sidebar.select_slider(
    "Image Size",
    options=[320, 480, 640, 800, 960],
    value=640
)

selected_vehicles = st.sidebar.multiselect(
    "Vehicle Classes",
    options=list(VEHICLE_CLASSES.keys()),
    default=list(VEHICLE_CLASSES.keys())
)

st.sidebar.info("Processing uses CPU or GPU depending on availability.")

# Video uploader
st.subheader("Upload Your Road Video")

uploaded_video = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_video:
    st.video(uploaded_video)

    st.write(f"**File:** {uploaded_video.name}")

    if st.button("▶ Start Detection & Tracking", type="primary"):

        if not selected_vehicles:
            st.warning("Please select at least one vehicle class.")
            st.stop()

        selected_ids = [
            VEHICLE_CLASSES[name]
            for name in selected_vehicles
        ]

        progress = st.progress(0)
        status = st.empty()

        try:
            with tempfile.TemporaryDirectory() as temp_dir:

                input_path = os.path.join(
                    temp_dir,
                    uploaded_video.name
                )

                output_path = os.path.join(
                    temp_dir,
                    "processed_video.mp4"
                )

                with open(input_path, "wb") as file:
                    file.write(uploaded_video.getbuffer())

                # Read video information
                cap = cv2.VideoCapture(input_path)

                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                cap.release()

                if fps <= 0:
                    fps = 25

                # Load YOLO model
                status.info("Loading YOLO11 model...")
                model = YOLO("yolo11n.pt")

                tracked_objects = {}
                class_counts = Counter()
                writer = None
                processed_frames = 0

                # Run ByteTrack
                results = model.track(
                    source=input_path,
                    tracker="bytetrack.yaml",
                    classes=selected_ids,
                    conf=confidence,
                    imgsz=image_size,
                    vid_stride=1,
                    stream=True,
                    save=False,
                    show=False,
                    persist=True,
                    verbose=False
                )

                status.info("Detecting and tracking vehicles...")

                for result in results:

                    annotated_frame = result.plot()

                    # Create output video writer
                    if writer is None:
                        height, width = annotated_frame.shape[:2]

                        writer = cv2.VideoWriter(
                            output_path,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height)
                        )

                        if not writer.isOpened():
                            raise RuntimeError(
                                "Could not create output video."
                            )

                    writer.write(annotated_frame)
                    processed_frames += 1

                    # Collect tracking information
                    if (
                        result.boxes is not None
                        and result.boxes.id is not None
                    ):
                        for box in result.boxes:

                            track_id = int(box.id[0])
                            class_id = int(box.cls[0])
                            score = float(box.conf[0])

                            vehicle_name = model.names[class_id]

                            if track_id not in tracked_objects:
                                tracked_objects[track_id] = {
                                    "Vehicle": vehicle_name,
                                    "Confidence": score
                                }
                            else:
                                tracked_objects[track_id][
                                    "Confidence"
                                ] = max(
                                    tracked_objects[track_id][
                                        "Confidence"
                                    ],
                                    score
                                )

                    if total_frames > 0:
                        progress.progress(
                            min(processed_frames / total_frames, 1.0)
                        )

                if writer is not None:
                    writer.release()

                if processed_frames == 0:
                    raise RuntimeError(
                        "No video frames were processed."
                    )

                # Calculate statistics
                for details in tracked_objects.values():
                    class_counts[details["Vehicle"]] += 1

                # Save output in session state
                with open(output_path, "rb") as file:
                    st.session_state["processed_video"] = file.read()

                st.session_state["vehicle_stats"] = dict(class_counts)
                st.session_state["unique_ids"] = len(tracked_objects)
                st.session_state["processed_frames"] = processed_frames
                st.session_state["tracked_objects"] = tracked_objects

                progress.progress(1.0)
                status.success("Detection and tracking completed!")

        except Exception as error:
            st.error(f"Processing failed: {error}")

# Display results
if "processed_video" in st.session_state:

    st.divider()
    st.header(" Detection Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Unique Tracking IDs",
        st.session_state["unique_ids"]
    )

    col2.metric(
        "Processed Frames",
        st.session_state["processed_frames"]
    )

    col3.metric(
        "Vehicle Classes",
        len(st.session_state["vehicle_stats"])
    )

    st.subheader("Vehicle Statistics")

    stats = st.session_state["vehicle_stats"]

    if stats:
        st.bar_chart(stats)
    else:
        st.info("No vehicles were detected.")

    st.subheader("Processed Video")

    st.video(st.session_state["processed_video"])

    st.download_button(
        label="⬇ Download Processed Video",
        data=st.session_state["processed_video"],
        file_name="vehicle_tracking_output.mp4",
        mime="video/mp4"
    )

    st.subheader("Tracking Details")

    tracking_data = []

    for track_id, details in st.session_state[
        "tracked_objects"
    ].items():

        tracking_data.append({
            "Tracking ID": track_id,
            "Vehicle": details["Vehicle"],
            "Best Confidence": (
                f"{details['Confidence']:.2%}"
            )
        })

    if tracking_data:
        st.dataframe(
            tracking_data,
            use_container_width=True,
            hide_index=True
        )

st.divider()
st.caption("CodeAlpha Task 4 | Object Detection & Tracking")
