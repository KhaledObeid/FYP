import pyzed.sl as sl
import cv2
import numpy as np

# ----------------------------
# ZED camera initialization
# ----------------------------
zed = sl.Camera()

init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD720
init_params.coordinate_units = sl.UNIT.METER
init_params.depth_mode = sl.DEPTH_MODE.NEURAL

if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
    print("Failed to open ZED camera.")
    exit()

image_zed = sl.Mat()
depth_zed = sl.Mat()

# ----------------------------
# Mouse callback for depth
# ----------------------------
depth_value = 0.0
def show_depth(event, x, y, flags, param):
    global depth_value
    if event == cv2.EVENT_MOUSEMOVE:
        depth_value = param[y, x]

cv2.namedWindow("ZED All-in-One Viewer")

# ----------------------------
# Edge detection settings
# Options: "canny", "sobel", "laplacian"
# ----------------------------
EDGE_TYPE = "canny"

# Distance threshold (in meters) for highlighting
DIST_THRESHOLD = 2.0

print("Press 'q' to quit. Press 1=Canny, 2=Sobel, 3=Laplacian")

# ----------------------------
# Main loop
# ----------------------------
while True:
    if zed.grab() == sl.ERROR_CODE.SUCCESS:
        # Get left image
        zed.retrieve_image(image_zed, sl.VIEW.LEFT)
        left_image = image_zed.get_data()  # RGBA

        # Convert RGBA → BGR
        if left_image.shape[2] == 4:
            rgb_image = cv2.cvtColor(left_image, cv2.COLOR_BGRA2BGR)
        else:
            rgb_image = left_image.copy()

        # Get depth map
        zed.retrieve_measure(depth_zed, sl.MEASURE.DEPTH)
        depth = depth_zed.get_data()
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth > 10] = 10  # clip max depth

        # ----------------------------
        # Distance threshold highlighting
        # ----------------------------
        mask_close = depth < DIST_THRESHOLD
        highlight = rgb_image.copy()
        highlight[mask_close] = [0, 0, 255]  # red highlight
        rgb_highlight = cv2.addWeighted(rgb_image, 0.7, highlight, 0.3, 0)

        # ----------------------------
        # Normalize depth for visualization
        # ----------------------------
        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_color = cv2.applyColorMap(np.uint8(depth_norm), cv2.COLORMAP_JET)

        # ----------------------------
        # Depth-aware edge detection
        # ----------------------------
        depth_gray = np.uint8(depth_norm)

        if EDGE_TYPE == "canny":
            edges = cv2.Canny(depth_gray, 50, 150)
        elif EDGE_TYPE == "sobel":
            sobelx = cv2.Sobel(depth_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(depth_gray, cv2.CV_64F, 0, 1, ksize=3)
            edges = cv2.magnitude(sobelx, sobely)
            edges = np.uint8(np.clip(edges, 0, 255))
        elif EDGE_TYPE == "laplacian":
            lap = cv2.Laplacian(depth_gray, cv2.CV_64F)
            edges = np.uint8(np.clip(np.abs(lap), 0, 255))
        else:
            edges = np.zeros_like(depth_gray)

        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(rgb_highlight, 0.8, edges_colored, 0.5, 0)

        # ----------------------------
        # Combine views: RGB Highlight | Depth | Depth-Aware Edges
        # ----------------------------
        # Display depth on hover in the overlay window only
    cv2.putText(overlay, f"Depth: {depth_value:.2f} m", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Show each view in its own window
    cv2.imshow("ZED RGB Highlight", rgb_highlight)
    cv2.imshow("ZED Depth", depth_color)
    cv2.imshow("ZED Depth-Aware Edges", overlay)

    # Enable depth readout on mouse hover only for the overlay window
    cv2.setMouseCallback("ZED Depth-Aware Edges", show_depth, depth)


    # ----------------------------
    # Key controls
    # ----------------------------
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('1'):
        EDGE_TYPE = "canny"
    elif key == ord('2'):
        EDGE_TYPE = "sobel"
    elif key == ord('3'):
        EDGE_TYPE = "laplacian"

zed.close()
cv2.destroyAllWindows()
