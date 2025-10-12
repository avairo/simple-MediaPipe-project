"""
Tongue & Finger Detection Meme Display
A MediaPipe + OpenCV application that detects when your tongue is out
or when you touch your teeth with your finger, displaying different meme images accordingly.

Author: Your Name
Tutorial: See TUTORIAL.md for detailed explanations
"""

import cv2
import mediapipe as mp
import numpy as np
import os

# ============================================================================
# CONFIGURATION SETTINGS
# ============================================================================

# Window settings - approximately half monitor size (1920x1080 / 2)
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

# Tongue detection threshold - adjust this value to change sensitivity
# Higher value = less sensitive (requires wider mouth opening)
# Lower value = more sensitive (detects smaller mouth openings)
# Recommended range: 0.02 - 0.05
TONGUE_OUT_THRESHOLD = 0.03

# Finger-to-teeth detection threshold - adjust this value to change sensitivity
# Higher value = less sensitive (requires finger closer to teeth)
# Lower value = more sensitive (detects finger further from teeth)
# Recommended range: 0.05 - 0.15
FINGER_TO_TEETH_THRESHOLD = 0.08

# ============================================================================
# MEDIAPIPE INITIALIZATION
# ============================================================================

# Initialize MediaPipe Face Mesh
# This creates a face detection model that tracks 468 facial landmarks
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,  # Confidence threshold for initial detection
    min_tracking_confidence=0.5,   # Confidence threshold for tracking
    max_num_faces=1                # We only need to track one face
)

# Initialize MediaPipe Hands
# This creates a hand detection model that tracks 21 hand landmarks per hand
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,       # Process video frames
    max_num_hands=2,              # Maximum number of hands to detect
    min_detection_confidence=0.5, # Confidence threshold for initial detection
    min_tracking_confidence=0.5   # Confidence threshold for tracking
)

def is_tongue_out(face_landmarks):
    """
    Detect if tongue is out by analyzing mouth landmarks.
    
    This function uses MediaPipe Face Mesh landmarks to determine if the
    mouth is open wide enough to indicate the tongue is sticking out.
    
    Key landmarks used:
    - Landmark #13: Upper lip center
    - Landmark #14: Lower lip center
    - Landmark #0: Nose tip (reference point)
    - Landmark #17: Chin bottom
    
    MediaPipe provides 468 total landmarks. See the landmark map:
    https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
    
    Args:
        face_landmarks: MediaPipe face landmarks object containing 468 3D points
        
    Returns:
        bool: True if tongue appears to be out, False otherwise
    """
    
    # Get mouth landmarks (normalized coordinates 0.0 to 1.0)
    upper_lip = face_landmarks.landmark[13]  # Upper lip center point
    lower_lip = face_landmarks.landmark[14]  # Lower lip center point
    
    # Additional landmarks for reference (not currently used, but available)
    mouth_top = face_landmarks.landmark[0]     # Nose tip
    mouth_bottom = face_landmarks.landmark[17] # Chin bottom
    
    # Calculate vertical distance between lips
    # Since coordinates are normalized (0.0-1.0), the result is a percentage
    # of the total frame height
    mouth_opening = abs(upper_lip.y - lower_lip.y)
    
    # Optional: Print for debugging/calibration
    # Uncomment the line below to see mouth opening values in real-time
    # print(f"Mouth opening: {mouth_opening:.4f}")
    
    # Compare to threshold and return result
    # If mouth opening exceeds threshold, tongue is considered "out"
    return mouth_opening > TONGUE_OUT_THRESHOLD

def is_finger_touching_teeth(face_landmarks, hand_landmarks):
    """
    Detect if finger is touching teeth by analyzing hand and face landmarks.
    
    This function uses MediaPipe Face Mesh landmarks to identify the mouth/teeth area
    and MediaPipe Hands landmarks to track finger positions, then calculates the
    distance between the finger tip and the mouth area.
    
    Key landmarks used:
    - Face landmarks: Mouth area landmarks (13, 14, 0, 17)
    - Hand landmarks: Index finger tip (8), middle finger tip (12), ring finger tip (16), pinky tip (20)
    
    Args:
        face_landmarks: MediaPipe face landmarks object containing 468 3D points
        hand_landmarks: MediaPipe hand landmarks object containing 21 3D points
        
    Returns:
        bool: True if finger appears to be touching teeth area, False otherwise
    """
    
    # Get mouth landmarks (normalized coordinates 0.0 to 1.0)
    upper_lip = face_landmarks.landmark[13]  # Upper lip center point
    lower_lip = face_landmarks.landmark[14]  # Lower lip center point
    
    # Calculate mouth center point
    mouth_center_x = (upper_lip.x + lower_lip.x) / 2
    mouth_center_y = (upper_lip.y + lower_lip.y) / 2
    
    # Get finger tip landmarks
    finger_tips = [
        hand_landmarks.landmark[8],   # Index finger tip
        hand_landmarks.landmark[12],  # Middle finger tip
        hand_landmarks.landmark[16],  # Ring finger tip
        hand_landmarks.landmark[20]   # Pinky tip
    ]
    
    # Check distance from each finger tip to mouth center
    for finger_tip in finger_tips:
        # Calculate Euclidean distance between finger tip and mouth center
        distance = np.sqrt(
            (finger_tip.x - mouth_center_x)**2 + 
            (finger_tip.y - mouth_center_y)**2
        )
        
        # If any finger is close enough to the mouth, consider it touching teeth
        if distance < FINGER_TO_TEETH_THRESHOLD:
            return True
    
    return False

def main():
    """
    Main application loop.
    
    This function:
    1. Loads the meme images
    2. Initializes the webcam
    3. Creates display windows
    4. Runs the main detection loop
    5. Handles cleanup on exit
    """
    
    # ========================================================================
    # STEP 1: Load and prepare meme images
    # ========================================================================
    
    print("=" * 60)
    print("Finger-to-Teeth Detection Meme Display")
    print("=" * 60)
    
    # Check if required image files exist
    if not os.path.exists('apple.png'):
        print("\n[ERROR] apple.png not found!")
        print("Please add this image to the project directory.")
        print("This image is displayed when finger is NOT touching teeth.")
        return
    
    if not os.path.exists('appletongue.png'):
        print("\n[ERROR] appletongue.png not found!")
        print("Please add this image to the project directory.")
        print("This image is displayed when tongue IS out.")
        return
    
    if not os.path.exists('fingersmile.png'):
        print("\n[ERROR] fingersmile.png not found!")
        print("Please add this image to the project directory.")
        print("This image is displayed when finger IS touching teeth.")
        return
    
    # Load images using OpenCV (images are loaded in BGR format)
    apple_img = cv2.imread('apple.png')
    appletongue_img = cv2.imread('appletongue.png')
    fingersmile_img = cv2.imread('fingersmile.png')
    
    # Verify images loaded successfully
    if apple_img is None or appletongue_img is None or fingersmile_img is None:
        print("\n[ERROR] Could not load meme images.")
        print("Please check that the files are valid PNG images.")
        return
    
    print("[OK] Meme images loaded successfully!")
    
    # Resize images to fit the output window
    # This ensures consistent display regardless of original image size
    apple_img = cv2.resize(apple_img, (WINDOW_WIDTH, WINDOW_HEIGHT))
    appletongue_img = cv2.resize(appletongue_img, (WINDOW_WIDTH, WINDOW_HEIGHT))
    fingersmile_img = cv2.resize(fingersmile_img, (WINDOW_WIDTH, WINDOW_HEIGHT))
    
    # ========================================================================
    # STEP 2: Initialize webcam
    # ========================================================================
    
    # Open the default webcam (index 0)
    # If you have multiple cameras, try changing 0 to 1, 2, etc.
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("\n[ERROR] Could not open webcam.")
        print("Please check:")
        print("  - Webcam is connected")
        print("  - No other application is using the webcam")
        print("  - Webcam permissions are enabled")
        return
    
    # Set webcam resolution (may not match exactly depending on hardware)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)
    
    print("[OK] Webcam initialized successfully!")
    
    # ========================================================================
    # STEP 3: Create display windows
    # ========================================================================
    
    # Create two windows: one for camera input, one for meme output
    cv2.namedWindow('Camera Input', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Meme Output', cv2.WINDOW_NORMAL)
    
    # Set window sizes
    cv2.resizeWindow('Camera Input', WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.resizeWindow('Meme Output', WINDOW_WIDTH, WINDOW_HEIGHT)
    
    print("\n" + "=" * 60)
    print("[OK] Application started successfully!")
    print("=" * 60)
    print("\n[CAMERA] Windows opened")
    print("[TONGUE] Stick your tongue out to show appletongue.png!")
    print("[FINGER] Touch your teeth with your finger to show fingersmile.png!")
    print("[QUIT] Press 'q' to quit\n")
    
    # Default state - start with normal apple image
    current_meme = apple_img.copy()
    
    # ========================================================================
    # STEP 4: Main detection loop
    # ========================================================================
    
    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        
        # Check if frame was captured successfully
        if not ret:
            print("\n[ERROR] Could not read frame from webcam.")
            break
        
        # Flip frame horizontally for mirror effect (makes it easier to use)
        # Without this, moving left would make the image move right
        frame = cv2.flip(frame, 1)
        
        # Ensure frame matches our target window size
        frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
        
        # Convert BGR (OpenCV format) to RGB (MediaPipe format)
        # OpenCV uses BGR color order, but MediaPipe expects RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Face Mesh and Hands
        # This detects faces and hands, returning landmarks for each
        face_results = face_mesh.process(rgb_frame)
        hand_results = hands.process(rgb_frame)
        
        # ====================================================================
        # Detect tongue out and finger touching teeth, select appropriate meme
        # ====================================================================
        
        tongue_out = False
        finger_touching_teeth = False
        
        if face_results.multi_face_landmarks:
            # Face detected! Check for tongue
            for face_landmarks in face_results.multi_face_landmarks:
                if is_tongue_out(face_landmarks):
                    tongue_out = True
                    break
        
        if face_results.multi_face_landmarks and hand_results.multi_hand_landmarks:
            # Both face and hands detected! Check for finger touching teeth
            for face_landmarks in face_results.multi_face_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    if is_finger_touching_teeth(face_landmarks, hand_landmarks):
                        finger_touching_teeth = True
                        break
                if finger_touching_teeth:
                    break
        
        # Priority: Finger touching teeth > Tongue out > Normal
        if finger_touching_teeth:
            # Finger touching teeth detected - show fingersmile meme
            current_meme = fingersmile_img.copy()
            
            # Add visual indicator on camera feed (green text)
            cv2.putText(frame, "FINGER TOUCHING TEETH!", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        elif tongue_out:
            # Tongue detected - show tongue meme
            current_meme = appletongue_img.copy()
            
            # Add visual indicator on camera feed (green text)
            cv2.putText(frame, "TONGUE OUT!", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        elif face_results.multi_face_landmarks and hand_results.multi_hand_landmarks:
            # Face and hands detected but neither tongue nor finger touching teeth
            current_meme = apple_img.copy()
            
            # Add status text (yellow text)
            cv2.putText(frame, "No tongue or finger touching teeth", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        elif face_results.multi_face_landmarks:
            # Face detected but no hands
            current_meme = apple_img.copy()
            
            # Add status text (orange text)
            cv2.putText(frame, "No hands detected", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        elif hand_results.multi_hand_landmarks:
            # Hands detected but no face
            current_meme = apple_img.copy()
            
            # Add status text (orange text)
            cv2.putText(frame, "No face detected", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        else:
            # Neither face nor hands detected
            current_meme = apple_img.copy()
            
            # Add warning text (red text)
            cv2.putText(frame, "No face or hands detected", (10, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # ====================================================================
        # Display windows
        # ====================================================================
        
        # Show camera feed with detection status
        cv2.imshow('Camera Input', frame)
        
        # Show current meme image
        cv2.imshow('Meme Output', current_meme)
        
        # ====================================================================
        # Handle keyboard input
        # ====================================================================
        
        # Wait 1ms for key press, check if 'q' was pressed
        # The & 0xFF is needed for compatibility with some systems
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[QUIT] Quitting application...")
            break
    
    # ========================================================================
    # STEP 5: Cleanup and exit
    # ========================================================================
    
    # Release webcam
    cap.release()
    
    # Close all OpenCV windows
    cv2.destroyAllWindows()
    
    # Close MediaPipe Face Mesh and Hands
    face_mesh.close()
    hands.close()
    
    print("[OK] Application closed successfully.")
    print("Thanks for using Tongue & Finger Detection Meme Display!\n")

if __name__ == "__main__":
    main()

