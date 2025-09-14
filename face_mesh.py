import cv2
import mediapipe as mp

# Initialize MediaPipe drawing utilities and styles
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Custom drawing specs (used for contours)
my_drawing_specs = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)

# Initialize VideoCapture for webcam (0 for default webcam)
cap = cv2.VideoCapture(r"C:\Users\kavya\Downloads\video1.mp4")

# Initialize FaceMesh from MediaPipe
mp_face_mesh = mp.solutions.face_mesh

# Open the FaceMesh model with necessary parameters
with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while cap.isOpened():
        # Capture each frame
        success, image = cap.read()
        if not success:
            break
        
        # Convert the captured BGR image to RGB (required by MediaPipe)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image and get face landmarks
        results = face_mesh.process(image_rgb)

        # If face landmarks are detected
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Draw tesselation (mesh) connections
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,  # Default landmark drawing
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()  # Tesselation style
                )
                
                # Draw contours connections
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,  # Default landmark drawing
                    connection_drawing_spec=my_drawing_specs  # Custom drawing spec for contours
                )
        
        # Flip the image horizontally for a mirror effect (optional)
        cv2.imshow("Video Capture", cv2.flip(image, 1))

        # Break the loop when 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the webcam and close any open windows
cap.release()
cv2.destroyAllWindows()
