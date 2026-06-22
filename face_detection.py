import cv2
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("FACE DETECTION USING OPENCV")
print("=" * 60)
print()

def detect_faces(image_path):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    image = cv2.imread(image_path)
    
    if image is None:
        print("Error: Could not load image.")
        return None, None
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    print(f"Faces detected: {len(faces)}")
    
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image, faces

def detect_faces_webcam():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    print("Webcam started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow('Face Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def create_test_image():
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    
    cv2.circle(image, (150, 150), 60, (200, 200, 200), -1)
    cv2.circle(image, (120, 130), 8, (0, 0, 0), -1)
    cv2.circle(image, (180, 130), 8, (0, 0, 0), -1)
    cv2.ellipse(image, (150, 170), (20, 15), 0, 0, 180, (0, 0, 0), 2)
    
    cv2.putText(image, "Test Face", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return image

print("[1] Creating test image...")
test_image = create_test_image()
cv2.imwrite('test_face.jpg', test_image)
print("Test image created: test_face.jpg")
print()

print("[2] Detecting faces in test image...")
result_image, faces = detect_faces('test_face.jpg')

if result_image is not None:
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f'Detected Faces: {len(faces)}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

print("\n[3] Webcam Mode:")
print("-" * 40)
print("1. Detect faces in an image")
print("2. Detect faces using webcam")
print("3. Exit")

choice = input("Enter your choice (1/2/3): ")

if choice == '1':
    image_path = input("Enter image path: ")
    result, faces = detect_faces(image_path)
    if result is not None:
        cv2.imshow('Face Detection', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
elif choice == '2':
    detect_faces_webcam()
else:
    print("Exiting...")

print("\n" + "=" * 60)
print("FACE DETECTION SYSTEM READY")
print("=" * 60)