import cv2

def capture_eye_image(filename="captured_eye.jpg"):
    cap = cv2.VideoCapture(0)
    print("📷 Press 'c' to capture the image")
    while True:
        ret, frame = cap.read()
        cv2.imshow("Eye Disease Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('c'):
            cv2.imwrite(filename, frame)
            print(f"✅ Image saved as {filename}")
            break
    cap.release()
    cv2.destroyAllWindows()
