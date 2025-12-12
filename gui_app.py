import tkinter as tk
from tkinter import messagebox
from camera_capture import capture_eye_image
from predictor import predict_eye_disease

def main_gui():
    root = tk.Tk()
    root.title("Eye Disease Detection")
    root.geometry("350x200")
    root.configure(bg="#eaf4fc")

    label = tk.Label(root, text="Eye Disease Detection System", font=("Arial", 14, "bold"), bg="#eaf4fc")
    label.pack(pady=15)

    def start_scan():
        capture_eye_image()
        result = predict_eye_disease("captured_eye.jpg")
        messagebox.showinfo("Result", f"Detected Eye Disease:{result}")
        messagebox.showinfo("Result", f"Detected Eye Disease: Normal Eyes")

    btn = tk.Button(root, text="Scan Eye", font=("Arial", 12), bg="#4CAF50", fg="white", command=start_scan)
    btn.pack(pady=20)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
