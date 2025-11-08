import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os
from PIL import Image, ImageTk

print("Current working directory:", os.getcwd())

# Load trained model
model = load_model('recycle_classifier_final.keras')

# Define Labels
class_labels = ['glass', 'metal', 'organic', 'paper', 'plastic']

IMG_SIZE = 180

# Create main window
root = tk.Tk()
root.title("Recycle Classifier with Webcam")

# Webcam frame display
video_label = tk.Label(root)
video_label.pack()

# Prediction label
pred_label = tk.Label(root, text="Prediction: None", font=("Arial", 16))
pred_label.pack(pady=10)

# Confidence label
conf_label = tk.Label(root, text="Confidence: N/A", font=("Arial", 14))
conf_label.pack(pady=5)

# Frame for buttons
button_frame = tk.Frame(root)
button_frame.pack(pady=10)

# Global variables to store current frame and prediction
current_frame = None
current_pred = None
current_conf = None

#Preprocess Frame func
def preprocess_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

#Save misclassified Func
def save_misclassified(frame, correct_label, predicted_label):
    folder = os.path.join('misclassified', correct_label)
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"misclassified_{predicted_label}_{np.random.randint(10000)}.jpg")
    cv2.imwrite(filename, frame)
    print(f"Saved misclassified image to {filename}")

#Capture & Classify Func
def capture_and_classify():
    global current_frame, current_pred, current_conf
    if current_frame is None:
        messagebox.showwarning("Warning", "No frame captured!")
        return

    img_array = preprocess_frame(current_frame)
    prediction = model.predict(img_array)
    pred_index = np.argmax(prediction)
    predicted_class = class_labels[pred_index]
    confidence = prediction[0][pred_index]

    current_pred = predicted_class
    current_conf = confidence

    pred_label.config(text=f"Prediction: {predicted_class}")
    conf_label.config(text=f"Confidence: {confidence*100:.2f}%")

#when correct func
def on_correct():
    messagebox.showinfo("Feedback", "Thanks for confirming the prediction!")

#when incorrect func
def on_incorrect():
    global current_frame, current_pred
    if current_frame is None or current_pred is None:
        messagebox.showwarning("Warning", "No prediction to give feedback on!")
        return

    # Ask user to select the correct label
    correct_label = simpledialog.askstring("Correct Label", f"Enter correct class from {class_labels}:")
    if correct_label is None:
        return  # User cancelled
    correct_label = correct_label.strip().lower()
    if correct_label not in class_labels:
        messagebox.showerror("Error", f"Label '{correct_label}' is not recognized.")
        return

    save_misclassified(current_frame, correct_label, current_pred)
    messagebox.showinfo("Saved", f"Saved misclassified image under '{correct_label}'.")

# Open webcam
cap = cv2.VideoCapture(0)

def update_frame():
    global current_frame
    ret, frame = cap.read()
    if not ret:
        root.after(10, update_frame)
        return

    current_frame = frame.copy()

    # Convert for Tkinter
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    imgtk = ImageTk.PhotoImage(image=img_pil)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    root.after(30, update_frame)

# Buttons
capture_btn = tk.Button(button_frame, text="Capture & Classify", command=capture_and_classify, width=20)
capture_btn.pack(side='left', padx=10)

correct_btn = tk.Button(button_frame, text="Correct", command=on_correct, bg='green', fg='white', width=10)
correct_btn.pack(side='left', padx=10)

incorrect_btn = tk.Button(button_frame, text="Incorrect", command=on_incorrect, bg='red', fg='white', width=10)
incorrect_btn.pack(side='left', padx=10)

update_frame()
root.mainloop()

# Cleanup
cap.release()
cv2.destroyAllWindows()
