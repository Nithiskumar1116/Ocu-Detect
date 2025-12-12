from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

classes = ['Bulging_Eyes', 'Cataracts', 'Crossed_Eyes', 'Glaucoma', 'Uveitis']

def predict_eye_disease(img_path, model_path="eye_disease_model.keras"):
    model = load_model(model_path)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
    prediction = model.predict(img_array)
    result = classes[np.argmax(prediction)]
    print(f"Predicted Disease: {result}")
    return result
