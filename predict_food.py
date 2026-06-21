import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from calorie_db import calorie_dict

model = tf.keras.models.load_model("food_model.h5")

class_names = ['apple_pie', 'hamburger', 'ice_cream', 'pizza', 'sushi']

img_path = input("Enter image path: ")

img = image.load_img(img_path, target_size=(128,128))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]

print("Food Item:", predicted_class)
print("Estimated Calories:", calorie_dict[predicted_class], "kcal")