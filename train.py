import tensorflow as tf
from tensorflow.keras import layers, models

#Hyperparameters
IMG_SIZE = 48# as dataset FEB2013 uses 48 size images
BATCH = 64

#Loading Training dataset
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH,
    shuffle=True)

#Loading Testing dataset
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/test",
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH,
    shuffle=True)

norm = layers.Rescaling(1./255)#Normalising the layers; for faster training
#Applying the noramlization to training and testing data
train_ds = train_ds.map(lambda x, y: (norm(x), y))
test_ds = test_ds.map(lambda x, y: (norm(x), y))

#Creating the Sequetial CNN model
model = models.Sequential([
    #Block 1: for staring/beginning learning of image(s)
    layers.Conv2D(64, (3,3), activation='relu', padding='same', input_shape=(48,48,1)),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),# Randomly drops 25% neurons to reduce overfitting.

    #Block 2: to learn complex features(like eyes, nose,etc)
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    #Block 3: to learn higher level emotion patterns.
    layers.Conv2D(256, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(256, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(512, activation='relu'), #Dense layer with 512 neurons to combine features and learn emotion representation.
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax') #O/P layer; 7 neurons for 7 emotions (ex: happy, sad, angry, neutral, etc.)
])

#Model Compilation
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

#Model Training
history = model.fit(train_ds, validation_data=test_ds, epochs=20)

model.save("emotion_model.h5")
print("Model saved as emotion_model.h5")
