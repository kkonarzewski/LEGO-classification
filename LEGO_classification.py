import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import random
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, Activation, BatchNormalization
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import seaborn as sns

IMAGE_WIDTH=64
IMAGE_HEIGHT=64
IMAGE_SIZE=(IMAGE_WIDTH, IMAGE_HEIGHT)
IMAGE_CHANNELS=3


# Wczytanie danych
dir_name = 'IO Projekt 1\LEGO_dataset'
dir_names = os.listdir(dir_name)
files = []
categories = []
for dire in dir_names[:10]:
    for file in os.listdir(os.path.join(dir_name,dire))[:200]:
        files.append(os.path.join(dire, file))
random.shuffle(files)
for file in files:
    match file.split('\\')[0]:
        case '11458':
            categories.append(5)
        case '10247':
            categories.append(0)
        case '14719':
            categories.append(9)
        case '11214':
            categories.append(4)
        case '11211':
            categories.append(2)
        case '14704':
            categories.append(8)
        case '11476':
            categories.append(6)
        case '11090':
            categories.append(1)
        case '11212':
            categories.append(3)
        case '11477':
            categories.append(7)
df = pd.DataFrame({
    'filename': files,
    'category': categories
})

# Zbudowanie modelu
# model = Sequential()
# model.add(Conv2D(32,(4,4),input_shape = (IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS),activation = 'relu'))
# model.add(Conv2D(32,(2,2),activation = 'relu'))
# model.add(Dropout(0.2))
# model.add(Flatten())
# model.add(Dense(400, activation='relu'))
# model.add(Dense(10, activation='softmax'))
model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

model.summary()

# Callbacks, żeby nie doszło do przeuczenia
earlystop = EarlyStopping(patience=10)
learning_rate_reduction = ReduceLROnPlateau(monitor='val_accuracy',
                                            patience=2,
                                            verbose=1,
                                            factor=0.5,
                                            min_lr=0.00001)
callbacks = [earlystop, learning_rate_reduction]

# Przygotowanie danych
df["category"] = df["category"].replace({5: '11458', 0: '10247', 9: '14719', 4: '11214', 2: '11211', 8: '14704', 6: '11476', 1: '11090', 3: '11212', 7: '11477'})
train_df, validate_df = train_test_split(df, test_size=0.20, random_state=42)
train_df = train_df.reset_index(drop=True)
validate_df = validate_df.reset_index(drop=True)

total_train = train_df.shape[0]
total_validate = validate_df.shape[0]
batch_size=64

#original_validation_labels = validate_df['category'].replace({'11458': 0, '10247': 1, '14719': 2, '11214': 3, '11211': 4, '14704': 5, '11476': 6, '11090': 7, '11212': 8, '11477': 9})

# Trenowanie generatora
train_datagen = ImageDataGenerator(
    rotation_range=15,
    rescale=1./255,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)


train_generator = train_datagen.flow_from_dataframe(
    train_df,
    "LEGO_dataset/",
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical',
    batch_size=batch_size
)

validation_datagen = ImageDataGenerator(rescale=1./255)
validation_generator = validation_datagen.flow_from_dataframe(
    validate_df,
    "LEGO_dataset/",
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical',
    batch_size=batch_size
)

# Przykład działania generatora
example_df = train_df.sample(n=1).reset_index(drop=True)
example_generator = train_datagen.flow_from_dataframe(
    example_df,
    "LEGO_dataset/",
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical'
)

plt.figure(figsize=(12, 12))
for i in range(0, 15):
    plt.subplot(5, 3, i+1)
    for X_batch, Y_batch in example_generator:
        image = X_batch[0]
        plt.imshow(image)
        break
plt.tight_layout()
#plt.show()
plt.savefig("Generator_example.png")
plt.close()

# Dopasowanie modelu
epochs=30
# model = load_model('model.keras')
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=validation_generator,
    validation_steps=total_validate//batch_size,
    steps_per_epoch=total_train//batch_size,
    callbacks=callbacks
)

# model.save("model.keras")

# Pokazanie krzywych uczenia
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
ax1.plot(history.history['loss'], color='b', label="Training loss")
ax1.plot(history.history['val_loss'], color='r', label="validation loss")
ax1.set_xticks(np.arange(1, epochs, 1))
ax1.set_yticks(np.arange(0, 1, 0.1))
ax1.legend(loc='best', shadow=True)

ax2.plot(history.history['accuracy'], color='b', label="Training accuracy")
ax2.plot(history.history['val_accuracy'], color='r',label="Validation accuracy")
ax2.set_xticks(np.arange(1, epochs, 1))
ax2.legend(loc='best', shadow=True)

plt.tight_layout()
#plt.show()
plt.savefig("Krzywe uczenia.png")
plt.close()

# Porównanie
true_labels = validation_generator.classes
predictions = model.predict(validation_generator)
predicted_labels = np.argmax(predictions, axis=1)
cm = confusion_matrix(true_labels, predicted_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=validation_generator.class_indices.keys(), yticklabels=validation_generator.class_indices.keys())
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix')
plt.savefig("Macierz bledow.png")
plt.close()
loss, accuracy = model.evaluate(validation_generator)
print(f"Validation Loss: {loss}, Validation Accuracy: {accuracy}")

