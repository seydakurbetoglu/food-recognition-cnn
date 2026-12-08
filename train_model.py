import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, Input
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Dataset yolu (proje klasörüne göre; Food-101 görselleri Dataset/images/<sinif>/ altında olmalı)
dataset_path = "Dataset/images"

# Parametreler
img_width, img_height = 224, 224
batch_size = 32
epochs = 20

# Veri ön işleme
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Sınıf isimlerini al
class_names = list(train_generator.class_indices.keys())
print("Sınıf İsimleri:", class_names)

# Model (hafif CNN)
model = models.Sequential([
    Input(shape=(img_width, img_height, 3)),
    layers.Conv2D(16, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

model.compile(optimizer=Adam(),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Modeli eğit 
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=validation_generator
)

# Modeli kaydet
model.save("model.h5", include_optimizer=False)
print("Model kaydedildi: model.h5")

# Eğitim sonrası değerlendirme
train_loss, train_acc = model.evaluate(train_generator)
val_loss, val_acc = model.evaluate(validation_generator)

print(f"Eğitim Doğruluğu: %{train_acc * 100:.2f}")
print(f"Doğrulama Doğruluğu: %{val_acc * 100:.2f}")

# Doğruluk grafiği
plt.figure()
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()
plt.title("Eğitim vs Doğrulama Doğruluğu")
if not os.path.exists("train_accuracy.png"):
    plt.savefig("train_accuracy.png")

# Kayıp grafiği
plt.figure()
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.xlabel('Epoch')
plt.ylabel('Kayıp')
plt.legend()
plt.title("Eğitim vs Doğrulama Kaybı")
if not os.path.exists("train_loss.png"):
    plt.savefig("train_loss.png")
