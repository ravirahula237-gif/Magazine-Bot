import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight


DATA_DIR = "magazine_data"
IMG_SIZE = (224, 224) # every page is resized to this
BATCH_SIZE = 16 #small because the dataset is small
SEED = 42
keras.utils.set_random_seed(42)
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)
val_ds  = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

class_names = train_ds.class_names
# for val_images, labels in val_ds:
#     print(val_images.shape)
#     print(labels)

# for i in range(len(train_ds)):
#     plt.subplot(3, 3, i + 1)
#     plt.imshow(val_images[i].numpy().astype("uint8"))
#     plt.title(class_names[labels[i]])
#     plt.axis("off")
# plt.show()

model = keras.Sequential([
    layers.Input(shape=IMG_SIZE + (3,)),      # a 224x224 colour page goes in
    layers.Rescaling(1./255),                 # pixels 0-255 → 0-1 (like MinMaxScaler)

    layers.Conv2D(16, 3, activation="relu"),  # 1st look: 16 simple patterns (edges, colours)
    layers.MaxPooling2D(),                    # shrink by half

    layers.Conv2D(32, 3, activation="relu"),  # 2nd look: 32 shapes
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),  # 3rd look: 64 bigger patterns
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),          # flatten into one list of 64 numbers
    layers.Dropout(0.3),                      # same as in ann.py, reduces overfitting
    layers.Dense(len(class_names), activation="softmax"),  # one score per class (4 for magazines), adding up to 1
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",   # the loss for "pick one class" with number labels
    metrics=["accuracy"],                     # % of photos guessed right
)

model.summary()

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",            # watch the score on the test pile (val_ds)
    patience=10,                   # stop if it hasn't improved for 10 epochs
    restore_best_weights=True,     # keep the best version, not the last one
)

# class weights: classes with fewer images (toc) count more, so the model doesn't just guess "ads"
train_labels = np.concatenate([y.numpy() for x, y in train_ds])
weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=train_labels)
class_weight = dict(enumerate(weights))
print(class_weight)

history = model.fit(
    train_ds,                      # study pile: photos + labels together (no separate y)
    validation_data=val_ds,        # test pile: checked after every epoch
    epochs=50,
    callbacks=[early_stop],
    class_weight=class_weight,
)
# model.save("book_cover_cnn.keras")
model.save("magContentTypeCNN.keras")
# plt.figure(figsize=(10, 4))

# plt.subplot(1, 2, 1)
# plt.plot(history.history["accuracy"], label="train")
# plt.plot(history.history["val_accuracy"], label="validation")
# plt.title("Accuracy")
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(history.history["loss"], label="train")
# plt.plot(history.history["val_loss"], label="validation")
# plt.title("Loss")
# plt.legend()

# plt.show()

val_loss, val_acc = model.evaluate(val_ds)
print(f"Validation accuracy: {val_acc:.1%}")

y_actual = []
y_pred = []

for images, labels in val_ds:                    # go through the hidden photos, bundle by bundle
    probs = model.predict(images, verbose=0)     # one probability per class, per page
    y_pred.extend(np.argmax(probs, axis=1))      # highest probability → predicted class number
    y_actual.extend(labels.numpy())              # the real class number

for a, p in zip(y_actual, y_pred):
    mark = "✓" if a == p else "✗"
    print(f"{mark}  Actual: {class_names[a]:20}  Predicted: {class_names[p]}")

print(classification_report(y_actual, y_pred, labels=range(len(class_names)),
                            target_names=class_names, zero_division=0))

cm = confusion_matrix(y_actual, y_pred, labels=range(len(class_names)))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(xticks_rotation=45)
plt.tight_layout()
plt.show()