import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


DATA_DIR = "magazine_data"
IMG_SIZE = (224, 224) #the size MobileNetV2 expects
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

base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,        # drop the original 1000-class layer
    weights="imagenet",       # load what it learned from 1.4M photos
)
base_model.trainable = False  # freeze it


inputs = keras.Input(shape=(224, 224, 3))

# augmentation (only active during training)
x = layers.RandomRotation(0.05)(inputs)
x = layers.RandomZoom(0.1)(x)
x = layers.RandomTranslation(0.1, 0.1)(x)
x = layers.RandomContrast(0.2)(x)

x = layers.Rescaling(1./127.5, offset=-1)(x)   # pixels 0..255 → -1..1, the range MobileNetV2 was trained on
x = base_model(x, training=False)              # pretrained feature extractor (frozen)
x = layers.GlobalAveragePooling2D()(x)         # → one list of 1280 numbers per photo
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)   # your new decision layer

model = keras.Model(inputs, outputs)


model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",   # the loss for "pick one class" with number labels
    metrics=["accuracy"],                     # % of photos guessed right
)

model.summary()

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",            # watch the score on the test pile (val_ds)
    patience=10,                   # stop if it hasn't improved for 10 epochs
    restore_best_weights=True,     # keep the best version, not the last one
)
from sklearn.utils.class_weight import compute_class_weight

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

# model.save("book_cover_mobilenet.keras")
model.save("magContentTypePredictor.keras")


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
    probs = model.predict(images, verbose=0)     # 6 probabilities per photo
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