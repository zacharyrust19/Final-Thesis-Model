# ------------------------------
# FULL END-TO-END MODEL CODE (robust to corrupt images)
# - Player-held-out split (GroupShuffleSplit)
# - LHP flip for pfx_x, ax
# - spin_axis -> sin/cos
# - Median impute + StandardScaler (train only)
# - tf.data pipeline that SKIPS corrupt/invalid images (ignore_errors)
# - Optional: prints bad image paths before training
# - EfficientNetB0 pretrained on ImageNet + numeric branch + fusion
# - EarlyStopping + Checkpoint + ReduceLROnPlateau
# - Class weights
# ------------------------------

import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import EfficientNetB0

# ------------------------------
# 1) PATHS
# ------------------------------
CSV_PATH  = r"C:/Users/jacob/OneDrive/Desktop/Thesis Project/Final Data Science Thesis Dataset.csv"
IMAGE_DIR = r"C:/Users/jacob/OneDrive/Desktop/Thesis Project/extracted_pitch_images"

# ------------------------------
# 2) SETTINGS
# ------------------------------
IMG_SIZE = 224
EPOCHS = 20
BATCH_SIZE = 64
RANDOM_STATE = 42
SEED = RANDOM_STATE

AUTOTUNE = tf.data.AUTOTUNE

FLIP_FOR_LHP = ["pfx_x", "ax"]
BASE_NUM_COLS = ["release_speed","pfx_x","pfx_z","ax","ay","az","release_spin_rate"]
SPIN_AXIS_COL = "spin_axis"

DO_BAD_IMAGE_SCAN = True     # prints bad image paths before training
SKIP_BAD_IMAGES   = True     # ignore_errors() in tf.data pipeline
FINE_TUNE         = True     # optional fine-tuning pass
UNFREEZE_LAST     = 30       # how many EfficientNet layers to unfreeze in fine-tune

# ------------------------------
# 3) LOAD DATA
# ------------------------------
df = pd.read_csv(CSV_PATH)

for c in ["Pitching_hand","player_name","Image_File","Pitch"]:
    df[c] = df[c].astype(str).str.strip()

# Make full image paths
df["img_path"] = df["Image_File"].apply(lambda x: os.path.join(IMAGE_DIR, str(x)))

# Keep only rows with existing files
exists_mask = df["img_path"].apply(os.path.exists)
missing = int((~exists_mask).sum())
if missing > 0:
    print(f"WARNING: Dropping {missing} rows with missing image files.")
df = df[exists_mask].reset_index(drop=True)

# ------------------------------
# 4) ENCODE LABELS
# ------------------------------
le = LabelEncoder()
df["PitchEncoded"] = le.fit_transform(df["Pitch"])
num_classes = len(le.classes_)
print("Pitch classes:", le.classes_)

# ------------------------------
# 5) PLAYER-HELD-OUT SPLIT
# ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, val_idx = next(gss.split(df, y=df["PitchEncoded"], groups=df["player_name"]))

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df   = df.iloc[val_idx].reset_index(drop=True)

y_train = train_df["PitchEncoded"].values.astype(np.int32)
y_val   = val_df["PitchEncoded"].values.astype(np.int32)

# ------------------------------
# 6) HANDEDNESS NORMALIZATION
# ------------------------------
is_left_train = train_df["Pitching_hand"].str.upper().str.startswith("L")
is_left_val   = val_df["Pitching_hand"].str.upper().str.startswith("L")

for col in FLIP_FOR_LHP:
    train_df.loc[is_left_train, col] *= -1
    val_df.loc[is_left_val, col]     *= -1

# ------------------------------
# 7) SPIN AXIS -> SIN/COS
# ------------------------------
def add_spin_sin_cos(d: pd.DataFrame):
    d[SPIN_AXIS_COL] = pd.to_numeric(d[SPIN_AXIS_COL], errors="coerce")
    med = d[SPIN_AXIS_COL].median()
    radians = np.deg2rad(d[SPIN_AXIS_COL].fillna(med))
    d["spin_axis_sin"] = np.sin(radians)
    d["spin_axis_cos"] = np.cos(radians)

add_spin_sin_cos(train_df)
add_spin_sin_cos(val_df)

NUM_COLS = BASE_NUM_COLS + ["spin_axis_sin", "spin_axis_cos"]

# ------------------------------
# 8) PREP NUMERIC FEATURES
# ------------------------------
for c in NUM_COLS:
    train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
    val_df[c]   = pd.to_numeric(val_df[c], errors="coerce")

medians = train_df[NUM_COLS].median()
train_df[NUM_COLS] = train_df[NUM_COLS].fillna(medians)
val_df[NUM_COLS]   = val_df[NUM_COLS].fillna(medians)

Xn_train = train_df[NUM_COLS].values.astype("float32")
Xn_val   = val_df[NUM_COLS].values.astype("float32")

scaler = StandardScaler()
Xn_train = scaler.fit_transform(Xn_train).astype("float32")
Xn_val   = scaler.transform(Xn_val).astype("float32")

def hand_to_int(x):
    return 1.0 if str(x).strip().upper().startswith("R") else 0.0

Xh_train = train_df["Pitching_hand"].apply(hand_to_int).values.astype("float32").reshape(-1, 1)
Xh_val   = val_df["Pitching_hand"].apply(hand_to_int).values.astype("float32").reshape(-1, 1)

Xp_train = train_df["img_path"].values.astype(str)
Xp_val   = val_df["img_path"].values.astype(str)

# ------------------------------
# 9) OPTIONAL: SCAN FOR BAD IMAGES (prints exact paths)
# ------------------------------
if DO_BAD_IMAGE_SCAN:
    bad = []
    for p in df["img_path"].values:
        try:
            b = tf.io.read_file(p)
            _ = tf.io.decode_image(b, channels=3, expand_animations=False)
        except Exception as e:
            bad.append((p, str(e)))
    print(f"Bad images found: {len(bad)}")
    for p, e in bad[:30]:
        print("BAD:", p, "->", e)

# ------------------------------
# 10) TF.DATA PIPELINE (robust decode)
# ------------------------------
def decode_and_resize(path):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img

def make_ds(Xp, Xn, Xh, y, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((Xp, Xn, Xh, y))

    def _map(path, xn, xh, label):
        img = decode_and_resize(path)
        return ({"img": img, "num": xn, "hand": xh}, label)

    ds = ds.map(_map, num_parallel_calls=AUTOTUNE)

    if SKIP_BAD_IMAGES:
        # ✅ skips corrupt/invalid images instead of crashing training
        ds = ds.apply(tf.data.experimental.ignore_errors())

    if training:
        ds = ds.shuffle(4096, seed=SEED, reshuffle_each_iteration=True)

    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_ds = make_ds(Xp_train, Xn_train, Xh_train, y_train, training=True)
val_ds   = make_ds(Xp_val,   Xn_val,   Xh_val,   y_val,   training=False)

# ------------------------------
# 11) MODEL: EfficientNetB0 + numeric branch + fusion
# ------------------------------
img_in  = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="img")
num_in  = Input(shape=(Xn_train.shape[1],), name="num")
hand_in = Input(shape=(1,), name="hand")

base = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=img_in)
base.trainable = False  # freeze initially

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
img_feat = layers.Dense(128, activation="relu")(x)

y = layers.Concatenate()([num_in, hand_in])
y = layers.Dense(128, activation="relu")(y)
y = layers.Dropout(0.3)(y)

z = layers.Concatenate()([img_feat, y])
z = layers.Dense(256, activation="relu")(z)
z = layers.Dropout(0.4)(z)
out = layers.Dense(num_classes, activation="softmax")(z)

model = Model([img_in, num_in, hand_in], out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------
# 12) CLASS WEIGHTS
# ------------------------------
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight = dict(zip(classes, weights))
print("Class weights (by label index):", class_weight)
print("Class weights (by pitch):", {le.inverse_transform([k])[0]: float(v) for k, v in class_weight.items()})

# ------------------------------
# 13) TRAIN (callbacks)
# ------------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("best_pitch_model.keras", monitor="val_loss", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight
)

# ------------------------------
# 14) OPTIONAL FINE-TUNE (unfreeze last layers of EfficientNet)
# ------------------------------
if FINE_TUNE:
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAST]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    ft_callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("best_pitch_model_finetuned.keras", monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=ft_callbacks,
        class_weight=class_weight
    )

# ------------------------------
# 15) EVALUATION + REPORTS (Old version)
# ------------------------------
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print("Validation Accuracy (new pitchers):", float(val_acc))

# Predictions
y_prob = model.predict(val_ds, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

# TRUE labels FROM DATASET (important fix)
y_true = np.concatenate([labels.numpy() for _, labels in val_ds], axis=0)

print("y_true shape:", y_true.shape)
print("y_pred shape:", y_pred.shape)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
print(cm)

# Pretty version
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
print("\nConfusion Matrix:")
print(cm_df)

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=le.classes_,
    digits=3
))



# Pitch type counts
print(train_df["Pitch"].value_counts())
print(val_df["Pitch"].value_counts())


# Epoch plot
import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend()
plt.title("Accuracy over Epochs")
plt.show()

plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.legend()
plt.title("Loss over Epochs")
plt.show()


# Heat map confusion matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    linewidths=0.5,
    linecolor='white',
    cbar=True,
    square=True,
    annot_kws={"size": 12}
)

plt.title("Confusion Matrix", fontsize=16, pad=12)
plt.xlabel("Predicted Pitch Type", fontsize=12)
plt.ylabel("Actual Pitch Type", fontsize=12)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11, rotation=0)
plt.tight_layout()
plt.show()


# pitch count plot
train_counts = train_df["Pitch"].value_counts()

plt.figure()
train_counts.plot(kind='bar')
plt.title("Pitch Type Distribution (Training Set)")
plt.xlabel("Pitch Type")
plt.ylabel("Count")
plt.show()

# image with predicition
import matplotlib.pyplot as plt

for i in range(5):
    img = decode_and_resize(Xp_val[i])
    plt.imshow(img)
    plt.title(f"True: {le.classes_[y_val[i]]} | Pred: {le.classes_[y_pred[i]]}")
    plt.axis('off')
    plt.show()
    
#train validatiopn accuracy gap
gap = np.array(history.history['accuracy']) - np.array(history.history['val_accuracy'])

plt.figure()
plt.plot(gap)
plt.title("Train - Validation Accuracy Gap")
plt.xlabel("Epoch")
plt.ylabel("Gap")
plt.show()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    