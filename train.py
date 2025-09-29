import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ================== CẤU HÌNH ==================
DATASET_DIR = "hand_lines_dataset"  # Thư mục chứa dataset với 2 lớp
IMG_SIZE = (128, 128)    # Kích thước ảnh
BATCH_SIZE = 16
EPOCHS = 10  # Huấn luyện trong 10 epochs

MODEL_PATH = "hand_lines_cnn_final.h5"  # Lưu mô hình trong quá trình huấn luyện
FINAL_MODEL_PATH = "final_model.h5"  # Lưu mô hình cuối cùng

# ================== TĂNG CƯỜNG DỮ LIỆU ==================
train_datagen = ImageDataGenerator(
    rescale=1./255,           # Chuẩn hóa giá trị pixel trong khoảng [0, 1]
    rotation_range=20,       # Xoay ảnh trong khoảng -20 đến 20 độ
    width_shift_range=0.2,   # Dịch chuyển ảnh theo chiều ngang
    height_shift_range=0.2,  # Dịch chuyển ảnh theo chiều dọc
    shear_range=0.2,         # Biến dạng ảnh (shear)
    zoom_range=0.2,          # Tỉ lệ zoom vào ảnh
    horizontal_flip=True,    # Lật ảnh ngang
    fill_mode='nearest',     # Phương pháp điền vào các pixel thiếu khi dịch chuyển
    validation_split=0.2     # Dữ liệu 20% sẽ được dùng cho validation
)

# Generator cho training data
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',  # Dùng 'categorical' vì có 2 nhãn
    subset='training',
    shuffle=True
)

# Generator cho validation data
validation_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',  # Dùng 'categorical' vì có 2 nhãn
    subset='validation'
)

# ================== MÔ HÌNH CNN ==================
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.25),  # Giảm overfitting với Dropout

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.3),  # Giảm overfitting với Dropout

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.4),  # Giảm overfitting với Dropout

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),  # Giảm overfitting với Dropout
    layers.Dense(2, activation='sigmoid')  # 2 lớp đầu ra cho 2 đường chỉ tay
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",  # Phân loại nhị phân cho mỗi lớp
    metrics=["accuracy"]
)

model.summary()

# ================== CALLBACKS ==================
# Sử dụng EarlyStopping để ngừng huấn luyện khi không cải thiện
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4)

# ================== HUẤN LUYỆN MÔ HÌNH ==================
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,  # Số epochs là 10
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# Lưu mô hình sau khi huấn luyện
model.save(FINAL_MODEL_PATH)  # Lưu mô hình cuối cùng
print(f"✅ Mô hình đã được lưu tại: {FINAL_MODEL_PATH}")
