from tensorflow.keras.models import load_model

# Tải mô hình đã huấn luyện
model = load_model("hand_lines_cnn_final.h5")

# Kiểm tra mô hình
model.summary()
