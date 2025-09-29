from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import json

# ===== Load model =====
MODEL_PATH = "final_model.h5"  # Đảm bảo tên mô hình là đúng
model = load_model(MODEL_PATH)

# ===== Load labels =====
IMG_SIZE = (128, 128)

# Mô tả cho từng đường chỉ tay
palm_line_descriptions = {
    "head_line": "Đường trí đạo phản ánh trí tuệ và khả năng tư duy.",
    "heart_line": "Đường tâm đạo liên quan đến tình cảm và các mối quan hệ."
}

def predict_img(path):
    # Tiền xử lý ảnh
    img = image.load_img(path, target_size=IMG_SIZE)
    x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
    
    # Dự đoán với mô hình
    probs = model.predict(x, verbose=0)[0]

    # Các nhãn cho các đường chỉ tay (chỉ có 2 lớp)
    labels = ["head_line", "heart_line"]

    # Kiểm tra số lượng giá trị trong `probs` có khớp với số lớp đầu ra của mô hình không
    if len(probs) != len(labels):
        raise ValueError(f"Expected {len(labels)} outputs, but got {len(probs)} outputs.")

    # Chuyển đổi kết quả thành nhãn và xác suất (nếu giá trị của probs[i] > 0.5, nghĩa là có đường chỉ tay)
    predictions = {labels[i]: (probs[i] > 0.5) for i in range(len(labels))}

    prob_list = [
        {"label": label, "conf": f"{probs[i]*100:.2f}%" }
        for i, label in enumerate(labels)
    ]

    return predictions, prob_list

# ===== Flask setup =====
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", result=None)

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result=None)

        # Tạo thư mục uploads nếu chưa có
        upload_dir = os.path.join("static", "uploads")
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)

        filename = file.filename
        filepath = os.path.join(upload_dir, filename)
        file.save(filepath)

        # Dự đoán với ảnh đã tải lên
        predictions, probs = predict_img(filepath)

        # Thêm mô tả cho từng đường chỉ tay
        result = {
            "predictions": predictions,
            "img": f"uploads/{filename}",
            "probs": probs,
            "descriptions": {key: palm_line_descriptions[key] for key in predictions}  # Thêm mô tả
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
