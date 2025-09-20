import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox
import os

MODEL_PATH = "digit_model.keras"

def create_and_train_model():
    if os.path.exists(MODEL_PATH):
        print("Загрузка сохраненной модели...")
        return keras.models.load_model(MODEL_PATH)

    print("Обучение новой модели...")

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    model = keras.Sequential([
        keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Conv2D(64, (3,3), activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Dropout(0.25),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    history = model.fit(x_train, y_train,
                        epochs=10,
                        batch_size=128,
                        validation_split=0.1,
                        callbacks=[early_stop],
                        verbose=1)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nТочность на тесте: {test_acc:.4f}")

    model.save(MODEL_PATH)
    print(f"Сохранение модели в '{MODEL_PATH}'")

    return model


class DigitRecognizerApp:
    def __init__(self, model):
        self.model = model
        self.root = tk.Tk()
        self.root.title("Распознание Цифр")
        self.root.geometry("600x700")
        self.root.configure(bg='#1e1e2e')
        self.root.resizable(False, False)

        title_label = tk.Label(
            self.root,
            text="Нарисуй цифру",
            font=("Segoe UI", 20, "bold"),
            bg='#1e1e2e',
            fg='#ffffff',
            pady=15
        )
        title_label.pack()

        self.canvas_width = 400
        self.canvas_height = 400
        self.canvas_frame = tk.Frame(self.root, bg='#33334d', bd=3, relief="sunken")
        self.canvas_frame.pack(pady=15)
        
        self.canvas = tk.Canvas(
            self.canvas_frame,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="black",
            cursor="cross",
            highlightthickness=0
        )
        self.canvas.pack()

        button_frame = tk.Frame(self.root, bg='#1e1e2e')
        button_frame.pack(pady=20)

        self.clear_btn = tk.Button(
            button_frame,
            text="Очистить",
            command=self.clear_canvas,
            font=("Segoe UI", 14, "bold"),
            bg='#e63946',
            fg='white',
            activebackground='#c00000',
            activeforeground='white',
            relief="flat",
            padx=20,
            pady=8,
            cursor="hand2"
        )
        self.clear_btn.grid(row=0, column=0, padx=15)

        self.predict_btn = tk.Button(
            button_frame,
            text="Распознать",
            command=self.predict_digit,
            font=("Segoe UI", 14, "bold"),
            bg='#c3760b',
            fg='white',
            activebackground='#c3760b',
            activeforeground='white',
            relief="flat",
            padx=20,
            pady=8,
            cursor="hand2"
        )
        self.predict_btn.grid(row=0, column=1, padx=15)

        self.clear_btn.bind("<Enter>", lambda e: self.clear_btn.config(bg='#c00000'))
        self.clear_btn.bind("<Leave>", lambda e: self.clear_btn.config(bg='#c00000'))
        self.predict_btn.bind("<Enter>", lambda e: self.predict_btn.config(bg='#c3760b', fg='#1e1e2e'))
        self.predict_btn.bind("<Leave>", lambda e: self.predict_btn.config(bg='#c3760b', fg='white'))

        self.result_label = tk.Label(
            self.root,
            font=("Segoe UI", 16),
            bg='#1e1e2e',
            fg='#c3760b',
            wraplength=500,
            justify="center"
        )
        self.result_label.pack(pady=20)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        self.clear_canvas()

    def paint(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
        cv2.circle(self.image, (x, y), r, 255, -1)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = np.zeros((self.canvas_height, self.canvas_width), dtype=np.uint8)

    def preprocess_image(self):
        img = Image.fromarray(self.image).convert('L')

        bbox = img.getbbox()
        if bbox is None:
            return None

        img = img.crop(bbox)
        img.thumbnail((20, 20), Image.LANCZOS)

        new_img = Image.new('L', (28, 28), 0)
        w, h = img.size
        new_img.paste(img, ((28 - w) // 2, (28 - h) // 2))

        img_array = np.array(new_img).astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=(0, -1))

        return img_array

    def predict_digit(self):
        processed = self.preprocess_image()
        if processed is None:
            messagebox.showwarning("Ошибка!", "Пожалуйста, нарисуйте цифру перед распознаванием!")
            return

        pred = self.model.predict(processed, verbose=0)
        digit = np.argmax(pred)
        confidence = np.max(pred)

        result_text = f"Предпологаю это: {digit}\nУверенность: {confidence:.2%}"
        self.result_label.config(text=result_text, fg='#c3760b')

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    model = create_and_train_model()
    app = DigitRecognizerApp(model)
    app.run()
