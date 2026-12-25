# tools/train_autoencoder.py
# pip install tensorflow numpy
import numpy as np
import tensorflow as tf

# ---------- Синтетические "нормальные" сигналы ----------
def gen_normal(n_windows, window=100, channels=3, sr=50):
    """Случайные блуждания + лёгкие синусоиды + шум, амплитуда ~1g"""
    out = np.zeros((n_windows, window, channels), dtype=np.float32)
    t = np.linspace(0, window / sr, window)
    for i in range(n_windows):
        for c in range(channels):
            # базовый дрейф
            drift = np.cumsum(np.random.randn(window) * 0.02)
            # медленная синусоида (походка, дыхание)
            freq = np.random.uniform(0.5, 3.0)
            sine = np.sin(2 * np.pi * freq * t) * np.random.uniform(0.05, 0.3)
            # шум
            noise = np.random.randn(window) * 0.05
            out[i, :, c] = drift + sine + noise
    return out

# ---------- Модель ----------
def build_model(window=100, channels=3):
    inp = tf.keras.Input(shape=(window, channels))
    x = tf.keras.layers.Conv1D(16, 3, strides=2, padding='same', activation='relu')(inp)
    x = tf.keras.layers.Conv1D(8, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    latent = tf.keras.layers.Dense(4, activation='relu', name='latent')(x)
    x = tf.keras.layers.Dense((window // 4) * 8, activation='relu')(latent)
    x = tf.keras.layers.Reshape((window // 4, 8))(x)
    x = tf.keras.layers.Conv1DTranspose(16, 3, strides=2, padding='same', activation='relu')(x)
    out = tf.keras.layers.Conv1DTranspose(channels, 3, strides=2, padding='same', activation='linear')(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer='adam', loss='mse')
    return model

# ---------- Обучение ----------
print("Генерация данных...")
X_train = gen_normal(8000)
X_val = gen_normal(1000)

model = build_model()
print("Обучение...")
model.fit(X_train, X_train, epochs=15, batch_size=64,
          validation_data=(X_val, X_val), verbose=1)

# ---------- Оценка ----------
mse_val = np.mean((model.predict(X_val) - X_val) ** 2, axis=(1, 2))
print(f"MSE на валидации: mean={mse_val.mean():.4f}  p99={np.percentile(mse_val, 99):.4f}")

# ---------- Конвертация в TFLite ----------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
out_path = "app/src/main/assets/autoencoder.tflite"
import os
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "wb") as f:
    f.write(tflite_model)
print(f"Сохранено: {out_path}  ({len(tflite_model)} байт)")
