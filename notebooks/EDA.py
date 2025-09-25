import os
import librosa
import matplotlib.pyplot as plt
import librosa.display
import numpy as np
import soundfile as sf

#===== EDA =====#

# Caminhos principais
train_clean_path = "/home/nicole/Documents/Program/voicebank-demand/DS_10283_1942/clean_trainset_wav"
train_noisy_path = "/home/nicole/Documents/Program/voicebank-demand/DS_10283_1942/noisy_trainset_wav"
test_clean_path  = "/home/nicole/Documents/Program/voicebank-demand/DS_10283_1942/clean_testset_wav"
test_noisy_path  = "/home/nicole/Documents/Program/voicebank-demand/DS_10283_1942/noisy_testset_wav"

# Contar ficheiros
print("Train clean files:", len(os.listdir(train_clean_path)))
print("Train noisy files:", len(os.listdir(train_noisy_path)))
print("Test clean files:", len(os.listdir(test_clean_path)))
print("Test noisy files:", len(os.listdir(test_noisy_path)))

# Ver duração média de um ficheiro
y, sr = librosa.load(os.path.join(train_clean_path, os.listdir(train_clean_path)[0]), sr=None)
print("Taxa de amostragem:", sr)
print("Duração média (s):", librosa.get_duration(y=y, sr=sr))


file_name = os.listdir(train_clean_path)[0]

y_clean, sr = librosa.load(os.path.join(train_clean_path, file_name), sr=None)
y_noisy, sr = librosa.load(os.path.join(train_noisy_path, file_name), sr=None)

# Forma de onda
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
librosa.display.waveshow(y_clean, sr=sr)
plt.title("Clean speech")
plt.subplot(1, 2, 2)
librosa.display.waveshow(y_noisy, sr=sr)
plt.title("Noisy speech")
plt.show()

# Espectrograma
plt.figure(figsize=(12, 4))
D_clean = librosa.amplitude_to_db(abs(librosa.stft(y_clean)), ref=np.max)
D_noisy = librosa.amplitude_to_db(abs(librosa.stft(y_noisy)), ref=np.max)

plt.subplot(1, 2, 1)
librosa.display.specshow(D_clean, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram - Clean")

plt.subplot(1, 2, 2)
librosa.display.specshow(D_noisy, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram - Noisy")
plt.show()


durations = []
for f in os.listdir(train_clean_path)[:100]:  # primeiros 100
    y, sr = librosa.load(os.path.join(train_clean_path, f), sr=None)
    durations.append(librosa.get_duration(y=y, sr=sr))

print("Duração média:", np.mean(durations))
print("Duração mínima:", np.min(durations))
print("Duração máxima:", np.max(durations))

# === Pasta de saída ===
out_root = "/home/nicole/Documents/Program/voicebank-demand/processed_16k"
os.makedirs(out_root, exist_ok=True)

out_dirs = {
    "train_clean": os.path.join(out_root, "train/clean"),
    "train_noisy": os.path.join(out_root, "train/noisy"),
    "test_clean":  os.path.join(out_root, "test/clean"),
    "test_noisy":  os.path.join(out_root, "test/noisy"),
}
for d in out_dirs.values():
    os.makedirs(d, exist_ok=True)

# === Funções auxiliares ===
def peak_normalize(y, peak=0.99, eps=1e-9):
    m = np.max(np.abs(y)) + eps
    return (y / m) * peak

def process_and_save(in_dir, out_dir, sr_out=16000):
    files = sorted([f for f in os.listdir(in_dir) if f.endswith(".wav")])
    for f in files:
        in_path = os.path.join(in_dir, f)
        out_path = os.path.join(out_dir, f)

        # carregar + ressamplar
        y, _ = librosa.load(in_path, sr=sr_out, mono=True)

        # normalizar pico
        y = peak_normalize(y)

        # guardar
        sf.write(out_path, y, sr_out, subtype="PCM_16")

# === Processamento ===
process_and_save(train_clean_path, out_dirs["train_clean"])
process_and_save(train_noisy_path, out_dirs["train_noisy"])
process_and_save(test_clean_path,  out_dirs["test_clean"])
process_and_save(test_noisy_path,  out_dirs["test_noisy"])

print("Pré-processamento concluído! Áudios salvos em:", out_root)

# === CONFIG STFT ===

#pega nos áudios em 16 kHz, extrai os espetrogramas de magnitude e guarda-os numa nova pasta de features para treino e teste

N_FFT = 512
WIN_LENGTH = 400   # ~25 ms
HOP_LENGTH = 160   # ~10 ms
WINDOW = "hann"

def stft_mag(y, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH, window=WINDOW):
    S = librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length, window=window)
    mag = np.abs(S).astype(np.float32)
    return mag

def process_features(clean_dir, noisy_dir, out_dir, sr=16000):
    os.makedirs(out_dir, exist_ok=True)

    clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith(".wav")])
    noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith(".wav")])

    # garante que só usamos ficheiros que existem nos dois lados
    common = sorted(set(clean_files) & set(noisy_files))

    for f in common:
        clean_path = os.path.join(clean_dir, f)
        noisy_path = os.path.join(noisy_dir, f)

        # carregar
        y_clean, _ = librosa.load(clean_path, sr=sr, mono=True)
        y_noisy, _ = librosa.load(noisy_path, sr=sr, mono=True)

        # alinhar tamanhos (corta para o menor)
        L = min(len(y_clean), len(y_noisy))
        y_clean, y_noisy = y_clean[:L], y_noisy[:L]

        # calcular STFT magnitude
        mag_clean = stft_mag(y_clean)
        mag_noisy = stft_mag(y_noisy)

        # guardar como npz
        out_path = os.path.join(out_dir, f.replace(".wav", ".npz"))
        np.savez_compressed(
            out_path,
            noisy_mag=mag_noisy,
            clean_mag=mag_clean,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH
        )

        print("Saved:", out_path)

# === Criar features para treino e teste ===
features_train = os.path.join(out_root, "train/features")
features_test  = os.path.join(out_root, "test/features")

process_features(out_dirs["train_clean"], out_dirs["train_noisy"], features_train)
process_features(out_dirs["test_clean"],  out_dirs["test_noisy"],  features_test)

print("Features criadas em:", out_root)

