# %%
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# %%
# Zadanie 1
def generate_signal(f, Fs):
    dt = 1 / Fs
    t = np.arange(0, 1, dt)
    s = np.sin(2 * np.pi * f * t)
    return t, s

# %%
# Zadanie 2
f_signal = 10
Fs_list = [20, 21, 30, 45, 50, 100, 150, 200, 250, 1000]

plt.figure(figsize=(15, 12))
for i, Fs in enumerate(Fs_list):
    t, s = generate_signal(f_signal, Fs)
    plt.subplot(5, 2, i + 1)
    plt.plot(t, s, '.-')
    plt.title(f"Fs = {Fs} Hz")
    plt.xlabel("czas [s]")
    plt.grid(True)
plt.tight_layout()
plt.show()

# %%
# Zadanie 3
t_ref, s_ref = generate_signal(f_signal, 1000)
t_samp, s_samp = generate_signal(f_signal, 20)

plt.figure(figsize=(8, 4))
plt.plot(t_ref, s_ref, label="Sygnal referencyjny (Fs=1000 Hz)")
plt.plot(t_samp, s_samp, marker='o', linestyle='-', color='orange', label="Sygnal probkowany (Fs=20 Hz)")
plt.xlabel("czas [s]")
plt.tight_layout()
plt.legend()
plt.grid(True)
plt.show()

# Odpowiedzi na pytania:
# 1. Twierdzenie Nyquista-Shannona.
# 2. Aliasing.

# %%
# Zadanie 4
img = np.array(Image.open('photo.png'))
print("Zadanie 4:")
print("Liczba wymiarow (ndim):", img.ndim)
print("Ksztalt macierzy (shape):", img.shape)

#3 dla RGB, 4 dla RGBA, 1 dla skali szarosci
if img.ndim == 3:
    kanaly = img.shape[2]
else:
    kanaly = 1
if img.ndim == 3:
    kanaly = img.shape[2]
else:
    kanaly = 1
print("Liczba kanalow:", kanaly)

plt.figure()
plt.imshow(img)
plt.title("Oryginalny obraz")
plt.axis('off')
plt.show()

# %%
# Zadanie 5
R = img[:, :, 0].astype(float)
G = img[:, :, 1].astype(float)
B = img[:, :, 2].astype(float)

gray_mean = (R + G + B) / 3
gray_lightness = (np.maximum(np.maximum(R, G), B) + np.minimum(np.minimum(R, G), B)) / 2
gray_luminosity = 0.21 * R + 0.72 * G + 0.07 * B

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(gray_mean, cmap='gray', vmin=0, vmax=255)
axes[0].set_title("Srednia")

axes[1].imshow(gray_lightness, cmap='gray', vmin=0, vmax=255)
axes[1].set_title("Jasnosc")

axes[2].imshow(gray_luminosity, cmap='gray', vmin=0, vmax=255)
axes[2].set_title("Luminancja")
plt.show()

# %%
# Zadanie 6
fig, axes = plt.subplots(3, 2, figsize=(12, 10))
methods = [gray_mean, gray_lightness, gray_luminosity]
titles = ["Srednia", "Jasnosc", "Luminancja"]

print("\nPrzedzialy histogramow (16):")
for i, method_img in enumerate(methods):
    axes[i, 0].hist(method_img.flatten(), bins=256, range=(0, 255), color='gray')
    axes[i, 0].set_title(f"{titles[i]} - 256 poziomow")

    counts, edges = np.histogram(method_img.flatten(), bins=16, range=(0, 255))
    axes[i, 1].hist(method_img.flatten(), bins=16, range=(0, 255), color='blue', edgecolor='black')
    axes[i, 1].set_title(f"{titles[i]} - 16 poziomow")
    print(f"{titles[i]} przedzialy: {edges}")

plt.tight_layout()
plt.show()

# %%
# Zadanie 7
obraz = gray_luminosity.copy()

counts, edges = np.histogram(obraz.flatten(), bins=16, range=(0, 255))
srodki = (edges[:-1] + edges[1:]) / 2

indeksy = np.digitize(obraz.flatten(), edges) - 1
indeksy = np.clip(indeksy, 0, len(srodki) - 1)
obraz_q = srodki[indeksy].reshape(obraz.shape)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(obraz, cmap='gray', vmin=0, vmax=255)
axes[0].set_title("Oryginal (Luminancja)")
axes[0].axis('off')

axes[1].imshow(obraz_q, cmap='gray', vmin=0, vmax=255)
axes[1].set_title("Skwantyzowany (16 poziomow)")
axes[1].axis('off')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(obraz.flatten(), bins=256, range=(0, 255), color='gray')
axes[0].set_title("Histogram - Oryginal")

axes[1].hist(obraz_q.flatten(), bins=256, range=(0, 255), color='blue')
axes[1].set_title("Histogram - Skwantyzowany")
plt.show()

# %%
# Zadanie 8
gradient = np.tile(np.linspace(100, 200, 300, dtype=np.uint8), (300, 1))
obraz_grad = gradient.copy()
obraz_grad[100:200, 100:200] = 30
Image.fromarray(obraz_grad).save('gradient_obiekt.png')

obraz_testowy = np.array(Image.open('gradient_obiekt.png'))

if obraz_testowy.ndim == 3:
    R = obraz_testowy[:, :, 0].astype(float)
    G = obraz_testowy[:, :, 1].astype(float)
    B = obraz_testowy[:, :, 2].astype(float)
    obraz_szary = 0.21 * R + 0.72 * G + 0.07 * B
else:
    obraz_szary = obraz_testowy.astype(float)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(obraz_szary, cmap='gray', vmin=0, vmax=255)
axes[0].set_title("Obraz z gradientowym tlem")
axes[0].axis('off')

axes[1].hist(obraz_szary.flatten(), bins=256, range=(0, 255), color='gray')
axes[1].set_title("Histogram")
plt.show()

# %%
# Zadanie 9
prog_reczny = 200

obraz_uint8 = obraz_szary.astype(np.uint8)
prog_otsu, _ = cv2.threshold(obraz_uint8, 0, 255,
                              cv2.THRESH_BINARY 
                              + cv2.THRESH_OTSU)

print(f"Prog reczny: {prog_reczny}")
print(f"Prog Otsu: {prog_otsu}")

plt.figure(figsize=(8, 4))
plt.hist(obraz_szary.flatten(), bins=256, range=(0, 255), color='gray')
plt.axvline(x=prog_reczny, color='blue', linestyle='--', label=f'Prog reczny ({prog_reczny})')
plt.axvline(x=prog_otsu, color='red', linestyle='-', label=f'Prog Otsu ({prog_otsu})')
plt.title("Histogram z wyznaczonymi progami")
plt.legend()
plt.show()

# %%
# Zadanie 10
bin_reczny = (obraz_szary < prog_reczny).astype(np.uint8)
bin_otsu = (obraz_szary < prog_otsu).astype(np.uint8)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(obraz_szary, cmap='gray', vmin=0, vmax=255)
axes[0].set_title("Oryginalny w skali szarosci")
axes[0].axis('off')

axes[1].imshow(bin_reczny, cmap='gray', vmin=0, vmax=1)
axes[1].set_title("Binaryzacja - Prog reczny")
axes[1].axis('off')

axes[2].imshow(bin_otsu, cmap='gray', vmin=0, vmax=1)
axes[2].set_title("Binaryzacja - Metoda Otsu")
axes[2].axis('off')

plt.tight_layout()
plt.show()


