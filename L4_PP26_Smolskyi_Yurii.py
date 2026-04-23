import numpy as np
import matplotlib.pyplot as plt
import csv

# Базові параметри
variant = 21  # Для 22 варіанту (індексація з 0)
sample_rate = 1000  # Гц
window_size = 100  # k - параметр (наприклад, 20)
fwhm = 100  # параметр ширини для фільтра Гауса (в мс)

# Читання даних
tasks = []
with open('noised_signal.csv', newline='', encoding='utf-8') as csvfile:
    reader = csv.reader(csvfile, delimiter=',')
    for row in reader:
        tasks.append(np.array(row, dtype=np.float64))

origs = []
with open('orig_signal.csv', newline='', encoding='utf-8') as csvfile:
    reader = csv.reader(csvfile, delimiter=',')
    for row in reader:
        origs.append(np.array(row, dtype=np.float64))

# Виділяю сигнал мого варіанту
signal = tasks[variant]
orig_signal = origs[variant]


# 1. Фільтр ковзного середнього
def mean_smooth(signal, window_size):
    k = window_size
    n = len(signal)
    filtsigMean = np.zeros(n)

    # Застосовуємо формулу ковзного середнього
    for i in range(k, n - k):
        # Беремо зріз від i-k до i+k включно і рахуємо середнє
        filtsigMean[i] = np.mean(signal[i - k: i + k + 1])

    return filtsigMean


# 2. Фільтр згладжування за Гаусом
def gaussian_smooth(signal, window_size, fwhm, sample_rate):
    k = window_size
    n = len(signal)
    filtsigGauss = np.zeros(n)

    # Створення вікна Гауса
    gtime = 1000 * np.arange(-k, k + 1) / sample_rate
    gauswin = np.exp(-(4 * np.log(2) * gtime ** 2) / fwhm ** 2)
    gauswin = gauswin / np.sum(gauswin)  # Нормування

    # Застосування фільтра Гауса
    for i in range(k, n - k):
        # Перемножуємо значення сигналу на коефіцієнти Гауса та сумуємо
        filtsigGauss[i] = np.sum(signal[i - k: i + k + 1] * gauswin)

    return filtsigGauss


# Застосовую фільтри
filtsigMean = mean_smooth(signal, window_size)
filtsigGauss = gaussian_smooth(signal, window_size, fwhm, sample_rate)

# 3. Візуалізація результатів
plt.figure(figsize=(14, 8))

# Графік 1: Ковзне середнє
plt.subplot(2, 1, 1)
plt.plot(signal, label='Noised Signal', color='lightgray')
plt.plot(orig_signal, label='Original Signal', color='blue', alpha=0.7)
plt.plot(filtsigMean, label=f'Mean Filtered (k={window_size})', color='red')
plt.legend()
plt.title('Згладжування методом ковзного середнього')
plt.ylabel('Амплітуда')

# Графік 2: Фільтр Гауса
plt.subplot(2, 1, 2)
plt.plot(signal, label='Noised Signal', color='lightgray')
plt.plot(orig_signal, label='Original Signal', color='blue', alpha=0.7)
plt.plot(filtsigGauss, label=f'Gauss Filtered (fwhm={fwhm})', color='green')
plt.legend()
plt.title('Згладжування за Гаусом')
plt.xlabel('Час (відліки)')
plt.ylabel('Амплітуда')

plt.tight_layout()
plt.show()