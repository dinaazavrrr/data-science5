import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from PIL import Image, ImageEnhance
import urllib.request
import io

# ГРУПА 1: Кластеризація вхідних даних (K-Means)
def ml_data_clustering():
    print("ГРУПА 1: Машинне навчання")
    
    # Генерація модельних даних (наприклад, 4 скупчення даних)
    X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=0.60, random_state=0)
    
    # Навчання моделі K-Means
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    kmeans.fit(X)
    y_kmeans = kmeans.predict(X)
    
    # Візуалізація результатів
    plt.figure(figsize=(8, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=30, cmap='viridis')
    
    # Відображення центрів кластерів
    centers = kmeans.cluster_centers_
    plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.75, marker='X', label='Центри кластерів')
    plt.title("ML: Кластеризація даних методом K-Means")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()
    
    print("Кластеризацію числових даних успішно завершено. Знайдено 4 центри.\n")


# ГРУПА 2: Computer Vision - Кластеризація кольорів на зображенні
def cv_image_color_clustering():
    print("ГРУПА 2: Computer Vision")
    
    # Вказуємо назву файлу, який лежить у тій самій папці, що і скрипт
    image_path = "dog.jpeg" 
    
    try:
        # Відкриваємо локальне зображення
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Помилка завантаження фото: {e}")
        print(f"Переконайся, що файл '{image_path}' лежить у папці data-science5!")
        return

    # Покращення якості зображення: підвищення контрасту
    enhancer = ImageEnhance.Contrast(img)
    img_enhanced = enhancer.enhance(1.5)
    
    # Перетворення зображення у масив даних (пікселів)
    img_array = np.array(img_enhanced)
    # Зміна форми для K-Means: (кількість_пікселів, 3_кольори_RGB)
    pixels = img_array.reshape(-1, 3)
    
    # Навчання моделі K-Means для виділення 3 основних кольорів
    n_colors = 3
    print(f"Запуск K-Means для пошуку {n_colors} домінуючих кольорів...")
    kmeans = KMeans(n_clusters=n_colors, n_init=5, random_state=42)
    kmeans.fit(pixels)
    
    # Заміна кожного пікселя на колір його центру кластера
    new_pixels = kmeans.cluster_centers_[kmeans.labels_]
    new_pixels = np.clip(new_pixels.astype('uint8'), 0, 255)
    
    # Відновлення форми зображення
    segmented_img = new_pixels.reshape(img_array.shape)
    
    # Візуалізація: Оригінал vs Кластеризоване
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    
    ax[0].imshow(img)
    ax[0].set_title('Оригінальне зображення')
    ax[0].axis('off')
    
    ax[1].imshow(segmented_img)
    ax[1].set_title(f'Кластеризація (K-Means, K={n_colors})')
    ax[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("Сегментацію зображення успішно завершено.")

if __name__ == '__main__':
    ml_data_clustering()
    cv_image_color_clustering()