import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------------- 读取 ----------------
image_path = "captured_image_20251123_141104.jpg"
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("请确认 card.jpg 存在于当前目录！")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---------------- 预处理 ----------------
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, th = cv2.threshold(blur, 0, 255,
                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
kernel = np.ones((5, 5), np.uint8)
morph = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

# ---------------- 轮廓筛选 ----------------
contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
card_contours = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 5000:
        continue
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
    if len(approx) == 4:
        card_contours.append(cnt)

count = len(card_contours)

# ---------------- 绘制结果 ----------------
output = img.copy()
cv2.drawContours(output, card_contours, -1, (0, 255, 0), 4)

# ================= 过程可视化 =================
titles = ['original', 'gray', 'blur', 'th', 'morph', 'result']
images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
          gray,
          blur,
          th,
          morph,
          cv2.cvtColor(output, cv2.COLOR_BGR2RGB)]

plt.figure(figsize=(15, 5))
for i, (t, im) in enumerate(zip(titles, images)):
    plt.subplot(1, 6, i + 1)
    plt.imshow(im, cmap='gray' if i in {1, 2, 3, 4} else None)
    plt.title(t)
    plt.axis('off')
plt.suptitle(f'Detected Cards: {count}', fontsize=16)
plt.tight_layout()
plt.show()

print("Detected Cards:", count)