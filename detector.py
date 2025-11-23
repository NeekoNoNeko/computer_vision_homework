import cv2
import numpy as np
import matplotlib.pyplot as plt

def detect_cards(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    morph = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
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
    output = img.copy()
    cv2.drawContours(output, card_contours, -1, (0, 255, 0), 4)
    return output, len(card_contours)

if __name__ == "__main__":
    # 图片识别流程
    image_path = "card.jpg"
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("请确认 card.jpg 存在于当前目录！")
    output, count = detect_cards(img)
    print("Detected Cards (Image):", count)
    # 视频识别流程
    cap = cv2.VideoCapture(0)  # 0为摄像头，可改为视频文件路径
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        output, count = detect_cards(frame)
        cv2.putText(output, f"Detected Cards: {count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.imshow('Card Detection', output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()