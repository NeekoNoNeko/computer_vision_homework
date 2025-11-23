import cv2
import numpy as np
import tkinter as tk
from tkinter import Label, Button, Frame
from PIL import Image, ImageTk
from detector import detect_cards

def resize_and_pad(img, size, pad_color=0):
    h, w = img.shape[:2]
    sh, sw = size

    # 保持宽高比
    if h > sh or w > sw:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_CUBIC

    aspect = w / h
    if aspect > sw / sh:
        new_w = sw
        new_h = np.round(new_w / aspect).astype(int)
        pad_vert = (sh - new_h) / 2
        pad_top, pad_bot = np.floor(pad_vert).astype(int), np.ceil(pad_vert).astype(int)
        pad_left, pad_right = 0, 0
    else:
        new_h = sh
        new_w = np.round(new_h * aspect).astype(int)
        pad_horz = (sw - new_w) / 2
        pad_left, pad_right = np.floor(pad_horz).astype(int), np.ceil(pad_horz).astype(int)
        pad_top, pad_bot = 0, 0

    # 缩放图像
    scaled_img = cv2.resize(img, (new_w, new_h), interpolation=interp)

    # 添加黑边
    padded_img = cv2.copyMakeBorder(scaled_img, pad_top, pad_bot, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=[pad_color, pad_color, pad_color])

    return padded_img

class CardDetectorApp:
    def __init__(self, window):
        self.window = window
        self.window.title("卡片检测系统")
        self.window.geometry("950x600")
        self.running = False
        self.cap = None
        self.frame = None
        self.result_img = None
        self.card_count = 0

        # 顶部标题
        self.label_title = Label(window, text="卡片检测系统", font=("Arial", 22))
        self.label_title.pack(side=tk.TOP, pady=10)

        # 底部按钮区
        btn_frame = Frame(window)
        btn_frame.pack(side=tk.BOTTOM, pady=20)
        self.btn_start = Button(btn_frame, text="开始检测", command=self.start_detection, width=14, font=("Arial", 12))
        self.btn_start.pack(side=tk.LEFT, padx=15)
        self.btn_stop = Button(btn_frame, text="停止检测", command=self.stop_detection, width=14, font=("Arial", 12))
        self.btn_stop.pack(side=tk.LEFT, padx=15)
        self.btn_save = Button(btn_frame, text="保存结果", command=self.save_result, width=14, font=("Arial", 12))
        self.btn_save.pack(side=tk.LEFT, padx=15)
        self.btn_exit = Button(btn_frame, text="退出", command=self.exit_app, width=14, font=("Arial", 12))
        self.btn_exit.pack(side=tk.LEFT, padx=15)

        self.label_count = Label(btn_frame, text="检测到卡片数量：0", font=("Arial", 16), fg="#007700")
        self.label_count.pack(side=tk.LEFT, padx=15)

        # 中间主区域
        main_frame = Frame(window)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        # 左侧原始画面
        left_frame = Frame(main_frame)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=10)
        Label(left_frame, text="原始画面", font=("Arial", 14)).pack(pady=6)
        self.label_video = Label(left_frame, bg="#e0e0e0")
        self.label_video.pack(expand=True, fill=tk.BOTH)

        # 右侧检测结果
        right_frame = Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=10)
        Label(right_frame, text="检测结果", font=("Arial", 14)).pack(pady=6)
        self.label_result = Label(right_frame, bg="#e0e0e0")
        self.label_result.pack(expand=True, fill=tk.BOTH)

    def start_detection(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.update_frame()

    def stop_detection(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None

    def save_result(self):
        if self.result_img is not None:
            cv2.imwrite("card_detect_result.jpg", self.result_img)

    def exit_app(self):
        self.stop_detection()
        self.window.destroy()

    def update_frame(self):
        if self.running and self.cap:
            ret, frame = self.cap.read()
            if ret:
                # 获取Label的实际大小以进行缩放
                w_video, h_video = self.label_video.winfo_width(), self.label_video.winfo_height()
                w_result, h_result = self.label_result.winfo_width(), self.label_result.winfo_height()
                if w_video > 1 and h_video > 1 and w_result > 1 and h_result > 1:
                    self.frame = frame
                    result_img, count = detect_cards(frame)
                    self.result_img = result_img
                    self.card_count = count

                    # 保持比例缩放并填充
                    padded_frame = resize_and_pad(frame, (w_video, h_video))
                    padded_result = resize_and_pad(result_img, (w_result, h_result))

                    # OpenCV BGR to RGB
                    img_rgb = cv2.cvtColor(padded_frame, cv2.COLOR_BGR2RGB)
                    result_rgb = cv2.cvtColor(padded_result, cv2.COLOR_BGR2RGB)

                    img_pil = Image.fromarray(img_rgb)
                    result_pil = Image.fromarray(result_rgb)

                    img_tk = ImageTk.PhotoImage(img_pil)
                    result_tk = ImageTk.PhotoImage(result_pil)

                    self.label_video.config(image=img_tk)
                    self.label_video.image = img_tk
                    self.label_result.config(image=result_tk)
                    self.label_result.image = result_tk
                    self.label_count.config(text=f"检测到卡片数量：{count}")
            self.window.after(10, self.update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = CardDetectorApp(root)
    root.mainloop()