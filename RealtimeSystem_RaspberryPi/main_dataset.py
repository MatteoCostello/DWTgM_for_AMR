import os
import time
# 强制 TensorFlow 使用旧版 Keras 行为
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import numpy as np
import RPi.GPIO as GPIO

import receivant as r
import preprocessing as p
import model_structure as m
import peripheral as peri


class_names = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

# 加载模型及权重
model = m.create_model()
model.load_weights('c3_pi.h5')
print('模型参数加载成功')

# 小波变换所用的核
with open('wave.npy', 'rb') as f:
    kernel = np.load(f)

# USRP信号接收
NUM_SAMPLES = 128
streamer = r.init_usrp()
print('USRP初始化成功')

# 1.3 屏幕初始化
lcd = peri.init_lcd()
peri.update_lcd(lcd, "Ready", 0.0)

number = 11
train_start = number * 1400
test_start = 33600 + number * 600

def main_control_loop():
    try:
        for i in range(train_start, train_start + 1400):
            iq_data = r.receive_fixed_length_signal(streamer, NUM_SAMPLES)

            if len(iq_data) != NUM_SAMPLES:
                iq_data = np.pad(iq_data, (NUM_SAMPLES - len(iq_data), 0), mode='constant',
                                 constant_values=(0, 0))

            # 经过复数连续小波变换及功率归一化的数据
            input_data = p.input_data(iq_data, kernel)

            # 更新屏幕
            peri.update_lcd_1(lcd, f'Collecting', i)
            print(f"Collecting: {i}")

            save_name = 'dataset/d' + str(i) + '.npy'
            with open(save_name, 'wb') as f:
                np.save(f, input_data)

        for i in range(test_start, test_start + 600):
            iq_data = r.receive_fixed_length_signal(streamer, NUM_SAMPLES)

            if len(iq_data) != NUM_SAMPLES:
                iq_data = np.pad(iq_data, (NUM_SAMPLES - len(iq_data), 0), mode='constant',
                                 constant_values=(0, 0))

            # 经过复数连续小波变换及功率归一化的数据
            input_data = p.input_data(iq_data, kernel)

            # 更新屏幕
            peri.update_lcd_1(lcd, f'Collecting', i)
            print(f"Collecting: {i}")

            save_name = 'dataset/d' + str(i) + '.npy'
            with open(save_name, 'wb') as f:
                np.save(f, input_data)

    except KeyboardInterrupt:
        pass

    finally:
        print("\n程序退出")
        if lcd:
            lcd.clear()
        GPIO.cleanup()

if __name__ == "__main__":
    main_control_loop()





