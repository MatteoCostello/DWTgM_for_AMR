import os
import time
import numpy as np
import RPi.GPIO as GPIO
from smbus2 import SMBus


LCD_I2C_BUS = 1        # 树莓派 I2C 总线号 (通常为 1)
LCD_I2C_ADDR = 0x27    # 1602 适配板（PCF8574）的 I2C 地址，最常见的是 0x27 或 0x3f
LCD_COLS = 16          # 16 列
LCD_ROWS = 2           # 2 行


# ========================= 轻量级 LCD 驱动类 (新增) =========================
class LCD1602:
    def __init__(self, addr=0x27, bus=1):
        self.addr = addr
        self.bus = SMBus(bus)
        self.LCD_WIDTH = 16  # 每行字符数
        self.ENABLE = 0b00000100  # Enable bit
        self.TIMING = 0.0005  # 这里的延时很关键，Pi 5 速度快，需要适当延时

        # 初始化序列 (1602 标准初始化)
        self.lcd_byte(0x33, 0)  # 初始化
        self.lcd_byte(0x32, 0)  # 初始化
        self.lcd_byte(0x06, 0)  # 光标移动设置
        self.lcd_byte(0x0C, 0)  # 开显示，关光标
        self.lcd_byte(0x28, 0)  # 4位数据模式，2行显示
        self.lcd_byte(0x01, 0)  # 清屏
        time.sleep(self.TIMING)

    def lcd_byte(self, bits, mode):
        # mode = 0: 命令
        # mode = 1: 字符数据
        bits_high = mode | (bits & 0xF0) | 0x08  # 0x08 是背光控制位 (BL)
        bits_low = mode | ((bits << 4) & 0xF0) | 0x08

        # 发送高四位
        self.bus.write_byte(self.addr, bits_high)
        self.lcd_toggle_enable(bits_high)

        # 发送低四位
        self.bus.write_byte(self.addr, bits_low)
        self.lcd_toggle_enable(bits_low)

    def lcd_toggle_enable(self, bits):
        time.sleep(self.TIMING)
        self.bus.write_byte(self.addr, (bits | self.ENABLE))
        time.sleep(self.TIMING)
        self.bus.write_byte(self.addr, (bits & ~self.ENABLE))
        time.sleep(self.TIMING)

    def write_string(self, message, line):
        # line 1 = 0x80, line 2 = 0xC0
        line = 0x80 if line == 1 else 0xC0
        self.lcd_byte(line, 0)

        # 填充或截断到 16 字符
        message = message.ljust(self.LCD_WIDTH, " ")

        for i in range(self.LCD_WIDTH):
            self.lcd_byte(ord(message[i]), 1)

    def clear(self):
        self.lcd_byte(0x01, 0)


# ========================= 初始化函数 =========================

def init_lcd():
    """初始化 I2C 1602 屏幕 (使用新类)"""
    print(f"正在初始化 1602 屏幕 (Addr: 27)...")
    try:
        # 直接实例化我们上面写的类
        lcd = LCD1602(addr=0x27, bus=1)
        lcd.clear()
        print(f"LCD 初始化成功")
        return lcd
    except Exception as e:
        print(f"LCD 初始化失败: {e}")
        return None


def update_lcd(lcd, result_str, confidence):
    """更新 1602 屏幕显示内容"""
    if lcd is None:
        return

    confidence = np.array(confidence * 100).astype(int)

    # 第一行：状态和类型
    # 1602 只能显示 16 个字符
    line1 = f"MOD: {result_str}"
    lcd.write_string(line1, 1)

    # 第二行：频率和置信度
    line2 = f"CFD:{confidence}%"
    lcd.write_string(line2, 2)


def update_lcd_1(lcd, result_str, confidence):
    """更新 1602 屏幕显示内容"""
    if lcd is None:
        return

    # 第一行：状态和类型
    # 1602 只能显示 16 个字符
    line1 = result_str
    lcd.write_string(line1, 1)

    # 第二行：频率和置信度
    line2 = f"CURRENT:{confidence}"
    lcd.write_string(line2, 2)






