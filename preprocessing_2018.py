import numpy as np

##### 复数连续小波变换 #####
# 小波窗生成(该部分已保存为npy格式文件，节省计算量)
def wave_table(sampling_rate, frequency_range, frequency_num):
    lower, upper = frequency_range
    frequency_list = np.geomspace(lower, upper, frequency_num, endpoint=True)
    time = np.linspace(-1024, 1023, 2048, endpoint=True, dtype=np.float32) * sampling_rate  # 1024
    wave_table = np.zeros((frequency_num, 2048), dtype=np.complex64)
    for i in range(frequency_num):
        frequency = frequency_list[i]
        wave = np.exp(2 * np.pi * frequency * time * 1j) * np.exp(-0.75 * (time * frequency) ** 2) * np.sqrt(frequency)  # sigma = 3分之根号下6
        wave_table[i] = wave

    return wave_table


# 可变sigma
def wave_table_1(sampling_rate, frequency_range, frequency_num, sigma):
    lower, upper = frequency_range
    frequency_list = np.geomspace(lower, upper, frequency_num, endpoint=True)
    time = np.linspace(-1024, 1023, 2048, endpoint=True, dtype=np.float32) * sampling_rate  # 1024
    wave_table = np.zeros((frequency_num, 2048), dtype=np.complex64)
    for i in range(frequency_num):
        frequency = frequency_list[i]
        wave = np.exp(2 * np.pi * frequency * time * 1j) * np.exp(-0.5 * (time * frequency / sigma) ** 2) * np.sqrt(frequency)  # sigma = 3分之根号下6
        wave_table[i] = wave

    return wave_table


# 变换部分
def wavelet_transform_realtime(complex_data, wavelet_core):
    complex_data = np.repeat(np.expand_dims(complex_data, axis=0), 32, axis=0)
    result = np.zeros((32, 1024), dtype=np.complex64)
    for i in range(1024):
        core_needed = wavelet_core[:, 1024 - i:2048 - i]
        result[:, i] = np.sum(complex_data * core_needed, axis=1)
    result = np.abs(result)

    # 放缩部分
    max = np.max(result)
    min = np.min(result)
    result = (result - min) / (max - min)

    return result


# 功率归一化及形状转换
def power_norm(complex_data):
    power = np.sqrt(np.sum(np.abs(complex_data) ** 2) / 1024)
    complex_data = complex_data / power

    # 形状转换
    real = np.expand_dims(np.real(complex_data), axis=0)
    imag = np.expand_dims(np.imag(complex_data), axis=0)
    data = np.concatenate((real, imag), axis=0)

    return data




