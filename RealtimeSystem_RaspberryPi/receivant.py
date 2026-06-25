import numpy as np
import uhd

# ================= USRP 配置区域 =================
USRP_FREQ = 950e6      # 900 MHz (或您选择的其他干净频率)
USRP_RATE = 500e3      # 500 kHz 采样率 (匹配 RML 数据集带宽)
USRP_GAIN = 40         # 40 dB 增益 (从这个中等增益开始调试)


def init_usrp():
    print("正在初始化 USRP...")
    # 1. 发现设备 (可以手动指定 usrp 地址，例如 addr="addr=192.168.10.2")
    usrp = uhd.usrp.MultiUSRP("")

    # 2. 设置设备参数 (频率、采样率、增益)
    usrp.set_rx_rate(USRP_RATE)
    usrp.set_rx_freq(uhd.types.TuneRequest(USRP_FREQ))
    usrp.set_rx_gain(USRP_GAIN)

    # 3. 创建流参数 (fc32 = Complex Float 32 - 复数单精度浮点数)
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    streamer = usrp.get_rx_stream(st_args)

    return streamer


def receive_fixed_length_signal(streamer, num_samples):
    """
    从 USRP 接收指定长度（num_samples）的 IQ 信号。
    """

    # 1. 创建接收缓冲区 (NumPy 数组)
    # 必须预先分配内存。dtype=np.complex64 是 UHD 的标准格式 (复数浮点数)
    rx_buffer = np.zeros(num_samples, dtype=np.complex64)

    # 2. 创建流控制命令 (Stream Command)
    # num_done 模式：请求 exactly num_samples 个点，然后停止
    stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
    stream_cmd.num_samps = num_samples  # 指定本次流的长度
    stream_cmd.stream_now = True  # 立即开始

    # 3. 发起流请求
    streamer.issue_stream_cmd(stream_cmd)

    # 4. 接收数据
    metadata = uhd.types.RXMetadata()

    # 接收数据到预分配的 rx_buffer 中
    samples_received = streamer.recv(rx_buffer, metadata)

    # 5. 检查接收状态
    if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
        print(f"USRP 接收错误: {metadata.strerror()}")
        return None

    if samples_received != num_samples:
        # 如果实际接收的样本数小于请求的样本数，可能发生欠载
        print(f"Warning: Expected {num_samples} samples, but received {samples_received}.")

    return rx_buffer





