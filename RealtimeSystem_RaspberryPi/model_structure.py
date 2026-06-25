import os
# 【关键】强制 TensorFlow 使用旧版 Keras 行为
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import tf_keras as keras           # 使用兼容包
import scipy.spatial.distance as spd
from scipy.stats import weibull_min
from tf_keras import layers, regularizers  # 从兼容包导入层
import numpy as np
import math


@keras.utils.register_keras_serializable(package="DSWTgM")
class MLPBlock(layers.Layer):
    def __init__(self, hidden_neuron, output_neuron, dropout_rate, hidden_activation='silu', output_activation=None,
                 name='fore', **kwargs):
        super().__init__(name=name, **kwargs)
        self.hidden_neuron = hidden_neuron
        self.output_neuron = output_neuron
        self.dropout_rate = dropout_rate
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.dropout1 = layers.Dropout(self.dropout_rate, name=f'{name}_d1')
        self.hidden = layers.Dense(units=self.hidden_neuron, activation=self.hidden_activation, use_bias=True,
                                   dtype=tf.float32, name=f'{name}_hidden',
                                   )
        self.output_layer = layers.Dense(units=self.output_neuron, activation=self.output_activation, use_bias=True,
                                         dtype=tf.float32, name=f'{name}_out')

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'hidden_neuron': self.hidden_neuron,
            'output_neuron': self.output_neuron,
            'dropout_rate': self.dropout_rate,
            'hidden_activation': self.hidden_activation,
            'output_activation': self.output_activation,
        })
        return config

    def call(self, data):
        x = self.hidden(data)
        x = self.dropout1(x)
        x = self.output_layer(x)

        return x

    def get_prunable_weights(self):
        return [self.hidden.kernel, self.hidden.bias,
                self.output_layer.kernel, self.output_layer.bias]


@keras.utils.register_keras_serializable(package="DSWTgM")
class InitialProcessing16(layers.Layer):
    def __init__(self, segments=16, dropout_rate=0, name="initial_process", **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments = segments
        self.dropout_rate = dropout_rate

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'segments': self.segments,
            'dropout_rate': self.dropout_rate
        })
        return config

    def call(self, data):
        # tf.random.set_seed(42)
        # random_numbers = tf.random.uniform(
        #     shape=[],
        #     minval=-64,
        #     maxval=64,
        #     dtype=tf.int32
        # )
        # data = tf.roll(data, random_numbers, axis=2)

        trans, iq = tf.split(data, [32, 2], axis=1)
        iq = tf.squeeze(iq, axis=3)
        iq = tf.concat(tf.split(tf.expand_dims(iq, axis=1), self.segments, axis=3), axis=1)
        iq = tf.squeeze(tf.concat(tf.split(iq, 2, axis=2), axis=3), axis=2)

        return trans, iq

    def get_prunable_weights(self):
        return []


"""
Mamba###################################################################################################################
"""


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaBlock(layers.Layer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MB', **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part
        self.trunk = self.segments_number // self.part

        # 计算所需矩阵
        self.A_log = tf.Variable(np.zeros((self.d_model, self.n_rank), dtype=np.float32), trainable=True,
                                 dtype=tf.float32, name=f"{name}_A_log")
        self.D = tf.Variable(np.ones((self.d_model, self.d_model), dtype=np.float32), trainable=True, dtype=tf.float32,
                             name=f"{name}_D")
        self.adjust = tf.Variable(np.ones((self.d_model, self.n_rank), dtype=np.float32), trainable=True,
                                  dtype=tf.float32, name=f"{name}_adjust")
        self.line = tf.Variable(np.zeros((self.segments_number,), dtype=np.float32), trainable=True,
                                dtype=tf.float32, name=f"{name}_line")
        self.column = tf.Variable(np.zeros((self.segments_number,), dtype=np.float32), trainable=True,
                                  dtype=tf.float32, name=f"{name}_column")

        # 神经网络层
        self.projection1 = layers.Dense(2 * self.d_model, activation=None, dtype=tf.float32, use_bias=True, name=f"{name}_p1")
        self.projection2 = layers.Dense(2 * self.n_rank, activation=None, dtype=tf.float32, use_bias=True, name=f"{name}_p2")

        self._trainable_weights = [self.A_log, self.D, self.adjust, self.line, self.column]

    def get_config(self):
        config = super().get_config()
        config.update({
            'segments_number': self.segments_number,
            'd_model': self.d_model,
            'n_rank': self.n_rank,
            'part': self.part
        })
        return config

    def call(self, data):
        # 投射
        data1 = self.projection1(data)
        data2 = self.projection2(data)
        delta, u = tf.split(data1, 2, axis=2)
        b, c = tf.split(data2, 2, axis=2)



        lna, b_bar = self.discretization(b, delta)

        y = self.parallel_selective_scan(u, lna, b_bar, c)

        return y

    def discretization(self, b, delta):
        a = tf.where(self.A_log >= 0, self.A_log + 1e-4, self.A_log - 1e-4)
        lna = tf.einsum('bld,dn->bldn', delta, a)
        # a_bar = tf.exp(lna)
        a_inv = 1 / a
        b_bar = tf.einsum('bldn, dn->bldn', (tf.exp(lna) - 1), a_inv) * tf.einsum('bld,bln->bldn', delta, b)

        return lna, b_bar

    def parallel_selective_scan(self, u, lna, b_bar, c):
        b_u = tf.reverse(tf.einsum('bldn, bld-> bldn', b_bar, u), [1])  # b l d n （倒序）
        b_u_pad = tf.pad(b_u, [[0, 0], [0, 1], [0, 0], [0, 0]],
                         mode='CONSTANT', constant_values=1)[:, 1:, :, :]  # b l d n（倒序）
        c = tf.reverse(c, [1])

        # auxiliary adjustment
        adjustment = tf.math.tanh(tf.einsum('l, a->la', self.column, self.line) * 2) * 1.2
        adjustment = tf.where(adjustment >= 0, adjustment + 1e-3, adjustment - 1e-3)  # l, l
        mask = tf.where(self.adjust >= 0, self.adjust + 1e-3, self.adjust - 1e-3)

        a_sequence = tf.pad(tf.cumsum(tf.reverse(lna, [1]), axis=1), [[0, 0], [1, 0], [0, 0], [0, 0]], mode='CONSTANT',
                            constant_values=0)  # b l + 1 d n

        a_matrix = (tf.repeat(tf.expand_dims(a_sequence[:, 1:, :, :], axis=1), self.trunk, axis=1) -
                    tf.repeat(tf.expand_dims(a_sequence[:, :self.trunk, :, :], axis=2), self.segments_number, axis=2))
        a_matrix = tf.clip_by_value(tf.experimental.numpy.triu(tf.transpose(a_matrix, [0, 3, 4, 1, 2])), -10, 10)
        a_matrix = tf.transpose(tf.experimental.numpy.triu(tf.exp(a_matrix) * adjustment[:self.trunk, :]),
                                [0, 3, 4, 1, 2])
        y = tf.einsum('ban, badn->bad', c[:, :self.trunk, :],
                      (mask * tf.einsum('baldn, bldn->badn', a_matrix, b_u_pad)))
        for i in range(1, self.part):
            a_matrix = (tf.repeat(tf.expand_dims(a_sequence[:, (self.trunk * i + 1):, :, :], axis=1), self.trunk,
                                  axis=1) -
                        tf.repeat(tf.expand_dims(a_sequence[:, (self.trunk * i):self.trunk * (i + 1), :, :], axis=2),
                                  (self.part - i) * self.trunk, axis=2))
            a_matrix = tf.clip_by_value(tf.experimental.numpy.triu(tf.transpose(a_matrix, [0, 3, 4, 1, 2])), -10, 10)
            a_matrix = tf.transpose(tf.experimental.numpy.triu(tf.exp(a_matrix) *
                                                               adjustment[(self.trunk * i):(self.trunk * (i + 1)),
                                                               (-(self.part - i) * self.trunk):]), [0, 3, 4, 1, 2])
            y_new = tf.einsum('ban, badn->bad', c[:, (self.trunk * i):(self.trunk * (i + 1)), :],
                              (tf.einsum('baldn, bldn->badn', a_matrix,
                                         b_u_pad[:, (-(self.part - i) * self.trunk):, :, :])) * mask)
            y = tf.concat([y, y_new], axis=1)

        y = y + tf.einsum('bln, bldn-> bld', c, b_u) + tf.einsum('blk, kd->bld', tf.reverse(u, [1]), self.D)
        y = tf.reverse(y, [1])

        return y

    def get_prunable_weights(self):
        return [self.projection1.kernel, self.projection1.bias,
                self.projection2.kernel, self.projection2.bias]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaBlock_reverse(layers.Layer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MB', **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part
        self.trunk = self.segments_number // self.part

        # 计算所需矩阵
        self.A_log = tf.Variable(np.zeros((self.d_model, self.n_rank), dtype=np.float32), trainable=True,
                                 dtype=tf.float32, name=f"{name}_A_log")
        self.D = tf.Variable(np.ones((self.d_model, self.d_model), dtype=np.float32), trainable=True, dtype=tf.float32,
                             name=f"{name}_D")
        self.adjust = tf.Variable(np.ones((self.d_model, self.n_rank), dtype=np.float32), trainable=True,
                                  dtype=tf.float32, name=f"{name}_adjust")
        self.line = tf.Variable(np.zeros((self.segments_number,), dtype=np.float32), trainable=True,
                                dtype=tf.float32, name=f"{name}_line")
        self.column = tf.Variable(np.zeros((self.segments_number,), dtype=np.float32), trainable=True,
                                  dtype=tf.float32, name=f"{name}_column")

        # 神经网络层
        self.projection1 = layers.Dense(2 * self.d_model, activation=None, dtype=tf.float32, use_bias=True, name=f"{name}_p1")
        self.projection2 = layers.Dense(2 * self.n_rank, activation=None, dtype=tf.float32, use_bias=True, name=f"{name}_p2")

        self._trainable_weights = [self.A_log, self.D, self.adjust, self.line, self.column]

    def get_config(self):
        config = super().get_config()
        config.update({
            'segments_number': self.segments_number,
            'd_model': self.d_model,
            'n_rank': self.n_rank,
            'part': self.part
        })
        return config

    def call(self, data):
        # 调转顺序
        data = tf.reverse(data, [1])

        # 投射
        data1 = self.projection1(data)
        data2 = self.projection2(data)
        delta, u = tf.split(data1, 2, axis=2)
        b, c = tf.split(data2, 2, axis=2)

        lna, b_bar = self.discretization(b, delta)

        y = self.parallel_selective_scan(u, lna, b_bar, c)

        y = tf.reverse(y, [1])

        return y

    def discretization(self, b, delta):
        a = tf.where(self.A_log >= 0, self.A_log + 1e-4, self.A_log - 1e-4)
        lna = tf.einsum('bld,dn->bldn', delta, a)
        a_inv = 1 / a
        b_bar = tf.einsum('bldn, dn->bldn', (tf.exp(lna) - 1), a_inv) * tf.einsum('bld,bln->bldn', delta, b)

        return lna, b_bar

    def parallel_selective_scan(self, u, lna, b_bar, c):
        b_u = tf.reverse(tf.einsum('bldn, bld-> bldn', b_bar, u), [1])  # b l d n （倒序）
        b_u_pad = tf.pad(b_u, [[0, 0], [0, 1], [0, 0], [0, 0]],
                         mode='CONSTANT', constant_values=1)[:, 1:, :, :]  # b l d n（倒序）
        c = tf.reverse(c, [1])

        # auxiliary adjustment
        adjustment = tf.math.tanh(tf.einsum('l, a->la', self.column, self.line) * 2) * 1.2
        adjustment = tf.where(adjustment >= 0, adjustment + 1e-3, adjustment - 1e-3)  # l, l
        mask = tf.where(self.adjust >= 0, self.adjust + 1e-3, self.adjust - 1e-3)

        a_sequence = tf.pad(tf.cumsum(tf.reverse(lna, [1]), axis=1), [[0, 0], [1, 0], [0, 0], [0, 0]], mode='CONSTANT',
                            constant_values=0)  # b l + 1 d n

        a_matrix = (tf.repeat(tf.expand_dims(a_sequence[:, 1:, :, :], axis=1), self.trunk, axis=1) -
                    tf.repeat(tf.expand_dims(a_sequence[:, :self.trunk, :, :], axis=2), self.segments_number, axis=2))
        a_matrix = tf.clip_by_value(tf.experimental.numpy.triu(tf.transpose(a_matrix, [0, 3, 4, 1, 2])), -10, 10)
        a_matrix = tf.transpose(tf.experimental.numpy.triu(tf.exp(a_matrix) * adjustment[:self.trunk, :]),
                                [0, 3, 4, 1, 2])
        y = tf.einsum('ban, badn->bad', c[:, :self.trunk, :],
                      (mask * tf.einsum('baldn, bldn->badn', a_matrix, b_u_pad)))
        for i in range(1, self.part):
            a_matrix = (tf.repeat(tf.expand_dims(a_sequence[:, (self.trunk * i + 1):, :, :], axis=1), self.trunk,
                                  axis=1) -
                        tf.repeat(tf.expand_dims(a_sequence[:, (self.trunk * i):self.trunk * (i + 1), :, :], axis=2),
                                  (self.part - i) * self.trunk, axis=2))
            a_matrix = tf.clip_by_value(tf.experimental.numpy.triu(tf.transpose(a_matrix, [0, 3, 4, 1, 2])), -10, 10)
            a_matrix = tf.transpose(tf.experimental.numpy.triu(tf.exp(a_matrix) *
                                                               adjustment[(self.trunk * i):(self.trunk * (i + 1)),
                                                               (-(self.part - i) * self.trunk):]), [0, 3, 4, 1, 2])
            y_new = tf.einsum('ban, badn->bad', c[:, (self.trunk * i):(self.trunk * (i + 1)), :],
                              (tf.einsum('baldn, bldn->badn', a_matrix,
                                         b_u_pad[:, (-(self.part - i) * self.trunk):, :, :])) * mask)
            y = tf.concat([y, y_new], axis=1)

        y = y + tf.einsum('bln, bldn-> bld', c, b_u) + tf.einsum('blk, kd->bld', tf.reverse(u, [1]), self.D)
        y = tf.reverse(y, [1])

        return y

    def get_prunable_weights(self):
        return [self.projection1.kernel, self.projection1.bias,
                self.projection2.kernel, self.projection2.bias]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaPeripheral(layers.Layer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MamPeri', **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part

        # 神经网络层
        self.projection = layers.Dense(self.d_model, activation=None, dtype=tf.float32, name=f'{name}_p')
        self.projection1 = layers.Dense(self.d_model * 2, activation=None, dtype=tf.float32, name=f'{name}_p1')
        self.conv = layers.Conv1D(16, 2, activation='elu', strides=1, padding='causal', name=f'{name}_conv')
        self.mamba_sequence = MambaBlock(self.segments_number, d_model=self.d_model, n_rank=self.n_rank, part=self.part,
                                         name=f'{name}_mams')
        self.mamba_reverse = MambaBlock_reverse(self.segments_number, d_model=self.d_model, n_rank=self.n_rank,
                                                part=self.part, name=f'{name}_mamr')
        self.norm = layers.LayerNormalization(axis=[2], epsilon=1e-6, dtype=tf.float32, name=f'{name}_norm')
        self.projection2 = layers.Dense(self.d_model, activation=None, dtype=tf.float32, name=f'{name}_p2')
        self.projection3 = layers.Dense(1, activation=None, dtype=tf.float32, name=f'{name}_p3')
        self.projection4 = layers.Dense(1, activation=None, dtype=tf.float32, name=f'{name}_p4')

    def get_config(self):
        config = super().get_config()
        config.update({
            'segments_number': self.segments_number,
            'd_model': self.d_model,
            'n_rank': self.n_rank,
            'part': self.part
        })
        return config

    def call(self, data):
        data = self.projection(data)
        x = self.norm(data)
        x = self.projection1(x)
        x, res = tf.split(x, 2, axis=2)

        x = self.conv(x)
        res = tf.nn.elu(res)

        sequence = tf.expand_dims(self.mamba_sequence(x), axis=3)
        reversal = tf.expand_dims(self.mamba_reverse(x), axis=3)

        x = self.projection3(sequence) + self.projection4(reversal)
        x = tf.squeeze(x, axis=3)
        x = x * res  # b s 16

        x = self.projection2(x)
        x = x + data

        return x

    def get_prunable_weights(self):
        return [self.projection.kernel, self.projection.bias,
                self.projection1.kernel, self.projection1.bias,
                self.projection2.kernel, self.projection2.bias,
                self.projection3.kernel, self.projection3.bias,
                self.projection4.kernel, self.projection4.bias,
                self.conv.kernel, self.conv.bias,
                self.mamba_sequence.projection1.kernel, self.mamba_sequence.projection1.bias,
                self.mamba_sequence.projection2.kernel, self.mamba_sequence.projection2.bias,
                self.mamba_reverse.projection1.kernel, self.mamba_reverse.projection1.bias,
                self.mamba_reverse.projection2.kernel, self.mamba_reverse.projection2.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MamToImage(layers.Layer):
    def __init__(self, height, width, mam_seg, d_model=8, name='toi', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.mam_seg = mam_seg
        self.d_model = d_model
        self.perpendicular = self.height // 8
        self.horizontal = self.width // 8
        self.ration = self.mam_seg // self.horizontal

        self.mam_projection = layers.Dense(64 * self.perpendicular, activation=None, dtype=tf.float32, name=f"{name}_mp")

    def get_config(self):
        config = super().get_config()
        config.update({
            'height': self.height,
            'width': self.width,
            'mam_seg': self.mam_seg,
            'd_model': self.d_model
        })
        return config

    def call(self, mam):
        mam = tf.reshape(mam, (-1, self.horizontal, self.ration * self.d_model))
        mam = self.mam_projection(mam)
        mam = tf.reshape(mam, (-1, self.horizontal, self.height, 8))
        mam = tf.concat(tf.split(mam, self.horizontal, axis=1), axis=3)
        mam = tf.expand_dims(tf.squeeze(mam, axis=1), axis=3)

        return mam

    def get_prunable_weights(self):
        return [
                self.mam_projection.kernel, self.mam_projection.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MamToV(layers.Layer):
    def __init__(self, height, width, heads_num, qkv_dim, dropout_rate=0, window_size=8, name='tov', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.heads_num = heads_num
        self.window_size = window_size
        self.qkv_dim = qkv_dim
        self.dropout_rate = dropout_rate
        self.patch_length = self.window_size ** 2
        self.window_number = self.height * self.width * 4 // self.patch_length

        self.single_head = layers.Dense(self.qkv_dim * 16, activation=None, dtype=tf.float32, name=f'{name}_sh')
        self.v_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim, activation=None, dtype=tf.float32, name=f'{name}_v')
        self.norm1 = layers.LayerNormalization(axis=[2], epsilon=1e-6, dtype=tf.float32, name=f'{name}_n1')

    def get_config(self):
        config = super().get_config()
        config.update({
            'height': self.height,
            'width': self.width,
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim,
            'window_size': self.window_size,
            'dropout_rate': self.dropout_rate,
        })
        return config

    def call(self, x):
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 0::2, 1::2, :]
        x2 = x[:, 1::2, 0::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = tf.concat([x0, x1, x2, x3], axis=1)

        x = tf.image.extract_patches(
            images=x,
            sizes=[1, self.window_size // 2, self.window_size // 2, 1],
            strides=[1, self.window_size // 2, self.window_size // 2, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )
        x = tf.reshape(x, (-1, self.window_number, self.patch_length // 4))  # b 4096 16
        x = self.norm1(x)
        x = tf.concat(tf.split(tf.expand_dims(self.single_head(x), axis=2), 16, axis=3), axis=2)  # b 4096 16 dim
        x = self.v_layer(x)  # b 4096 16 h*dim
        x = tf.concat(tf.split(x, (self.heads_num // 4), axis=3), axis=1)

        return x

    def get_prunable_weights(self):
        return [
                self.single_head.kernel, self.single_head.bias,
                self.v_layer.kernel, self.v_layer.bias,
                ]


"""
Transformer#############################################################################################################
"""

@keras.utils.register_keras_serializable(package="DSWTgM")
class AttentionComputation_vk(layers.Layer):
    def __init__(self, heads_num, qkv_dim, dropout_rate, name='A_Com', **kwargs):
        super().__init__(name=name, **kwargs)
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.dropout_rate = dropout_rate
        self.scaler_factor = 1 / math.sqrt(self.qkv_dim)

        # 神经网络层
        self.single_head = layers.Dense(16 * self.qkv_dim, activation=None, dtype=tf.float16, name=f'{name}_sh')
        self.qk_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim * 2, activation=None, dtype=tf.float16, name=f'{name}_qk')
        self.f1 = layers.Dense(1, activation=None, name=f'{name}_f1')
        self.f2 = layers.Dense(1, activation=None, name=f'{name}_f2')

    def get_config(self):
        config = super().get_config()
        config.update({
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim
        })
        return config

    def call(self, data, q):  # 输入数据形状b window_number*4 16
        data = tf.cast(data, tf.float16)
        x = tf.concat(tf.split(tf.expand_dims(self.single_head(data), axis=2), 16, axis=3), axis=2)  # b 4096 16 8
        vk = self.qk_layer(x)  # b 4096 16 24
        vk = tf.concat(tf.split(vk, self.heads_num // 4, axis=3), axis=1)  # b 8192 16 12
        vk = tf.cast(vk, tf.float32)
        v, k = tf.split(vk, 2, axis=3)  # b 8192 16 6
        scaled_attention = tf.einsum('bpek,bpak->bpea', q, k) * self.scaler_factor
        attention_weights = tf.nn.softmax(scaled_attention, axis=-1)  # b 8192 16 16
        attention = tf.matmul(attention_weights, v)  # b 8192 16 8

        # 将注意力矩阵还原为多头的形式
        attention = self.f1(attention)
        attention = tf.concat(tf.split(attention, self.heads_num // 4, axis=1), axis=3)  # b 4096 16 16

        attention = self.f2(attention)
        attention = tf.squeeze(attention, axis=3)  # b 4096 16

        return attention

    def get_prunable_weights(self):
        return [
                self.single_head.kernel, self.single_head.bias,
                self.qk_layer.kernel, self.qk_layer.bias,
                self.f1.kernel, self.f1.bias,
                self.f2.kernel, self.f2.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class DistributedWindowAttention8_vk(layers.Layer):
    def __init__(self, height, width, dropout_rate, heads_num=8, qkv_dim=6, merge=False, mlp_hidden=128, name='DWA8', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.dropout_rate = dropout_rate
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.merge = merge
        self.mlp_hidden = mlp_hidden
        self.window_size = 8
        self.patch_length = self.window_size ** 2
        self.window_number = self.height * self.width // self.patch_length
        self.divider = int(self.merge) + 1

        self.norm1 = layers.LayerNormalization(axis=[2], epsilon=1e-6, dtype=tf.float32, name=f'{name}_n1')
        self.norm2 = layers.LayerNormalization(axis=[2], epsilon=1e-6, dtype=tf.float32,name=f'{name}_n2')
        self.attention = AttentionComputation_vk(self.heads_num, self.qkv_dim, 0, name=f'{name}_at')
        self.mlp = MLPBlock(self.mlp_hidden, 64, self.dropout_rate, 'elu', None, name=f'{name}_mlp')
        self.merge_layer = layers.Dense((8 // self.divider) ** 2, activation=None, name=f'{name}_merge')

    def get_config(self):
        config = super().get_config()
        config.update({
            'height': self.height,
            'width': self.width,
            'dropout_rate': self.dropout_rate,
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim,
            'merge': self.merge,
            'mlp_hidden': self.mlp_hidden
        })
        return config

    def call(self, data, q):
        x0 = data[:, 0::2, 0::2, :]
        x1 = data[:, 0::2, 1::2, :]
        x2 = data[:, 1::2, 0::2, :]
        x3 = data[:, 1::2, 1::2, :]
        x = tf.concat([x0, x1, x2, x3], axis=1)

        x = tf.image.extract_patches(
            images=x,
            sizes=[1, self.window_size // 2, self.window_size // 2, 1],
            strides=[1, self.window_size // 2, self.window_size // 2, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )
        patches = tf.reshape(x, (-1, self.window_number * 4, 16))  # b 4096 16
        x = self.norm1(patches)

        # 计算注意力矩阵并恢复为原来的形状
        x = self.attention(x, q)  # b 4096 16

        # 残差
        patches = patches + x  # b 4096 16

        # 恢复为原来的顺序
        patches = tf.concat(tf.split(tf.expand_dims(patches, axis=3), 4, axis=1), axis=3)
        patches = tf.reshape(patches, (-1, self.window_number, 4, 4, 2, 2))
        patches = tf.reshape(tf.transpose(patches, [0, 1, 2, 4, 3, 5]), (-1, self.window_number, 64))  # b 1024 64

        x = self.norm2(patches)

        # MLP模块
        x = self.mlp(x)  # b 1024 64
        patches = tf.cast(patches, tf.float32)
        x = patches + x
        x = self.merge_layer(x)
        output = tf.reshape(tf.transpose(tf.reshape(x, [-1, self.height // self.window_size,
                                                        self.width // self.window_size,
                                                        self.window_size // self.divider,
                                                        self.window_size // self.divider]),
                                         [0, 1, 3, 2, 4]),
                            [-1, self.height // self.divider, self.width // self.divider, 1])

        return output

    def get_prunable_weights(self):
        return [
                self.attention.single_head.kernel, self.attention.single_head.bias,
                self.attention.qk_layer.kernel, self.attention.qk_layer.bias,
                self.attention.f1.kernel, self.attention.f1.bias,
                self.attention.f2.kernel, self.attention.f2.bias,
                self.mlp.hidden.kernel, self.mlp.hidden.bias,
                self.mlp.output_layer.kernel, self.mlp.output_layer.bias,
                self.merge_layer.kernel, self.merge_layer.bias,
                ]


"""
Integration#############################################################################################################
"""


@keras.utils.register_keras_serializable(package="DSWTgM")
class TransambaBlock(layers.Layer):
    def __init__(self, height, width, heads_num, qkv_dim, mlp_hidden, mam_seg, dropout_rate, part=2, merge=True,
                 name='TM', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.mlp_hidden = mlp_hidden
        self.mam_seg = mam_seg
        self.dropout_rate = dropout_rate
        self.part = part
        self.merge = merge

        # 神经网络部分
        self.window_transformer = DistributedWindowAttention8_vk(self.height, self.width, self.dropout_rate,
                                                                 heads_num=self.heads_num, qkv_dim=self.qkv_dim,
                                                                 merge=self.merge,
                                                                 mlp_hidden=self.mlp_hidden, name=f'{name}_wa')

        self.mamba = MambaPeripheral(self.mam_seg, d_model=8, n_rank=16, part=self.part, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, d_model=8, name=f'{name}_toi')
        self.mamtov = MamToV(self.height, self.width, self.heads_num, self.qkv_dim, dropout_rate=0, name=f"{name}_tov")

    def get_config(self):
        config = super().get_config()
        config.update({
            'height': self.height,
            'width': self.width,
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim,
            'mlp_hidden': self.mlp_hidden,
            'mam_seg': self.mam_seg,
            'dropout_rate': self.dropout_rate,
            'part': self.part,
            'merge': self.merge
        })
        return config

    def call(self, trans, mam):
        # trans = self.swin_transformer(trans)
        mout = self.mamba(mam)

        # mamba变形部分
        mam = self.mamtoi(mout)
        mam = self.mamtov(mam)

        trans = self.window_transformer(trans, mam)

        return trans, mout

    def get_prunable_weights(self):
        return [
                self.window_transformer.attention.single_head.kernel, self.window_transformer.attention.single_head.bias,
                self.window_transformer.attention.qk_layer.kernel, self.window_transformer.attention.qk_layer.bias,
                self.window_transformer.attention.f1.kernel, self.window_transformer.attention.f1.bias,
                self.window_transformer.attention.f2.kernel, self.window_transformer.attention.f2.bias,
                self.window_transformer.mlp.hidden.kernel, self.window_transformer.mlp.hidden.bias,
                self.window_transformer.mlp.output_layer.kernel, self.window_transformer.mlp.output_layer.bias,
                self.window_transformer.merge_layer.kernel, self.window_transformer.merge_layer.bias,
                self.mamba.projection.kernel, self.mamba.projection.bias,
                self.mamba.projection1.kernel, self.mamba.projection1.bias,
                self.mamba.projection2.kernel, self.mamba.projection2.bias,
                self.mamba.projection3.kernel, self.mamba.projection3.bias,
                self.mamba.projection4.kernel, self.mamba.projection4.bias,
                self.mamba.conv.kernel, self.mamba.conv.bias,
                self.mamba.mamba_sequence.projection1.kernel, self.mamba.mamba_sequence.projection1.bias,
                self.mamba.mamba_sequence.projection2.kernel, self.mamba.mamba_sequence.projection2.bias,
                self.mamba.mamba_reverse.projection1.kernel, self.mamba.mamba_reverse.projection1.bias,
                self.mamba.mamba_reverse.projection2.kernel, self.mamba.mamba_reverse.projection2.bias,
                self.mamtoi.mam_projection.kernel, self.mamtoi.mam_projection.bias,
                self.mamtov.single_head.kernel, self.mamtov.single_head.bias,
                self.mamtov.v_layer.kernel, self.mamtov.v_layer.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class Transamba_out(layers.Layer):
    def __init__(self, height, width, heads_num, qkv_dim, mlp_hidden, mam_seg, dropout_rate, part=2, merge=True,
                 name='TM', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.mlp_hidden = mlp_hidden
        self.mam_seg = mam_seg
        self.dropout_rate = dropout_rate
        self.part = part
        self.merge = merge

        # 神经网络部分
        self.window_transformer = DistributedWindowAttention8_vk(self.height, self.width, self.dropout_rate,
                                                                 heads_num=self.heads_num, qkv_dim=self.qkv_dim,
                                                                 merge=self.merge,
                                                                 mlp_hidden=self.mlp_hidden, name=f'{name}_wa')

        self.mamba = MambaPeripheral(self.mam_seg, d_model=8, n_rank=16, part=self.part, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, d_model=8, name=f'{name}_toi')
        self.mamtov = MamToV(self.height, self.width, self.heads_num, self.qkv_dim, dropout_rate=0, name=f"{name}_tov")

    def get_config(self):
        config = super().get_config()
        config.update({
            'height': self.height,
            'width': self.width,
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim,
            'mlp_hidden': self.mlp_hidden,
            'mam_seg': self.mam_seg,
            'dropout_rate': self.dropout_rate,
            'part': self.part,
            'merge': self.merge
        })
        return config

    def call(self, trans, mam):
        mam = self.mamba(mam)

        # mamba变形部分
        mam = self.mamtoi(mam)
        mam = self.mamtov(mam)

        trans = self.window_transformer(trans, mam)

        trans = tf.transpose(tf.squeeze(trans, axis=3), [0, 2, 1])

        return trans

    def get_prunable_weights(self):
        return [
                self.window_transformer.attention.single_head.kernel, self.window_transformer.attention.single_head.bias,
                self.window_transformer.attention.qk_layer.kernel, self.window_transformer.attention.qk_layer.bias,
                self.window_transformer.attention.f1.kernel, self.window_transformer.attention.f1.bias,
                self.window_transformer.attention.f2.kernel, self.window_transformer.attention.f2.bias,
                self.window_transformer.mlp.hidden.kernel, self.window_transformer.mlp.hidden.bias,
                self.window_transformer.mlp.output_layer.kernel, self.window_transformer.mlp.output_layer.bias,
                self.window_transformer.merge_layer.kernel, self.window_transformer.merge_layer.bias,
                self.mamba.projection.kernel, self.mamba.projection.bias,
                self.mamba.projection1.kernel, self.mamba.projection1.bias,
                self.mamba.projection2.kernel, self.mamba.projection2.bias,
                self.mamba.projection3.kernel, self.mamba.projection3.bias,
                self.mamba.projection4.kernel, self.mamba.projection4.bias,
                self.mamba.conv.kernel, self.mamba.conv.bias,
                self.mamba.mamba_sequence.projection1.kernel, self.mamba.mamba_sequence.projection1.bias,
                self.mamba.mamba_sequence.projection2.kernel, self.mamba.mamba_sequence.projection2.bias,
                self.mamba.mamba_reverse.projection1.kernel, self.mamba.mamba_reverse.projection1.bias,
                self.mamba.mamba_reverse.projection2.kernel, self.mamba.mamba_reverse.projection2.bias,
                self.mamtoi.mam_projection.kernel, self.mamtoi.mam_projection.bias,
                self.mamtov.single_head.kernel, self.mamtov.single_head.bias,
                self.mamtov.v_layer.kernel, self.mamtov.v_layer.bias,
                ]


class OpenMaxLayer(tf.keras.layers.Layer):
    def __init__(self, mavs, weibull_models, alpha=10, **kwargs):
        super(OpenMaxLayer, self).__init__(**kwargs)
        # 将参数转换为常量张量，确保能和模型一起保存
        self.mavs = tf.constant(mavs, dtype=tf.float32)
        self.weibull_models = weibull_models  # 字典结构
        self.alpha = alpha
        self.num_classes = mavs.shape[0]

    def _compute_openmax_np(self, logits_batch):
        """
        这个函数在 CPU 上运行 Python 逻辑，处理整个 batch
        """
        batch_size = logits_batch.shape[0]
        # 初始化 12 维输出 (11+1)
        openmax_outputs = np.zeros((batch_size, self.num_classes + 1))

        for i in range(batch_size):
            logits = logits_batch[i]

            # 1. 寻找 Top-Alpha 类
            top_indices = np.argsort(logits)[::-1][:self.alpha]

            weights = np.ones(self.num_classes)
            for idx in top_indices:
                # 获取该类的参数 (shape, loc, scale)
                params = self.weibull_models[idx]
                # 计算到该类中心的欧氏距离
                dist = spd.euclidean(logits, self.mavs[idx].numpy())
                # 计算权重 w = 1 - CDF
                w = 1 - weibull_min.cdf(dist, *params)
                weights[idx] = w

            # 2. 修正激活值
            revised_logits = logits * weights
            # 3. 计算未知类分数 (收集被扣掉的分数)
            unknown_logit = np.sum(logits * (1 - weights))

            # 4. 合并并进行 Softmax
            final_logits = np.append(revised_logits, unknown_logit)
            exp_logits = np.exp(final_logits - np.max(final_logits))  # 减最大值防止溢出
            openmax_outputs[i] = exp_logits / np.sum(exp_logits)

        return openmax_outputs.astype(np.float32)

    def call(self, inputs):
        """
        inputs: 原模型的 Logits 输出 (Batch, 11)
        """
        # 使用 tf.numpy_function 将 numpy 逻辑嵌入 TF 计算图
        res = tf.numpy_function(
            self._compute_openmax_np,
            [inputs],
            tf.float32
        )
        # 显式设置输出形状，这对后续模型构建很重要
        res.set_shape([inputs.shape[0], self.num_classes + 1])
        return res

    def get_config(self):
        # 必须实现这个方法，模型才能被序列化保存
        config = super().get_config()
        # 注意：weibull_models 这种复杂字典在保存时可能需要特殊处理
        config.update({
            "alpha": self.alpha,
            "num_classes": self.num_classes
        })
        return config


"""
Model###################################################################################################################
"""


def dswttm_for_2016(data, height, width, mlp_hidden, mam_seg, dropout_rate):
    trans, iq = InitialProcessing16(segments=mam_seg)(data)

    trans, iq = TransambaBlock(height, width, 16, 4, mlp_hidden, mam_seg, dropout_rate,
                               merge=True, name='tm1')(trans, iq)
    trans = Transamba_out(height // 2, width // 2, 16, 4, mlp_hidden, mam_seg, dropout_rate,
                          merge=True, name='tm2')(trans, iq)

    trans = layers.Dense(4)(trans)
    result = layers.Flatten(name='flatten')(trans)
    result = layers.Dense(64,
                          name='dense2',
                          kernel_regularizer=regularizers.L2(1e-2)
                          )(result)
    result = layers.Dropout(0.125, name='dropout1')(result)
    result = layers.Dense(11, activation='softmax', name='output')(result)

    return result

def create_model():
    input_signal = keras.Input((34, 128, 1))
    output = dswttm_for_2016(input_signal, 32, 128, 70, 32, 0.2)
    model = keras.Model(inputs=input_signal, outputs=output)
    return model


def dwtgm_for_2016(data, height, width, mlp_hidden, mam_seg, dropout_rate):
    trans, iq = InitialProcessing16(segments=mam_seg)(data)

    trans, iq = TransambaBlock(height, width, 16, 4, mlp_hidden, mam_seg, dropout_rate,
                               merge=True, name='tm1')(trans, iq)
    trans = Transamba_out(height // 2, width // 2, 16, 4, mlp_hidden, mam_seg, dropout_rate,
                          merge=True, name='tm2')(trans, iq)

    trans = layers.Dense(4)(trans)
    result = layers.Flatten(name='flatten')(trans)
    result = layers.Dense(64,
                          name='dense2',
                          kernel_regularizer=regularizers.L2(1e-2)
                          )(result)
    result = layers.Dropout(0.125, name='dropout1')(result)
    result = layers.Dense(11, activation=None, name='output')(result)

    return result

def create_openmax():
    input_signal = keras.Input((34, 128, 1))
    output = dwtgm_for_2016(input_signal, 32, 128, 70, 32, 0.2)
    model = keras.Model(inputs=input_signal, outputs=output)
    return model





