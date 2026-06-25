import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
from tensorflow_model_optimization.python.core.sparsity.keras.prunable_layer import PrunableLayer
import numpy as np
import math


@keras.utils.register_keras_serializable(package="DSWTgM")
class MLPBlock(layers.Layer, PrunableLayer):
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
                                   name=f'{name}_hidden',
                                   )
        self.output_layer = layers.Dense(units=self.output_neuron, activation=self.output_activation, use_bias=True,
                                         name=f'{name}_out')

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
        tf.random.set_seed(42)
        random_numbers = tf.random.uniform(
            shape=[],
            minval=-64,
            maxval=64,
            dtype=tf.int32
        )
        data = tf.roll(data, random_numbers, axis=2)

        trans, iq = tf.split(data, [32, 2], axis=1)
        iq = tf.squeeze(iq, axis=3)
        iq = tf.concat(tf.split(tf.expand_dims(iq, axis=1), self.segments, axis=3), axis=1)
        iq = tf.squeeze(tf.concat(tf.split(iq, 2, axis=2), axis=3), axis=2)

        return trans, iq

    def get_prunable_weights(self):
        return []


"""
Transformer#############################################################################################################
"""

@keras.utils.register_keras_serializable(package="DSWTgM")
class AttentionComputation_qkv(layers.Layer, PrunableLayer):
    def __init__(self, heads_num, qkv_dim, dropout_rate, name='A_Com', **kwargs):
        super().__init__(name=name, **kwargs)
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.dropout_rate = dropout_rate
        self.scaler_factor = 1 / math.sqrt(self.qkv_dim)

        # 神经网络层
        self.single_head = layers.Dense(16 * self.qkv_dim, activation=None, name=f'{name}_sh')
        self.qkv_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim * 3, activation=None, name=f'{name}_qk')
        self.f1 = layers.Dense(1, activation=None, name=f'{name}_f1')
        self.f2 = layers.Dense(1, activation=None, name=f'{name}_f2')

    def get_config(self):
        config = super().get_config()
        config.update({
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim
        })
        return config

    def call(self, data):  # 输入数据形状b window_number 64
        x = tf.concat(tf.split(tf.expand_dims(self.single_head(data), axis=2), 16, axis=3), axis=2)  # b 64 64*dim -> b 64 64 dim
        qkv = self.qkv_layer(x)  # b 64 64 dim*h*3
        qkv = tf.concat(tf.split(qkv, self.heads_num // 4, axis=3), axis=1)  # b 64*h 64 dim*2
        q, k, v = tf.split(qkv, 3, axis=3)  # b 64*h 64 dim
        scaled_attention = tf.einsum('bpek,bpak->bpea', q, k) * self.scaler_factor
        attention_weights = tf.nn.softmax(scaled_attention, axis=-1)
        attention = tf.matmul(attention_weights, v)  # b 64*h 64 dim

        # 将注意力矩阵还原为多头的形式
        attention = self.f1(attention)
        attention = tf.concat(tf.split(attention, self.heads_num // 4, axis=1), axis=3)  # b 64 64 h

        attention = self.f2(attention)
        attention = tf.squeeze(attention, axis=3)  # b 64 64

        return attention

    def get_prunable_weights(self):
        return [
                self.single_head.kernel, self.single_head.bias,
                self.qk_layer.kernel, self.qk_layer.bias,
                self.f1.kernel, self.f1.bias,
                self.f2.kernel, self.f2.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class DWT_qkv(layers.Layer, PrunableLayer):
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

        self.norm1 = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_n1')
        self.norm2 = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_n2')
        self.attention = AttentionComputation_qkv(self.heads_num, self.qkv_dim, 0, name=f'{name}_at')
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

    def call(self, data):
        x0 = data[:, 0::2, 0::2, :]
        x1 = data[:, 0::2, 1::2, :]
        x2 = data[:, 1::2, 0::2, :]
        x3 = data[:, 1::2, 1::2, :]
        x = tf.concat([x0, x1, x2, x3], axis=1)

        x = tf.image.extract_patches(
            images=x,
            sizes=[1, self.window_size//2, self.window_size//2, 1],
            strides=[1, self.window_size//2, self.window_size//2, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )
        patches = tf.reshape(x, (-1, self.window_number * 4, 16))  # b 64 64
        x = self.norm1(patches)

        # 计算注意力矩阵并恢复为原来的形状
        x = self.attention(x)  # b 64 64

        # 残差
        patches = patches + x  # b 64 64

        # 恢复为原来的顺序
        patches = tf.concat(tf.split(tf.expand_dims(patches, axis=3), 4, axis=1), axis=3)
        patches = tf.reshape(patches, (-1, self.window_number, 4, 4, 2, 2))
        patches = tf.reshape(tf.transpose(patches, [0, 1, 2, 4, 3, 5]), (-1, self.window_number, 64))  # b 1024 64

        x = self.norm2(patches)

        # MLP模块
        x = self.mlp(x)  # b 1024 64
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
Model###################################################################################################################
"""


def dwt_for_2016(data, height, width, mlp_hidden, mam_seg, dropout_rate):
    trans, iq = InitialProcessing16(segments=mam_seg)(data)

    trans = DWT_qkv(height, width, dropout_rate, 16, 6, merge=True, mlp_hidden=mlp_hidden, name='v1')(trans)
    trans = DWT_qkv(height // 2, width // 2, dropout_rate, 16, 6, merge=True, mlp_hidden=mlp_hidden, name='v2')(trans)

    trans = layers.Dense(4)(tf.transpose(tf.squeeze(trans, axis=3), [0, 2, 1]))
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
    output = dwt_for_2016(input_signal, 32, 128, 80, 32, 0.2)
    model = keras.Model(inputs=input_signal, outputs=output)
    return model




