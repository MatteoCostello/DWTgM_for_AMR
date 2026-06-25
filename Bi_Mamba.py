import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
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




"""
Model###################################################################################################################
"""


def bimam_for_2016(data, mam_seg):
    trans, iq = InitialProcessing16(segments=mam_seg)(data)

    iq = MambaPeripheral(mam_seg, d_model=16, n_rank=16, part=4, name='Mam1')(iq)
    iq = MambaPeripheral(mam_seg, d_model=16, n_rank=16, part=4, name='Mam2')(iq)
    iq = layers.Dense(8)(iq)

    result = layers.Flatten(name='flatten')(iq)
    result = layers.Dense(64,
                          name='dense2',
                          kernel_regularizer=regularizers.L2(1e-2)
                          )(result)
    result = layers.Dropout(0.125, name='dropout1')(result)
    result = layers.Dense(11, activation='softmax', name='output')(result)

    return result


def create_model():
    input_signal = keras.Input((34, 128, 1))
    output = bimam_for_2016(input_signal, 32)
    model = keras.Model(inputs=input_signal, outputs=output)
    return model




