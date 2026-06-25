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
        # self.dropout2 = layers.Dropout(self.dropout_rate, name=f'{name}_d2')
        self.hidden = layers.Dense(units=self.hidden_neuron, activation=self.hidden_activation, use_bias=True,
                                   name=f'{name}_hidden',
                                   # kernel_regularizer=regularizers.L2(1e-4)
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
        # x = self.dropout2(x)

        return x

    def get_prunable_weights(self):
        return [self.hidden.kernel, self.hidden.bias,
                self.output_layer.kernel, self.output_layer.bias]



@keras.utils.register_keras_serializable(package="DSWTgM")
class DnCNN(layers.Layer, PrunableLayer):
    def __init__(self, dim, name="dnCNN", **kwargs):
        super().__init__(name=name, **kwargs)
        self.dim = dim
        # self.merge = merge
        # self.stride = int(self.merge) + 1

        self.conv1 = layers.Conv1D(8, self.dim, strides=1, padding="same", activation=None, name=f'{name}_c1')
        self.norm = layers.BatchNormalization(epsilon=1e-6, name=f'{name}_norm')
        self.conv12 = layers.Conv1D(8, self.dim, strides=1, padding="same", activation=None, name=f'{name}_c2')
        self.norm2 = layers.BatchNormalization(epsilon=1e-6, name=f'{name}_norm2')
        self.fuse = layers.Dense(2, activation='elu', name=f'{name}_fuse')

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'dim': self.dim,
            # 'dimension': self.dimension,
            # 'dropout_rate': self.dropout_rate
        })
        return config

    def call(self, data):
        x = self.conv1(data)
        x = self.norm(x)
        x = self.conv12(x)
        x = self.norm2(x)
        x = self.fuse(x)
        x = x + data

        return x

    def get_prunable_weights(self):
        return [self.conv1.kernel, self.conv1.bias,
                self.conv12.kernel, self.conv12.bias,
                self.fuse.kernel, self.fuse.bias]


@keras.utils.register_keras_serializable(package="DSWTgM")
class InitialProcessing16(layers.Layer, PrunableLayer):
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

        trans, mam = tf.split(data, [32, 4], axis=1)
        mam = tf.squeeze(mam, axis=3)
        iq, ap = tf.split(mam, 2, axis=1)
        iq = tf.concat(tf.split(tf.expand_dims(iq, axis=1), self.segments, axis=3), axis=1)
        iq = tf.squeeze(tf.concat(tf.split(iq, 2, axis=2), axis=3), axis=2)
        ap = tf.concat(tf.split(tf.expand_dims(ap, axis=1), self.segments, axis=3), axis=1)
        ap = tf.squeeze(tf.concat(tf.split(ap, 2, axis=2), axis=3), axis=2)

        return trans, iq, ap

    def get_prunable_weights(self):
        return []


@keras.utils.register_keras_serializable(package="DSWTgM")
class InitialProcessing18(layers.Layer, PrunableLayer):
    def __init__(self, segments=128, dropout_rate=0, name="initial_process", **kwargs):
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
        random_number1 = tf.random.uniform(
            shape=[],
            minval=-256,
            maxval=256,
            dtype=tf.int32
        )
        random_number2 = 2 * random_number1

        trans, mam = tf.split(data, [16, 4], axis=1)
        trans = tf.concat(tf.split(trans, 2, axis=2), axis=1)
        trans = tf.roll(trans, random_number1, axis=2)
        mam = tf.squeeze(mam, axis=3)
        mam = tf.roll(mam, random_number2, axis=2)
        iq, ap = tf.split(mam, 2, axis=1)
        iq = tf.concat(tf.split(tf.expand_dims(iq, axis=1), self.segments, axis=3), axis=1)
        iq = tf.squeeze(tf.concat(tf.split(iq, 2, axis=2), axis=3), axis=2)
        ap = tf.concat(tf.split(tf.expand_dims(ap, axis=1), self.segments, axis=3), axis=1)
        ap = tf.squeeze(tf.concat(tf.split(ap, 2, axis=2), axis=3), axis=2)

        return trans, iq, ap

    def get_prunable_weights(self):
        return []


@keras.utils.register_keras_serializable(package="DSWTgM")
class RMSNorm(layers.Layer, PrunableLayer):
    def __init__(self, epsilon=1e-8, name='rms', **kwargs):
        super().__init__(name=name, **kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        # 创建可学习的缩放参数 gamma（初始化为全1）
        self.gamma = self.add_weight(
            name="gamma",
            shape=(input_shape[-1],),  # 特征维度
            initializer="ones",
            trainable=True
        )
        super(RMSNorm, self).build(input_shape)

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'epsilon': self.epsilon
        })
        return config

    def call(self, inputs):
        # 计算均方根（RMS）
        rms = tf.sqrt(
            tf.reduce_mean(tf.square(inputs), axis=-1, keepdims=True) + self.epsilon
        )
        # 归一化并应用缩放参数 gamma
        return (inputs / rms) * self.gamma

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_prunable_weights(self):
        return [self.gamma]


@keras.utils.register_keras_serializable(package="DSWTgM")
class ASoftmax(layers.Layer, PrunableLayer):
    def __init__(self, input_dimension, output_dimension, m=0.3491, name="a_softmax", **kwargs):
        super().__init__(name=name, **kwargs)
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.m = m
        self.w = tf.Variable(np.ones((self.input_dimension, self.output_dimension), dtype=np.float32),
                             trainable=True, name=f'{name}_w')

        self._trainable_weights = [self.w]

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'input_dimension': self.input_dimension,
            'output_dimension': self.output_dimension,
            'm': self.m
        })
        return config

    def call(self, data):
        # 第二版 arc face
        linear = tf.matmul(data, self.w)  # b 11
        x_length = tf.math.sqrt(tf.math.reduce_sum(data ** 2, axis=1, keepdims=False))  # b
        weights_length = tf.math.sqrt(tf.math.reduce_sum(linear ** 2, axis=0, keepdims=False))  # 11
        product = tf.einsum('i, j->ij', x_length, weights_length)  # b 11
        angle = tf.math.acos(tf.clip_by_value((linear / product), -1, 1))  # b 11
        angles = tf.repeat(tf.expand_dims(angle, axis=2), self.output_dimension, axis=2)  # b 11 11
        surplus = tf.convert_to_tensor(np.identity(self.output_dimension) * self.m, tf.float32)
        cos_matrix = tf.math.cos(angles + surplus)  # b 11 11
        sum = tf.reduce_sum(tf.math.exp(tf.einsum('i, ijk->ijk', x_length, cos_matrix)), axis=1, keepdims=False)

        numerator = tf.math.exp(tf.einsum('i, ij->ij', x_length, tf.math.cos(angle + self.m)))  # b 11
        denominator = 1 / (sum + 1e-6)
        output = numerator * denominator

        return output

    def get_prunable_weights(self):
        return [self.w]


@keras.utils.register_keras_serializable(package="DSWTgM")
class ArcFace(layers.Layer, PrunableLayer):
    def __init__(self, num_classes, margin=0.5, scale=64, **kwargs):
        super(ArcFace, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.margin = margin  # 角度间隔参数 m
        self.scale = scale  # 缩放因子 s

    def build(self, input_shape):
        super(ArcFace, self).build(input_shape)
        # 初始化权重矩阵 W (shape: [feature_dim, num_classes])
        self.W = self.add_weight(
            name='W',
            shape=(input_shape[-1], self.num_classes),
            initializer='glorot_uniform',
            trainable=True
        )

    def call(self, inputs, labels=None):
        # 输入特征归一化 (inputs shape: [batch_size, feature_dim])
        x_norm = tf.nn.l2_normalize(inputs, axis=1)
        # 权重矩阵归一化 (W shape: [feature_dim, num_classes])
        W_norm = tf.nn.l2_normalize(self.W, axis=0)
        # 计算余弦相似度 (logits shape: [batch_size, num_classes])
        cos_theta = tf.matmul(x_norm, W_norm)

        if labels is not None:
            # 计算目标类别的角度并添加边际
            theta = tf.acos(tf.clip_by_value(cos_theta, -1.0 + 1e-4, 1.0 - 1e-4))
            selected_theta = tf.gather_nd(theta, tf.stack([tf.range(tf.shape(labels)[0]), labels], axis=1))
            # 应用角度间隔: cos(theta + m)
            final_theta = selected_theta + self.margin
            cos_theta_m = tf.cos(final_theta)
            # 仅修改目标类别的 logits
            mask = tf.one_hot(labels, depth=self.num_classes)
            logits = self.scale * (mask * cos_theta_m + (1 - mask) * cos_theta)
            return logits
        else:
            # 推理阶段直接返回缩放后的 logits
            return self.scale * cos_theta

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'num_classes': self.num_classes,
            'margin': self.margin,
            'scale': self.scale
        })
        return config

    def get_prunable_weights(self):
        return [self.W]


"""
Mamba###################################################################################################################
"""


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaBlock(layers.Layer, PrunableLayer):
    def __init__(self, segments_number, reverse_sign=False, d_model=16, n_rank=16, part=4, name='MB', **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.reverse_sign = reverse_sign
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
        self.projection1 = layers.Dense(2 * self.d_model, activation=None, use_bias=True, name=f"{name}_p1")
        self.projection2 = layers.Dense(2 * self.n_rank, activation=None, use_bias=True, name=f"{name}_p2")

        self._trainable_weights = [self.A_log, self.D, self.adjust, self.line, self.column]

    def get_config(self):
        config = super().get_config()
        config.update({
            'segments_number': self.segments_number,
            'reverse_sign': self.reverse_sign,
            'd_model': self.d_model,
            'n_rank': self.n_rank,
            'part': self.part
        })
        return config

    def call(self, data):
        # 调转顺序
        if self.reverse_sign:
            data = tf.reverse(data, [1])

        # 投射
        data1 = self.projection1(data)
        data2 = self.projection2(data)
        delta, u = tf.split(data1, 2, axis=2)
        b, c = tf.split(data2, 2, axis=2)

        lna, b_bar = self.discretization(b, delta)

        y = self.parallel_selective_scan(u, lna, b_bar, c)

        # 添加loss
        # l2_loss_y = 5e-5 * tf.reduce_sum(tf.square(y))
        # self.add_loss(l2_loss_y)

        if self.reverse_sign:
            y = tf.reverse(y, [1])

        return y

    def discretization(self, b, delta):
        a = tf.where(self.A_log >= 0, self.A_log + 1e-4, self.A_log - 1e-4)
        lna = tf.einsum('bld,dn->bldn', delta, a)
        # a_bar = tf.exp(lna)
        a_inv = 1 / a
        b_bar = tf.einsum('bldn, dn->bldn', (tf.exp(lna) - 1), a_inv) * tf.einsum('bld,bln->bldn', delta, b)

        # 方案二
        # d_a = tf.einsum('bld,dn->bldn', delta, self.A_log)
        # a_bar = tf.exp(d_a)
        # d_a = tf.where(d_a >= 0, d_a + 1e-4, d_a - 1e-4)
        # a_inv = 1 / d_a
        # b_bar = a_inv * (a_bar - 1) * tf.einsum('bld,bln->bldn', delta, b)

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
class MambaPeripheral(layers.Layer, PrunableLayer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MamPeri',
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part

        # 神经网络层
        self.projection = layers.Dense(self.d_model, activation=None, name=f'{name}_p')
        self.projection1 = layers.Dense(self.d_model * 2, activation=None, name=f'{name}_p1')
        self.conv = layers.Conv1D(16, 2, activation='elu', strides=1, padding='causal', name=f'{name}_conv')
        self.mamba_sequence = MambaBlock(self.segments_number, d_model=self.d_model, n_rank=self.n_rank, part=self.part,
                                         name=f'{name}_mams')
        self.mamba_reverse = MambaBlock(self.segments_number, reverse_sign=True, d_model=self.d_model,
                                        n_rank=self.n_rank, part=self.part, name=f'{name}_mamr')
        # self.norm = RMSNorm(name=f'{name}_rms')
        self.norm = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_norm')
        self.projection2 = layers.Dense(self.d_model, activation=None, name=f'{name}_p2')
        self.projection3 = layers.Dense(1, activation=None, name=f'{name}_p3')
        self.projection4 = layers.Dense(1, activation=None, name=f'{name}_p4')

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
class MambaPeripheral_mono(layers.Layer, PrunableLayer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MamPeri',
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part

        # 神经网络层
        self.projection = layers.Dense(self.d_model, activation=None, name=f'{name}_p')
        self.projection1 = layers.Dense(self.d_model * 2, activation=None, name=f'{name}_p1')
        self.conv = layers.Conv1D(16, 2, activation='elu', strides=1, padding='causal', name=f'{name}_conv')
        self.mamba_sequence = MambaBlock(self.segments_number, d_model=self.d_model, n_rank=self.n_rank, part=self.part,
                                         name=f'{name}_mams')
        # self.norm = RMSNorm(name=f'{name}_rms')
        self.norm = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_norm')
        self.projection2 = layers.Dense(self.d_model, activation=None, name=f'{name}_p2')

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

        x = self.mamba_sequence(x)

        x = x * res  # b s 16

        x = self.projection2(x)
        x = x + data

        return x

    def get_prunable_weights(self):
        return [self.projection.kernel, self.projection.bias,
                self.projection1.kernel, self.projection1.bias,
                self.projection2.kernel, self.projection2.bias,
                self.conv.kernel, self.conv.bias,
                self.mamba_sequence.projection1.kernel, self.mamba_sequence.projection1.bias,
                self.mamba_sequence.projection2.kernel, self.mamba_sequence.projection2.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaBlock_1(layers.Layer, PrunableLayer):
    def __init__(self, segments_number, reverse_sign=False, d_model=16, n_rank=16, name='MB', **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.reverse_sign = reverse_sign
        self.d_model = d_model
        self.n_rank = n_rank

        # 计算所需矩阵
        self.A_log = tf.Variable(np.zeros((self.d_model, self.n_rank), dtype=np.float32), trainable=True,
                                 dtype=tf.float32, name=f"{name}_A_log")
        self.D = tf.Variable(np.ones((self.d_model, self.d_model), dtype=np.float32), trainable=True, dtype=tf.float32,
                             name=f"{name}_D")
        self.zero_state = tf.Variable(np.identity(self.n_rank, dtype=np.float32), trainable=True, dtype=tf.float32,
                                      name=f"{name}_zs")
        self.adjust = tf.Variable(np.ones((self.d_model, self.n_rank), dtype=np.float32) * 0.08, trainable=True,
                                  dtype=tf.float32, name=f"{name}_adjust")

        # 神经网络层
        self.projection1 = layers.Dense(2 * self.d_model, activation=None, use_bias=True, name=f"{name}_p1")
        self.projection2 = layers.Dense(2 * self.n_rank, activation=None, use_bias=True, name=f"{name}_p2")

        self._trainable_weights = [self.A_log, self.D, self.zero_state, self.adjust]

    def get_config(self):
        config = super().get_config()
        config.update({
            'segments_number': self.segments_number,
            'reverse_sign': self.reverse_sign,
            'd_model': self.d_model,
            'n_rank': self.n_rank,
        })
        return config

    def call(self, data):
        # 调转顺序
        if self.reverse_sign:
            data = tf.reverse(data, [1])

        # 投射
        data1 = self.projection1(data)
        data2 = self.projection2(data)
        delta, u = tf.split(data1, 2, axis=2)
        b, c = tf.split(data2, 2, axis=2)

        a_bar, b_bar = self.discretization(b, delta)

        y = self.parallel_selective_scan(u, a_bar, b_bar, c)

        if self.reverse_sign:
            y = tf.reverse(y, [1])

        return y

    def discretization(self, b, delta):
        a = tf.where(self.A_log >= 0, self.A_log + 1e-4, self.A_log - 1e-4)
        d_a = tf.einsum('bld,dn->bldn', delta, a)
        a_bar = tf.exp(d_a)
        a_inv = 1 / a
        b_bar = tf.einsum('bldn, dn->bldn', (tf.exp(d_a) - 1), a_inv) * tf.einsum('bld,bln->bldn', delta, b)

        return a_bar, b_bar

    def parallel_selective_scan(self, u, a_bar, b_bar, c):
        adjust = tf.clip_by_value(tf.where(self.adjust >= 0, self.adjust + 0.92, self.adjust - 0.92), -1.09, 1.09)
        a_bar = tf.einsum('bldn, dn-> bldn', a_bar, adjust)
        b_u = tf.einsum('bldn, bld-> bldn', b_bar, u)  # b l d n （顺序）

        state = tf.einsum('bdk, kn-> bdn', a_bar[:, 0, :, :], self.zero_state) + b_u[:, 0, :, :]  # b d n
        y = tf.expand_dims(tf.einsum('bn, bdn -> bd', c[:, 0, :], state), axis=1)  # b 1 d
        for i in range(1, self.segments_number):
            state = a_bar[:, i, :, :] * state + b_u[:, i, :, :]
            y_new = tf.expand_dims(tf.einsum('bn, bdn -> bd', c[:, i, :], state), axis=1)  # b 1 d
            y = tf.concat([y, y_new], axis=1)
        y = y + tf.einsum('blk, kd->bld', u, self.D)

        return y

    def get_prunable_weights(self):
        return [self.projection1.kernel, self.projection1.bias,
                self.projection2.kernel, self.projection2.bias]


@keras.utils.register_keras_serializable(package="DSWTgM")
class MambaPeripheral_1(layers.Layer, PrunableLayer):
    def __init__(self, segments_number, d_model=16, n_rank=16, part=4, name='MamPeri',
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.segments_number = segments_number
        self.d_model = d_model
        self.n_rank = n_rank
        self.part = part

        # 神经网络层
        self.projection = layers.Dense(self.d_model, activation=None, name=f'{name}_p')
        self.projection1 = layers.Dense(self.d_model * 2, activation=None, name=f'{name}_p1')
        self.conv = layers.Conv1D(16, 2, activation='elu', strides=1, padding='causal', name=f'{name}_conv')
        self.mamba_sequence = MambaBlock_1(self.segments_number, d_model=self.d_model, n_rank=self.n_rank,
                                           name=f'{name}_mams')
        self.mamba_reverse = MambaBlock_1(self.segments_number, reverse_sign=True, d_model=self.d_model,
                                          n_rank=self.n_rank, name=f'{name}_mamr')
        # self.norm = RMSNorm(name=f'{name}_rms')
        self.norm = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_norm')
        self.projection2 = layers.Dense(self.d_model, activation=None, name=f'{name}_p2')
        self.projection3 = layers.Dense(1, activation=None, name=f'{name}_p3')
        self.projection4 = layers.Dense(1, activation=None, name=f'{name}_p4')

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
class MamToImage(layers.Layer, PrunableLayer):
    def __init__(self, height, width, mam_seg, d_model=16, name='toi', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.mam_seg = mam_seg
        self.d_model = d_model
        self.perpendicular = self.height // 8
        self.horizontal = self.width // 8
        self.ration = self.mam_seg // self.horizontal

        self.mam_projection = layers.Dense(64 * self.perpendicular, activation=None, name=f"{name}_mp")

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
class MamToV(layers.Layer, PrunableLayer):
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

        self.single_head = layers.Dense(self.qkv_dim * 16, activation=None, name=f'{name}_sh')
        self.v_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim, activation=None, name=f'{name}_v')
        self.norm1 = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_n1')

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
class AttentionComputation_vk(layers.Layer, PrunableLayer):
    def __init__(self, heads_num, qkv_dim, dropout_rate, name='A_Com', **kwargs):
        super().__init__(name=name, **kwargs)
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.dropout_rate = dropout_rate
        self.scaler_factor = 1 / math.sqrt(self.qkv_dim)

        # 神经网络层
        self.single_head = layers.Dense(16 * self.qkv_dim, activation=None, name=f'{name}_sh')
        self.qk_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim * 2, activation=None, name=f'{name}_qk')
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
        x = tf.concat(tf.split(tf.expand_dims(self.single_head(data), axis=2), 16, axis=3), axis=2)  # b 4096 16 8
        vk = self.qk_layer(x)  # b 4096 16 24
        vk = tf.concat(tf.split(vk, self.heads_num // 4, axis=3), axis=1)  # b 8192 16 12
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
class DistributedWindowAttention8_vk(layers.Layer, PrunableLayer):
    def __init__(self, height, width, dropout_rate, heads_num=8, qkv_dim=6, shift_sign=False, merge=False,
                 shift_stride=-4,
                 mlp_hidden=128, name='DWA8', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.dropout_rate = dropout_rate
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.shift_sign = shift_sign
        self.merge = merge
        self.shift_stride = shift_stride
        self.mlp_hidden = mlp_hidden
        self.window_size = 8
        self.patch_length = self.window_size ** 2
        self.window_number = self.height * self.width // self.patch_length
        self.divider = int(self.merge) + 1

        self.norm1 = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_n1')
        self.norm2 = layers.LayerNormalization(axis=[2], epsilon=1e-6, name=f'{name}_n2')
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
            'shift_sign': self.shift_sign,
            'merge': self.merge,
            'shift_stride': self.shift_stride,
            'mlp_hidden': self.mlp_hidden
        })
        return config

    def call(self, data, q):
        if self.shift_sign:
            data = tf.roll(data, shift=[self.shift_stride], axis=[2])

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

        # x = tf.concat(tf.split(patches, 4, axis=1), axis=2)
        # x = self.norm1(x)
        # x = tf.concat(tf.split(x, 4, axis=2), axis=1)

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
        x = patches + x
        x = self.merge_layer(x)
        output = tf.reshape(tf.transpose(tf.reshape(x, [-1, self.height // self.window_size,
                                                        self.width // self.window_size,
                                                        self.window_size // self.divider,
                                                        self.window_size // self.divider]),
                                         [0, 1, 3, 2, 4]),
                            [-1, self.height // self.divider, self.width // self.divider, 1])
        # 若移动，则输出须复原
        if self.shift_sign:
            output = tf.roll(output, shift=[-self.shift_stride // self.divider], axis=[2])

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


@keras.utils.register_keras_serializable(package="DSWTgM")
class AttentionComputation_qkv(layers.Layer, PrunableLayer):
    def __init__(self, heads_num, qkv_dim, dropout_rate, name='A_Com', **kwargs):
        super().__init__(name=name, **kwargs)
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.dropout_rate = dropout_rate
        self.scaler_factor = 1 / math.sqrt(self.qkv_dim)

        # 神经网络层
        self.single_head = layers.Dense(16 * self.qkv_dim, activation=None, use_bias=False, name=f'{name}_sh')
        self.qkv_layer = layers.Dense((self.heads_num // 4) * self.qkv_dim * 3, activation=None, use_bias=False,
                                      name=f'{name}_qkv')
        self.f1 = layers.Dense(1, activation=None, use_bias=True, name=f'{name}_f1')
        self.f2 = layers.Dense(16, activation=None, use_bias=False, name=f'{name}_f2')

    def get_config(self):
        config = super().get_config()
        config.update({
            'heads_num': self.heads_num,
            'qkv_dim': self.qkv_dim
        })
        return config

    def call(self, data):  # 输入数据形状b window_number*4 16
        x = tf.concat(tf.split(tf.expand_dims(self.single_head(data), axis=2), 16, axis=3), axis=2)  # b 4096 16 8
        qkv = self.qkv_layer(x)  # b 4096 16 24
        qkv = tf.concat(tf.split(qkv, self.heads_num // 4, axis=3), axis=1)  # b 8192 16 12
        q, k, v = tf.split(qkv, 3, axis=3)  # b 8192 16 6
        scaled_attention = tf.einsum('bpek,bpak->bpea', q, k) * self.scaler_factor
        attention_weights = tf.nn.softmax(scaled_attention, axis=-1)  # b 8192 16 16
        attention = tf.matmul(attention_weights, v)  # b 8192 16 3

        # 将注意力矩阵还原为多头的形式
        attention = tf.squeeze(self.f1(attention), axis=3)
        attention = tf.concat(tf.split(attention, self.heads_num // 4, axis=1), axis=2)  # b 4096 64

        attention = self.f2(attention)

        return attention

    def get_prunable_weights(self):
        return [
                self.single_head.kernel, self.single_head.bias,
                self.qkv_layer.kernel, self.qkv_layer.bias,
                self.f1.kernel, self.f1.bias,
                self.f2.kernel, self.f2.bias,
                ]


@keras.utils.register_keras_serializable(package="DSWTgM")
class DistributedWindowAttention8_qkv(layers.Layer, PrunableLayer):
    def __init__(self, height, width, dropout_rate, heads_num=8, qkv_dim=6, shift_sign=False, merge=False,
                 shift_stride=-4,
                 mlp_hidden=128, name='DWA8', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.dropout_rate = dropout_rate
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.shift_sign = shift_sign
        self.merge = merge
        self.shift_stride = shift_stride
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
            'shift_sign': self.shift_sign,
            'merge': self.merge,
            'shift_stride': self.shift_stride,
            'mlp_hidden': self.mlp_hidden
        })
        return config

    def call(self, data):
        if self.shift_sign:
            data = tf.roll(data, shift=[self.shift_stride], axis=[2])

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

        x = tf.concat(tf.split(patches, 4, axis=1), axis=2)
        x = self.norm1(x)
        x = tf.concat(tf.split(x, 4, axis=2), axis=1)

        # 计算注意力矩阵并恢复为原来的形状
        x = self.attention(x)  # b 4096 16

        # 残差
        patches = patches + x  # b 4096 16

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
        # 若移动，则输出须复原
        if self.shift_sign:
            output = tf.roll(output, shift=[-self.shift_stride // self.divider],
                             axis=[2])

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
class TransambaBlock(layers.Layer, PrunableLayer):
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

        self.mamba = MambaPeripheral(self.mam_seg, d_model=16, n_rank=16, part=self.part, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, d_model=16, name=f'{name}_toi')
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

        # if self.merge:
        #     m1 = mout[:, 0::2, :]
        #     m2 = mout[:, 1::2, :]
        #     mout = tf.concat([m1, m2], axis=2)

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
class Transamba_out(layers.Layer, PrunableLayer):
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

        self.mamba = MambaPeripheral(self.mam_seg, d_model=16, n_rank=16, part=self.part, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, d_model=16, name=f'{name}_toi')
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
        mam = self.mamba(mam)

        # mamba变形部分
        mam = self.mamtoi(mam)
        mam = self.mamtov(mam)

        trans = self.window_transformer(trans, mam)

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


@keras.utils.register_keras_serializable(package="DSWTgM")
class TransambaBlock_1(layers.Layer, PrunableLayer):
    def __init__(self, height, width, heads_num, qkv_dim, mlp_hidden, mam_seg, dropout_rate, merge=True,
                 name='TM', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.mlp_hidden = mlp_hidden
        self.mam_seg = mam_seg
        self.dropout_rate = dropout_rate
        self.merge = merge

        # 神经网络部分
        self.window_transformer = DistributedWindowAttention8_vk(self.height, self.width, self.dropout_rate,
                                                                 heads_num=self.heads_num, qkv_dim=self.qkv_dim,
                                                                 merge=self.merge,
                                                                 mlp_hidden=self.mlp_hidden, name=f'{name}_wa')
        self.mamba = MambaPeripheral_1(self.mam_seg, d_model=16, n_rank=16, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, name=f'{name}_toi')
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

        # if self.merge:
        #     m1 = mout[:, 0::2, :]
        #     m2 = mout[:, 1::2, :]
        #     mout = tf.concat([m1, m2], axis=2)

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
class Transamba_out_1(layers.Layer, PrunableLayer):
    def __init__(self, height, width, heads_num, qkv_dim, mlp_hidden, mam_seg, dropout_rate, merge=True,
                 name='TM', **kwargs):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.heads_num = heads_num
        self.qkv_dim = qkv_dim
        self.mlp_hidden = mlp_hidden
        self.mam_seg = mam_seg
        self.dropout_rate = dropout_rate
        self.merge = merge

        # 神经网络部分
        self.window_transformer = DistributedWindowAttention8_vk(self.height, self.width, self.dropout_rate,
                                                                 heads_num=self.heads_num, qkv_dim=self.qkv_dim,
                                                                 merge=self.merge,
                                                                 mlp_hidden=self.mlp_hidden, name=f'{name}_wa')

        self.mamba = MambaPeripheral_1(self.mam_seg, d_model=16, n_rank=16, name=f"{name}_sm")
        self.mamtoi = MamToImage(self.height, self.width, self.mam_seg, name=f'{name}_toi')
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
            'merge': self.merge
        })
        return config

    def call(self, trans, mam):
        # trans = self.swin_transformer(trans)
        mam = self.mamba(mam)

        # mamba变形部分
        mam = self.mamtoi(mam)
        mam = self.mamtov(mam)

        trans = self.window_transformer(trans, mam)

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


"""
Model###################################################################################################################
"""

def ablation3_for_2016(data, mam_seg):
    trans, iq, ap = InitialProcessing16(segments=mam_seg)(data)

    iq = MambaPeripheral_mono(mam_seg, d_model=16, n_rank=16, part=2, name="iq1")(iq)
    iq = MambaPeripheral_mono(mam_seg, d_model=16, n_rank=16, part=2, name="iq2")(iq)
    iq = layers.Dense(4, name='dense1')(iq)

    result = layers.Flatten(name='flatten')(iq)
    result = layers.Dense(64,
                          # activation='leaky_relu',
                          name='dense2',
                          kernel_regularizer=regularizers.L2(1e-2)
                          )(result)
    result = layers.Dropout(0.125, name='dropout1')(result)
    result = layers.Dense(11, activation='softmax', name='output')(result)

    return result


def create_ablation3():
    input_signal = keras.Input((36, 128, 1))
    output = ablation3_for_2016(input_signal, 32)
    model = keras.Model(inputs=input_signal, outputs=output)
    return model




