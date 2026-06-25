import tensorflow as tf
from tensorflow import keras
import numpy as np
import Model_non_softmax as m
from Data_Pipeline import DataGenerator_Openmax as generator

sample_num = 30800
valid_sample = 13200
batch_size = 64
model_name = 'Openmax'

# Generators
training_generator = generator(sample_num, start_point=0, batch_size=batch_size, address_segment='dataset/',
                               shuffle=True, scene=False, is_train=True, is_calibration=False)
validation_generator = generator(valid_sample, start_point=33600, batch_size=batch_size, address_segment='dataset/',
                                 shuffle=True, scene=False, is_train=False, is_calibration=False)

class HalcyonCallback(tf.keras.callbacks.Callback):
    def __init__(self, patience=5, factor=0.5, lr_limit=2e-6, save_path='chapterfour/checkpoint/model.h5'):
        super(HalcyonCallback, self).__init__()
        # self.monitor = monitor          # 监控的指标（如 'val_loss' 或 'loss'）
        self.patience = patience        # 容忍的停滞 epoch 数
        self.factor = factor            # 学习率衰减因子
        self.lr_limit = lr_limit
        self.save_path = save_path      # 模型保存路径
        self.wait = 0                   # 计数器，记录连续停滞的 epoch 数
        self.best_loss = float('inf')   # 记录最佳损失值
        self.best_accuracy = 0
        self.current_lr = None         # 记录当前学习率

        # # 创建保存目录（如果不存在）
        # os.makedirs(self.save_path, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        # 获取当前监控的损失值
        # current_loss = logs.get('val_loss')
        current_accuracy = logs.get('val_accuracy')

        if self.current_lr < self.lr_limit:
            self.model.stop_training = True  # 触发早停
            print(f"\nEpoch {epoch + 1}: 早停触发")

        # 检查损失是否下降
        if current_accuracy > self.best_accuracy:
            # self.best_loss = current_loss
            self.best_accuracy = current_accuracy
            self.wait = 0  # 重置计数器
            # 保存最佳模型（仅保存权重）
            self.model.save_weights(self.save_path, overwrite=True)
            print(f"\nEpoch {epoch+1}: 保存最佳模型")
        else:
            self.wait += 1
            print(f"\nEpoch {epoch+1}: 结果非最优，计数器 {self.wait}/{self.patience}")

        # 如果连续 patience 次未下降，调整学习率并保存当前模型
        if self.wait >= self.patience:
            # 获取当前学习率并减半
            self.current_lr = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
            new_lr = self.current_lr * self.factor
            tf.keras.backend.set_value(self.model.optimizer.learning_rate, new_lr)
            print(f"\nEpoch {epoch+1}: 学习率从 {self.current_lr} 降至 {new_lr}。")

            # # 保存当前模型（包含结构和权重）
            # model_save_path = os.path.join(self.save_path, f'model_lr_{new_lr}_epoch_{epoch+1}.h5')
            # self.model.save(model_save_path)
            # print(f"Epoch {epoch+1}: 保存调整学习率后的模型至 {model_save_path}")

            self.wait = 0  # 重置计数器

    def on_train_begin(self, logs=None):
        # 初始化学习率
        self.current_lr = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
        print(f"训练开始，初始学习率为 {self.current_lr}")

# 构建callback组件
checkpoint_filepath = 'checkpoint/' + model_name +'.h5'
model_checkpoint_callback = HalcyonCallback(
    patience=5,
    factor=0.5,
    lr_limit=2e-6,
    save_path=checkpoint_filepath
)

model = m.create_model()
model.load_weights(checkpoint_filepath)

model.compile(
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0),
              optimizer=keras.optimizers.Adam(learning_rate=1e-4),
              metrics=['accuracy'])

model.summary()

model.fit(training_generator,
          validation_data=validation_generator,
          steps_per_epoch=sample_num // batch_size,
          validation_steps=valid_sample // batch_size,
          epochs=250, callbacks=[model_checkpoint_callback])

# 保存模型
save_address = 'checkpoint/' + model_name + '.keras'
model.save(save_address, overwrite=True)














