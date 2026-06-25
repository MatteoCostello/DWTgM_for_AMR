import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from Data_Pipeline import DataGenerator2016 as generator
from Data_Pipeline import DataGenerator2016_predict as generator_p
import DWTgM as m

color = 'Blues'
category = 'model'

class_names = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

# 加载模型
model = tf.keras.models.load_model('model_to_evaluate/s46.keras')
model.load_weights('checkpoint/s46_ablation1.h5')

# 全局生成器##############################################################################################################
sample_num = 44000
batch_size = 110
test_generator = generator(sample_num, start_point=0, batch_size=batch_size, address_segment='test/', shuffle=False,
                           SNR=False)
predictor = generator_p(sample_num, start_point=0, batch_size=batch_size, address_segment='test/', SNR=False)
# 全局答案
y_test = np.repeat(np.linspace(0, 11, num=11, endpoint=False, dtype=np.int8), 20, axis=0)
y_test = np.reshape(np.repeat(np.expand_dims(y_test, axis=0), 200, axis=0), (44000, ))
# 全局生成器##############################################################################################################

# 模型评估
loss, accuracy = model.evaluate(test_generator, verbose=1)
print(f'Test Loss: {loss:.4f}')
print(f'Test Accuracy: {accuracy:.4f}')

# 获取预测结果
y_pred = model.predict(predictor)
y_pred_classes = np.argmax(y_pred, axis=1)  # 假设分类任务使用 softmax

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred_classes)

# 按行归一化
row_sums = cm.sum(axis=1)
row_sums = tf.repeat(tf.expand_dims(row_sums, axis=1), 11, axis=1)
cm_row_norm = cm.astype('float') / row_sums * 100
cm_1 = np.array(cm_row_norm).astype('float32')

# 生成注释文本（百分比）
annot = [[f"{value:.1f}" for value in row] for row in cm_row_norm]

# 可视化
plt.figure(figsize=(12, 12))
# 使用百分比矩阵作为热力图数据
heatmap = sns.heatmap(
    cm_1,  # 关键：传入百分比矩阵
    annot=annot,  # 组合文本
    fmt='',
    cmap=color,
    xticklabels=class_names,
    yticklabels=class_names,
    annot_kws={"size": 18, 'fontweight': 'bold'},
    vmin=0,        # 强制颜色范围 0-100%
    vmax=np.max(cm_row_norm),      # 与百分比范围匹配
    cbar_kws={'label': 'Percentage (%)',
              'shrink': 1})

# 调整坐标轴标签
heatmap.set_xlabel('Predicted Label', fontsize=18)
heatmap.set_ylabel('True Label', fontsize=18)
heatmap.set_title(f'Overall accuracy:{accuracy*100:.1f}%',
                  fontsize=25, pad=0, fontweight='bold')

# 调整色条字体大小
cbar = heatmap.collections[0].colorbar  # 获取色条对象
# 设置色条标签字体大小
cbar.set_label("Percentage (%)", fontsize=18)
# 设置色条刻度字体大小
cbar.ax.tick_params(labelsize=18)

plt.xticks(rotation=90, fontsize=15, fontweight='bold')
plt.yticks(rotation=0, fontsize=15, fontweight='bold')

plt.savefig(f'matrix_png/16[{category}]_all.png')


# 以上为混淆矩阵图，以下为循环绘制#############################################################################################
sample_num = 2200
batch_size = 110
y_test = np.linspace(0, 11, num=11, endpoint=False, dtype=np.int8)
y_test = np.reshape(np.repeat(np.expand_dims(y_test, axis=0), 200, axis=0), (2200,))

loss_table = np.zeros((20, ), dtype=np.float32)
accuracy_table = np.zeros((20, ), dtype=np.float32)
# 循环
for i in range(20):
    # 信噪比限定生成器########################################################################################################
    test_generator = generator(sample_num, start_point=i, batch_size=batch_size, address_segment='test/',
                               shuffle=False,
                               SNR=True)
    predictor = generator_p(sample_num, start_point=i, batch_size=batch_size, address_segment='test/', SNR=True)
    # 信噪比限定生成器#########################################################################################################

    # 模型评估
    loss, accuracy = model.evaluate(test_generator, verbose=1)
    loss_table[i] = loss
    accuracy_table[i] = accuracy
    print(f'Test Loss: {loss:.4f}')
    print(f'Test Accuracy: {accuracy:.4f}')

    # 获取预测结果
    y_pred = model.predict(predictor)
    y_pred_classes = np.argmax(y_pred, axis=1)  # 假设分类任务使用 softmax

    # 计算混淆矩阵
    cm = confusion_matrix(y_test, y_pred_classes)

    # 按行归一化
    row_sums = cm.sum(axis=1)
    row_sums = tf.repeat(tf.expand_dims(row_sums, axis=1), 11, axis=1)
    cm_row_norm = cm.astype('float') / row_sums * 100
    cm_1 = np.array(cm_row_norm).astype('float32')

    # 生成注释文本（百分比）
    annot = [[f"{value:.1f}" for value in row] for row in cm_row_norm]

    # 可视化
    plt.figure(figsize=(12, 12))

    # 使用百分比矩阵作为热力图数据
    heatmap = sns.heatmap(
        cm_1,  # 关键：传入百分比矩阵
        annot=annot,  # 组合文本
        fmt='',
        cmap=color,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 18, 'fontweight': 'bold'},
        vmin=0,  # 强制颜色范围 0-100%
        vmax=np.max(cm_row_norm),  # 与百分比范围匹配
        cbar_kws={'label': 'Percentage (%)',
                  'shrink': 1})

    # 调整坐标轴标签
    heatmap.set_xlabel('Predicted Label', fontsize=18)
    heatmap.set_ylabel('True Label', fontsize=18)
    heatmap.set_title(f'Accuracy:{accuracy * 100:.1f}%, SNR={(i-10)*2}dB',
                      fontsize=25, pad=0, fontweight='bold')

    # 调整色条字体大小
    cbar = heatmap.collections[0].colorbar  # 获取色条对象
    # 设置色条标签字体大小
    cbar.set_label("Percentage (%)", fontsize=18)
    # 设置色条刻度字体大小
    cbar.ax.tick_params(labelsize=18)

    plt.xticks(rotation=90, fontsize=15, fontweight='bold')
    plt.yticks(rotation=0, fontsize=15, fontweight='bold')

    plt.savefig(f'matrix_png/16{category}_{(i-10)*2}dB.png')

data = np.concatenate([accuracy_table, loss_table], axis=0)
with open(f'matrix_png/16{category}_data.npy', 'wb') as f:
    np.save(f, data)


















