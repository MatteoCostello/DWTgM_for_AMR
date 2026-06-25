import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from Data_Pipeline import DataGenerator2018 as generator
from Data_Pipeline import DataGenerator2018_predict as generator_p

color = 'Blues'
category = 'model'
class_names = ['OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '16APSK', '32APSK', '64APSK',
               '128APSK', '16QAM', '32QAM', '64QAM', '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC',
               'AM-DSB-SC', 'FM', 'GMSK', 'OQPSK']

# 加载模型
model = tf.keras.models.load_model('model_to_evaluate/model8.keras')
model.load_weights('checkpoint/2018/s18_2.h5')

# # 全局生成器##############################################################################################################
sample_num = 119808
batch_size = 64
test_generator = generator(sample_num, start_point=479232, batch_size=batch_size, address_segment='all_16/', shuffle=False,
                           SNR=False)
predictor = generator_p(sample_num, start_point=479232, batch_size=batch_size, address_segment='all_16/', SNR=False)
# # 全局答案
y_test = np.repeat(np.linspace(0, 24, num=24, endpoint=False, dtype=np.int8), 26, axis=0)
y_test = np.reshape(np.repeat(np.expand_dims(y_test, axis=0), 192, axis=0), (119808, ))
# # 全局生成器##############################################################################################################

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
row_sums = tf.repeat(tf.expand_dims(row_sums, axis=1), 24, axis=1)
cm_row_norm = cm.astype('float') / row_sums * 100
cm_1 = np.array(cm_row_norm).astype('float32')

# 生成注释文本（百分比）
annot = [[f"{value:.1f}" for value in row] for row in cm_row_norm]

# 可视化
plt.figure(figsize=(24, 24))
# 使用百分比矩阵作为热力图数据
heatmap = sns.heatmap(
    cm_1,  # 关键：传入百分比矩阵
    annot=annot,  # 组合文本
    fmt='',
    cmap=color,
    xticklabels=class_names,
    yticklabels=class_names,
    annot_kws={"size": 18,
               'fontweight': 'bold'
               },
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

plt.savefig(f'matrix_png/18{category}_all.png')


# 以上为混淆矩阵图，以下为循环绘制#############################################################################################
sample_num = 4608
batch_size = 64
# 单一信噪比答案
y_test = np.linspace(0, 24, num=24, endpoint=False, dtype=np.int8)
y_test = np.reshape(np.repeat(np.expand_dims(y_test, axis=0), 192, axis=0), (4608,))

loss_table = np.zeros((26, ), dtype=np.float32)
accuracy_table = np.zeros((26, ), dtype=np.float32)

# 循环
for i in range(26):
    # 信噪比限定生成器########################################################################################################
    test_generator = generator(sample_num, start_point=479232 + i, batch_size=batch_size, address_segment='all_16/',
                               shuffle=False, SNR=True)
    predictor = generator_p(sample_num, start_point=479232 + i, batch_size=batch_size, address_segment='all_16/', SNR=True)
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
    row_sums = tf.repeat(tf.expand_dims(row_sums, axis=1), 24, axis=1)
    cm_row_norm = cm.astype('float') / row_sums * 100
    cm_1 = np.array(cm_row_norm).astype('float32')

    # 生成注释文本（百分比）
    annot = [[f"{value:.1f}" for value in row] for row in cm_row_norm]

    # 可视化
    plt.figure(figsize=(24, 24))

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

    plt.savefig(f'matrix_png/18{category}_{(i-10)*2}dB.png')

data = np.concatenate([accuracy_table, loss_table], axis=0)
with open(f'matrix_png/18{category}_data.npy', 'wb') as f:
    np.save(f, data)


















