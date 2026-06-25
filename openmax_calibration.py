import tensorflow as tf
from tensorflow import keras
import numpy as np
import pickle
import scipy.spatial.distance as spd
from scipy.stats import weibull_min
import Model_non_softmax as m

model_name = 'Openmax'

predict_model = m.create_model()
non_soft_model = m.create_openmax()
checkpoint_filepath = 'checkpoint/' + model_name +'.h5'
predict_model.load_weights(checkpoint_filepath)
non_soft_model.load_weights(checkpoint_filepath)

predict_model.compile(
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0),
              optimizer=keras.optimizers.Adam(learning_rate=1e-4),
              metrics=['accuracy'])
non_soft_model.compile(
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0),
              optimizer=keras.optimizers.Adam(learning_rate=1e-4),
              metrics=['accuracy'])

predict_model.summary()

x_batches = np.zeros((13200, 34, 128, 1), dtype=np.float32)
y_batches = np.repeat(np.arange(0, 11), 1200, axis=0)
for i in range(33600, 33600+13200):
    address = 'dataset/d'+str(i)+'.npy'
    with open(address, 'rb') as f:
        data = np.load(f)
    x_batches[i-33600] = data

def calibrate_model(x_batches, y_batches, predict_model, logit_model, num_classes=11, tail_size=20):
    """
    1. 提取正确分类样本的 Logits
    2. 计算每个类的均值向量 (MAV)
    3. 拟合 Weibull 分布
    """
    # 容器：存储每个类别的 Logits 的字典
    # 也就是 model.layers[-1].output，而不是经过 Softmax 后的概率
    class_logits = {i: [] for i in range(num_classes)}

    logits = logit_model.predict(x_batches)
    predictions = np.argmax(predict_model.predict(x_batches), axis=1)

    predictions = np.array(predictions)
    print(predictions.shape)
    print(predictions)

    # 1. 遍历训练集，筛选正确样本
    for j in range(13200):
        if predictions[j] == y_batches[j]:
            class_logits[y_batches[j]].append(logits[j])

    # 2. 计算 MAV (均值激活向量) 和 3. 拟合 Weibull
    mavs = np.zeros((num_classes, num_classes))  # shape: (11, 11)
    weibull_models = {}

    for c in range(num_classes):
        # 将该类所有正确样本堆叠
        logits_c = np.array(class_logits[c])
        print(logits_c.shape)

        if len(logits_c) == 0:
            print(f"警告: 类别 {c} 没有正确分类的样本，无法校准。")
            continue

        # 计算均值中心
        mav = np.mean(logits_c, axis=0)
        mavs[c] = mav

        # 计算距离：该类所有样本到该类中心的距离 (使用欧式距离或余弦距离)
        # OpenMax 原文通常使用 distance between features
        dists = []
        for logit in logits_c:
            # 这里计算的是 logit 向量到 mav 向量的距离
            d = spd.euclidean(logit, mav)
            dists.append(d)

        dists = np.array(dists)

        # 只取尾部 (Tail) 距离最大的样本来拟合
        # 极值理论关注的是边缘分布
        tail_data = np.sort(dists)[-tail_size:]

        # 拟合 Weibull 分布
        # 注意：这里使用 scipy 简化模拟，正规 OpenMax 请使用 libmr.MR()
        # libmr 用法: mr = libmr.MR(); mr.fit_high(tail_data, len(tail_data))
        params = weibull_min.fit(tail_data)
        weibull_models[c] = params  # (shape, loc, scale)

    print("校准完成。")
    return mavs, weibull_models

mavs, weibull_model = calibrate_model(x_batches, y_batches, predict_model, non_soft_model, 11, 40)
# print(mavs.shape)
# print(weibull_model)
# with open('calibration/mavs.npy', 'wb') as f:
#     np.save(f, mavs)
# with open('calibration/weibull.pkl', 'wb') as f:
#     pickle.dump(weibull_model, f)
# with open('calibration/weibull.pkl', 'rb') as f:
#     data = pickle.load(f)
# print(data)

def compute_openmax_probability(logits, mavs, weibull_models, alpha=10):
    """
    logits: 单个样本的输出向量 (shape: 11,)
    mavs: 各类的中心 (shape: 11, 11)
    weibull_models: 拟合好的分布参数
    alpha: OpenMax 的超参数，用于确定要修正多少个 top-k 类
    """
    num_classes = len(mavs)

    # 1. 找到该样本 Logits 值最大的 alpha 个类别 (Top-K)
    # 我们只修正分数最高的几个类，其他的认为概率太小忽略不计
    sorted_indices = np.argsort(logits)[::-1]  # 降序排列的索引
    alpha_indices = sorted_indices[:alpha]

    # 权重存储
    weights = np.ones(num_classes)

    # 2. 对 Top-alpha 的类别进行分数修正（校准）
    for class_idx in alpha_indices:
        mav = mavs[class_idx]
        dist = spd.euclidean(logits, mav)  # 计算当前样本到该类中心的距离

        # 获取该类的 Weibull 参数
        if class_idx not in weibull_models: continue
        shape, loc, scale = weibull_models[class_idx]

        # 计算属于该类的概率衰减权重
        # w = 1 - CDF(dist)，距离越远，CDF越大，权重 w 越小
        # 意味着：虽然 Logit 很高，但是离中心太远了，所以我要扣分
        w_score = 1 - weibull_min.cdf(dist, shape, loc, scale)

        # 修正权重逻辑 (简化版，根据原文公式 5-7)
        # 原始分数越高，weight 越重要
        weights[class_idx] = w_score

        # 3. 计算修正后的激活向量 (Revised Activation)
    revised_logits = logits * weights

    # 4. 计算“未知类”的激活值
    # 那些被扣掉的分数 (1-w) * logits 累加起来，变成未知类的分数
    unknown_logit = np.sum(logits * (1 - weights))

    # 5. 拼接成 12 维向量 [class_0, ..., class_10, unknown]
    final_logits = np.append(revised_logits, unknown_logit)

    # 6. 计算最终的 OpenMax 概率 (Softmax)
    # 注意：这里已经是 12 类了
    openmax_probs = np.exp(final_logits) / np.sum(np.exp(final_logits))

    return openmax_probs


# 封装成一个预测函数，批量处理
def predict_with_openmax(model, x_test, mavs, models):
    # 1. 获取 11 维的基础 Logits
    logits_11 = model.predict(x_test)  # shape (N, 11)

    openmax_preds = []

    # 2. 逐个样本计算 OpenMax
    for i in range(len(logits_11)):
        prob_12 = compute_openmax_probability(logits_11[i], mavs, models)
        openmax_preds.append(prob_12)

    return np.array(openmax_preds)  # shape (N, 12)



