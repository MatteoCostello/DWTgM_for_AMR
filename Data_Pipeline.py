import numpy as np
import tensorflow as tf
import keras


class DataGenerator2018(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='all_18/', dim=(20, 1024, 1),
                 n_classes=24, shuffle=True, SNR=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.start_point = start_point
        self.dim = dim
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.SNR = SNR
        self.on_epoch_end()

        self.key_address = 'all_18/' + self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]))
        y = np.zeros((self.batch_size, ))
        for i in range(self.batch_size):
            address = 'data2018/' + self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            y[i] = self.key[indexes[i]]

        return x, tf.keras.utils.to_categorical(y, num_classes=self.n_classes)

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.SNR:
            end_point = 26 * self.sample_num + self.start_point
            self.indexes = np.arange(int(self.start_point), int(end_point), 26)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
            if self.shuffle == True:
                np.random.shuffle(self.indexes)


########################################
class DataGenerator2016(tf.keras.utils.Sequence):
    # 'Generates data2016_wrong_order for Keras'
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='all_16/', dim=(34, 128, 1),
                 n_classes=11, shuffle=True, SNR=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.SNR = SNR
        self.on_epoch_end()

        self.key_address = self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        y = np.zeros((self.batch_size, ), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            y[i] = self.key[indexes[i]]

        return x, tf.keras.utils.to_categorical(y, num_classes=self.n_classes)

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.SNR:
            end_point = 20 * self.sample_num + self.start_point
            self.indexes = np.arange(int(self.start_point), int(end_point), 20)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
            if self.shuffle == True:
                np.random.shuffle(self.indexes)


########################################
class DataGenerator2018_predict(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='all_16/', dim=(20, 1024, 1),
                 n_classes=24, SNR=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.start_point = start_point
        self.dim = dim
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.SNR = SNR
        self.on_epoch_end()

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]))
        for i in range(self.batch_size):
            address = 'data2018/' + self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)

        return x

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.SNR:
            end_point = 26 * self.sample_num + self.start_point
            self.indexes = np.arange(int(self.start_point), int(end_point), 26)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))


########################################
class DataGenerator2016_predict(tf.keras.utils.Sequence):
    # 'Generates data2016_wrong_order for Keras'
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='all_16/', dim=(34, 128, 1),
                 n_classes=11, SNR=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.SNR = SNR
        self.on_epoch_end()

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            # y[i] = self.key[indexes[i]]

        return x

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.SNR:
            end_point = 20 * self.sample_num + self.start_point
            self.indexes = np.arange(int(self.start_point), int(end_point), 20)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))


########################################
class DataGenerator_Openmax(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='dataset/', dim=(34, 128, 1),
                 n_classes=11, shuffle=True, scene=False, is_train=True, is_calibration=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.scene = scene
        self.is_train = is_train
        self.is_calibration = is_calibration
        self.on_epoch_end()

        self.key_address = self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        y = np.zeros((self.batch_size, ), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            y[i] = self.key[indexes[i]]

        return x, tf.keras.utils.to_categorical(y, num_classes=self.n_classes+int(self.is_calibration))

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.is_train:
            interval = 1400
        else:
            interval = 600
        if self.scene:
            single_length = self.sample_num // (11 + int(self.is_calibration))
            overfloat = self.sample_num % (11 + int(self.is_calibration))
            self.indexes = np.arange(int(self.start_point), int(self.start_point + single_length + overfloat), dtype=np.int32)
            for i in range(1, 11+int(self.is_calibration)):
                self.indexes = np.concatenate([self.indexes, self.indexes[0:single_length] + i*interval*2], axis=0)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)


class DataGenerator_Openmax_predict(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='dataset/', dim=(34, 128, 1),
                 n_classes=11, shuffle=True, scene=False, is_train=True, is_calibration=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.scene = scene
        self.is_train = is_train
        self.is_calibration = is_calibration
        self.on_epoch_end()

        self.key_address = self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        # y = np.zeros((self.batch_size, ), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            # y[i] = self.key[indexes[i]]

        return x

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.is_train:
            interval = 1400
        else:
            interval = 600
        if self.scene:
            single_length = self.sample_num // (11 + int(self.is_calibration))
            overfloat = self.sample_num % (11 + int(self.is_calibration))
            self.indexes = np.arange(int(self.start_point), int(self.start_point + single_length + overfloat), dtype=np.int32)
            for i in range(1, 11+int(self.is_calibration)):
                self.indexes = np.concatenate([self.indexes, self.indexes[0:single_length] + i*interval*2], axis=0)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)


########################################
class DataGenerator_Openmax1(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='dataset/', dim=(34, 128, 1),
                 n_classes=11, shuffle=True, scene=False, is_train=True, is_calibration=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.scene = scene
        self.is_train = is_train
        self.is_calibration = is_calibration
        self.on_epoch_end()

        self.key_address = self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        y = np.zeros((self.batch_size, ), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            y[i] = self.key[indexes[i]]

        return x, tf.keras.utils.to_categorical(y, num_classes=self.n_classes+int(self.is_calibration))

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.is_train:
            interval = 1400
        else:
            interval = 600
        if self.scene:
            single_length = self.sample_num // ((11 + int(self.is_calibration))*2)
            overfloat = self.sample_num % ((11 + int(self.is_calibration))*2)
            self.indexes = np.arange(int(self.start_point), int(self.start_point + single_length + overfloat), dtype=np.int32)
            for i in range(1, (11+int(self.is_calibration))*2):
                self.indexes = np.concatenate([self.indexes, self.indexes[0:single_length] + i*interval], axis=0)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)


class DataGenerator_Openmax_predict1(tf.keras.utils.Sequence):
    def __init__(self, sample_num, start_point=0, batch_size=32, address_segment='dataset/', dim=(34, 128, 1),
                 n_classes=11, shuffle=True, scene=False, is_train=True, is_calibration=False):
        # 'Initialization'
        self.sample_num = sample_num
        self.dim = dim
        self.start_point = start_point
        self.batch_size = batch_size
        self.address_segment = address_segment
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.scene = scene
        self.is_train = is_train
        self.is_calibration = is_calibration
        self.on_epoch_end()

        self.key_address = self.address_segment + 'key.npy'
        self.key = np.load(self.key_address)

    def __len__(self):
        # 'Denotes the number of batches per epoch'
        return int(np.floor(self.sample_num / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        x = np.zeros((self.batch_size, self.dim[0], self.dim[1], self.dim[2]), dtype=np.float32)
        # y = np.zeros((self.batch_size, ), dtype=np.float32)
        for i in range(self.batch_size):
            address = self.address_segment + 'd' + str(indexes[i]) + '.npy'
            x[i] = np.load(address)
            # y[i] = self.key[indexes[i]]

        return x

    def on_epoch_end(self):
        # 'Updates indexes after each epoch'
        if self.is_train:
            interval = 1400
        else:
            interval = 600
        if self.scene:
            single_length = self.sample_num // ((11 + int(self.is_calibration)) * 2)
            overfloat = self.sample_num % ((11 + int(self.is_calibration)) * 2)
            self.indexes = np.arange(int(self.start_point), int(self.start_point + single_length + overfloat),
                                     dtype=np.int32)
            for i in range(1, (11 + int(self.is_calibration)) * 2):
                self.indexes = np.concatenate([self.indexes, self.indexes[0:single_length] + i * interval], axis=0)
        else:
            self.indexes = np.arange(int(self.start_point), int(self.sample_num + self.start_point))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)



