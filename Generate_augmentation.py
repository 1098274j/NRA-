import numpy as np
import pickle
from load_utils import *

# INPUT_DIR = r'/mnt/d/论文工作/WFGAN/datasets/homepage'
INPUT_DIR = r'/mnt/d/论文工作/WFGAN/datasets/subpages'
OUTPUT_DIR = r'/mnt/d/论文工作/WFGAN/datasets/augment'


TRAIN_SAMPLE = 90
VAL_SAMPLE = 50
TEST_SAMPLE = 100
NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length


def load_data(dataset_dir=INPUT_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, TRAIN_SAMPLE + VAL_SAMPLE + TEST_SAMPLE)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, VAL_SAMPLE, TEST_SAMPLE)

    def data_dict_format_transformation(data_dict):
        """
        将数据集从原始格式转换为目标格式。
        """
        data_dict['direction'] = [sample_dict['direction'] for sample_dict in data_dict['data']]
        data_dict['time'] = [sample_dict['time'] for sample_dict in data_dict['data']]
        data_dict['label'] = data_dict['label']
        data = {'time': [], 'direction': [], 'label': []}
        for time_seq, direction_seq, label in zip(data_dict['time'], data_dict['direction'], data_dict['label']):
            # 将处理后的数据添加到结果字典中
            if len(time_seq) >= INPUT_LEN or len(direction_seq) >= INPUT_LEN:
                data['time'].append(time_seq[:INPUT_LEN])
                data['direction'].append(direction_seq[:INPUT_LEN])
            else:
                data['time'].append(
                    np.pad(time_seq, (0, INPUT_LEN - len(time_seq)), 'constant', constant_values=(0, 0)))
                data['direction'].append(
                    np.pad(direction_seq, (0, INPUT_LEN - len(direction_seq)), 'constant', constant_values=(0, 0)))
            data['label'].append(label)
        return data

    val_data_dict = data_dict_format_transformation(val_data_dict)
    train_data_dict = data_dict_format_transformation(train_data_dict)
    test_data_dict = data_dict_format_transformation(test_data_dict)

    return train_data_dict, val_data_dict, test_data_dict


def apply_transformation(data_dict, method):
    if method == 'Oscar Intra-sample augmentation':
        pass

    return transformed_data_dict

