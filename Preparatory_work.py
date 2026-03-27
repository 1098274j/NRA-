import numpy as np
import pickle
from load_utils import *
from trans_utils import extract_bursts

INPUT_DIR = r'/mnt/d/论文工作/WFGAN/datasets/pretrain'
NB_CLASSES = 100
SAMPLE_PER_CLASS = 10
OUTGOING_BURSTS_PATH = r'/mnt/d/论文工作/WFGAN/datasets/outgoing bursts'


def generate_outgoing_burst_subset():

    def load_data(dataset_dir=INPUT_DIR):
        data_dict = load_homepages_parallel(dataset_dir, NB_CLASSES, SAMPLE_PER_CLASS)
        data_dict, _ = convert_data_format(data_dict)
        def data_dict_format_transformation(data_dict):
            """将数据集从原始格式转换为目标格式"""
            data = {'time': [sample_dict['time'] for sample_dict in data_dict['data']],
                    'direction': [sample_dict['direction'] for sample_dict in data_dict['data']],
                    'label': data_dict['label']}
            return data
        data_dict = data_dict_format_transformation(data_dict)
        return data_dict

    data_dict = load_data()

    outgoing_bursts = []
    for time_seq, dire_seq in zip(data_dict['time'], data_dict['direction']):
        burst_dicts = extract_bursts(time_seq, dire_seq)
        outgoing_bursts += [b_dict for b_dict in burst_dicts if b_dict['direction'] == 1]

    def draw_outgoing_burst_sizes_cdf():
        import matplotlib.pyplot as plt
        """绘制传出突发大小分布图"""
        size_list = [len(burst_dict['times']) for burst_dict in outgoing_bursts]
        # print('突发大小第99百分位数：', np.percentile(np.array(size_list), 99))
        # size_bins = np.arange(0, np.percentile(np.array(size_list), 99), 1)
        size_bins = np.arange(0, 131, 1)  # 突发大小第99百分位数为17（绝大多数突发大小为1），远低于131
        # 绘制直方图，并使用对数坐标
        plt.hist(size_list, bins=size_bins, log=True)
        plt.title('Outgoing Burst Size Distribution')
        plt.xlabel('Outgoing burst size')
        plt.ylabel('Count (log scale)')
        plt.show()

    print(f'传出突发总数：{len(outgoing_bursts)}')
    draw_outgoing_burst_sizes_cdf()

    with open(transform_file_location(OUTGOING_BURSTS_PATH), 'wb') as f:
        pickle.dump(outgoing_bursts, f)


if __name__ == '__main__':
    generate_outgoing_burst_subset()

