import torch
import torch.nn as nn
import torch.optim as optim
import math
import datetime
import logging
from DF.models.DF import DFNet
from load_utils import *
from data_utils import *
from sklearn.metrics import precision_score, recall_score, f1_score

NB_CLASSES = 101  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 128  # Batch size
LR = 0.002  # Learning rate
NB_EPOCH = 200   # Number of training epoch

val_sample_fg = 50
test_sample_fg = 100
extra_sample_bg = 0

BGSET_DIR = r'/mnt/d/论文工作/WFGAN/datasets/background'
DATASET_DIR = r'/mnt/d/论文工作/WFGAN/datasets/homepage'
# DATASET_DIR = r'/mnt/d/论文工作/WFGAN/datasets/subpages'
# ==============================================================================================
# Single experiment settings
train_sample_fg = 90
extra_sample_bg = 0
MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
REPEAT_TIMES = 5
# MODE = 'train'   # train: train&val at DATASET_DIR
# MODE = 'test'   # test: test at DATASET_DIR
MODEL_PATH = rf'./checkpoints/open_world-no_aug-{os.path.basename(DATASET_DIR)}-N{train_sample_fg}-best.pth'
# ==============================================================================================
# Multiple repeat experiment settings
# MODE = 'multiple repeat'   # repeat multiple experiment settings
# REPEAT_TIMES = 5
# # train_fg_samples = [1,5,10,20,90]
# # extra_bg_samples = [0]
# # extra_bg_samples = [0, 40000, 90000, 190000, 490000]
#
# train_fg_samples = [20, 90]
# extra_bg_samples = [0, 40000]
# ==============================================================================================
VERBOSE = 2  # Output display mode
INPUT_SHAPE = (INPUT_LEN, 1)
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_sample_bg):
    fg_sample_per_class = train_sample_fg + val_sample_fg + test_sample_fg
    bg_num_sample = (NB_CLASSES - 1) * fg_sample_per_class + extra_bg_sample
    full_dict = load_data_dict_open_world(dataset_dir, NB_CLASSES, fg_sample_per_class,
                                          BGSET_DIR, bg_num_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset_openworld(full_dict, NB_CLASSES,
                                                                             train_sample_fg, val_sample_fg, test_sample_fg)
    train_data_dict['data'] = [sample_dict['direction'] for sample_dict in train_data_dict['data']]
    val_data_dict['data'] = [sample_dict['direction'] for sample_dict in val_data_dict['data']]
    test_data_dict['data'] = [sample_dict['direction'] for sample_dict in test_data_dict['data']]
    return train_data_dict, val_data_dict, test_data_dict


def train_val():
    train_data, val_data, _ = load_data()

    train_size = len(train_data['data'])
    train_indexes = np.arange(train_size)
    np.random.shuffle(train_indexes)
    train_generator = DataGenerator().generate(train_data, train_indexes, BATCH_SIZE, INPUT_LEN)

    val_size = len(val_data['data'])
    val_indexes = np.arange(val_size)
    np.random.shuffle(val_indexes)
    val_generator = DataGenerator().generate(val_data, val_indexes, BATCH_SIZE, INPUT_LEN)

    print("Building and training DF model")
    model = DFNet(input_shape=INPUT_SHAPE, classes=NB_CLASSES).cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adamax(model.parameters(), lr=LR)

    nb_train_iter = math.ceil(train_size / BATCH_SIZE)
    nb_val_iter = math.ceil(val_size / BATCH_SIZE)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        nb_iter = 0
        for x, y in train_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            nb_iter += 1
            if nb_iter == nb_train_iter:
                break

        model.eval()
        nb_iter = 0
        total_samples = 0  # to keep track of the total samples processed
        val_true_labels = []
        val_pred_labels = []

        for x, y in val_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            total_samples += current_batch_size
            # 收集每个批次真实标签与预测结果
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(predicted.cpu().numpy())

            nb_iter += 1
            if nb_iter == nb_val_iter:
                break

        # 计算验证集各项指标
        accuracy = np.mean(np.array(val_true_labels) == np.array(val_pred_labels)) * 100
        precision = precision_score(val_true_labels, val_pred_labels, average='macro') * 100
        recall = recall_score(val_true_labels, val_pred_labels, average='macro') * 100
        f1 = f1_score(val_true_labels, val_pred_labels, average='macro') * 100
        print('Epoch', epoch)
        print("Validation Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%".format(
            accuracy, precision, recall, f1))

        if f1 >= best_score:
            best_score = f1
            torch.save({'state_dict': model.state_dict()}, MODEL_PATH)
        print('Best F1 Score: ', best_score)


def test(extra_bg_sample):
    _, _, test_data = load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_bg_sample)

    test_size = len(test_data['data'])
    test_indexes = np.arange(test_size)
    np.random.shuffle(test_indexes)
    test_generator = DataGenerator().generate(test_data, test_indexes, BATCH_SIZE, INPUT_LEN)

    print("Evaluating DF model")
    model = DFNet(input_shape=INPUT_SHAPE, classes=NB_CLASSES).cuda()
    state_dict = torch.load(MODEL_PATH)['state_dict']
    model.load_state_dict(state_dict)

    nb_test_iter = math.ceil(test_size / BATCH_SIZE)
    model.eval()
    test_true_labels, test_pred_labels = [], []
    nb_iter = 0
    total_samples = 0  # to keep track of the total samples processed

    for x, y in test_generator:
        inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
        labels = torch.tensor(y, dtype=torch.long).cuda()
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)

        current_batch_size = inputs.size(0)
        total_samples += current_batch_size

        test_true_labels.extend(labels.cpu().numpy())
        test_pred_labels.extend(predicted.cpu().numpy())

        nb_iter += 1
        if nb_iter == nb_test_iter:
            break

    # 计算测试集各项指标
    accuracy = np.mean(np.array(test_true_labels) == np.array(test_pred_labels)) * 100
    precision = precision_score(test_true_labels, test_pred_labels, average='macro') * 100
    recall = recall_score(test_true_labels, test_pred_labels, average='macro') * 100
    f1 = f1_score(test_true_labels, test_pred_labels, average='macro') * 100

    print("extra_sample_bg:", extra_bg_sample)
    print("Test Accuracy: {:.2f}%".format(accuracy))
    print("Test Precision: {:.2f}%".format(precision))
    print("Test Recall: {:.2f}%".format(recall))
    print("Test F1 Score: {:.2f}%".format(f1))

    return accuracy, precision, recall, f1


def repeat_experiment(extra_bg_samples):
    timestamp = datetime.datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    dataset_name = os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else MODE
    log_filename = f'{RESULTS_DIR}/open_world-no_aug-{dataset_name}-N{train_sample_fg}' \
                   f'-extra_bg{extra_bg_samples}-{timestamp}.log'
    # 创建logger对象
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_filename, 'a')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M')  # 显示小时和分钟
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    scores_dict = {f'extra_bg{ex_bg_num}':
                       {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-score': []} for ex_bg_num in
                   extra_bg_samples}
    logger.info(f"N={train_sample_fg}")
    for i in range(REPEAT_TIMES):
        print(f"Running experiment iteration {i+1}/{REPEAT_TIMES}")
        train_val()
        for ex_bg_num in extra_bg_samples:
            acc, pre, rec, f1 = test(extra_bg_sample=ex_bg_num)
            scores_dict[f"extra_bg{ex_bg_num}"]['Accuracy'].append(acc)
            scores_dict[f"extra_bg{ex_bg_num}"]['Precision'].append(pre)
            scores_dict[f"extra_bg{ex_bg_num}"]['Recall'].append(rec)
            scores_dict[f"extra_bg{ex_bg_num}"]['F1-score'].append(f1)
            summary = f"NO.{i+1} extra_bg{ex_bg_num} Test Score: "
            for metric, score in scores_dict[f"extra_bg{ex_bg_num}"].items():
                summary += f'{metric}: {score[i]:.2f}, '
            logger.info(summary)
    for ex_bg_num in extra_bg_samples:
        logger.info(f'extra_bg{ex_bg_num} results:')
        print(f'extra_bg{ex_bg_num} results:')
        for metric, scores in scores_dict[f"extra_bg{ex_bg_num}"].items():
            avg_score = np.mean(scores)
            std_score = np.std(scores)
            summary = f"Average {metric}: {avg_score:.2f}, Standard Deviation: {std_score:.2f}"
            logger.info(summary)
            print(summary)


if __name__ == '__main__':
    import time
    start = time.time()
    if MODE == 'train':
        train_val()
        test(extra_sample_bg)
    elif MODE == 'test':
        test(extra_sample_bg)
    else:
        if MODE == 'single repeat':
            repeat_experiment([extra_sample_bg])
        elif MODE == 'multiple repeat':
            for sample in train_fg_samples:
                # 更新全局变量
                train_sample_fg = sample
                # 同时更新模型保存路径，确保不同组合的实验结果不会相互覆盖
                MODEL_PATH = rf'./checkpoints/open_world-no_aug-{os.path.basename(DATASET_DIR)}-N{train_sample_fg}-best.pth'
                print(f"Running experiment with train_sample = {train_sample_fg}")
                # 执行训练和测试
                repeat_experiment(extra_bg_samples)

    end = time.time()
    print(end - start, 's')
