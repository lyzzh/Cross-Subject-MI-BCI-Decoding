from BCI2B.b_dataloader import BCICompetition4Set2B, extract_segment_trial
from BCI2A.data_preprocess import preprocess4mi, mne_apply, bandpass_cnt
import os
import numpy as np

# ========================= BCIIV2B data =====================================

def bci4_2b(subject_id):
    # 数据路径
    base_path = 'D:/GAN_for_MI/2b_data'
    save_path = 'D:/GAN_for_MI/2B_npy/'

    # 训练文件路径
    train_filepath_1 = f'{base_path}/{subject_id}01T.gdf'
    train_label_filepath_1 = train_filepath_1.replace(".gdf", ".mat")
    train_filepath_2 = f'{base_path}/{subject_id}02T.gdf'
    train_label_filepath_2 = train_filepath_2.replace(".gdf", ".mat")
    train_filepath_3 = f'{base_path}/{subject_id}03T.gdf'
    train_label_filepath_3 = train_filepath_3.replace(".gdf", ".mat")

    # 测试文件路径
    test_filepath_4 = f'{base_path}/{subject_id}04E.gdf'
    test_label_filepath_4 = test_filepath_4.replace(".gdf", ".mat")
    test_filepath_5 = f'{base_path}/{subject_id}05E.gdf'
    test_label_filepath_5 = test_filepath_5.replace(".gdf", ".mat")

    # 加载并滤波训练数据
    train_loader_1 = BCICompetition4Set2B(train_filepath_1, labels_filename=train_label_filepath_1)
    train_cnt_1 = train_loader_1.load()
    train_cnt_1 = mne_apply(lambda a: bandpass_cnt(a, low_cut_hz=4, high_cut_hz=38,
                                                   filt_order=200, fs=250, zero_phase=False),
                            train_cnt_1)

    train_loader_2 = BCICompetition4Set2B(train_filepath_2, labels_filename=train_label_filepath_2)
    train_cnt_2 = train_loader_2.load()
    train_cnt_2 = mne_apply(lambda a: bandpass_cnt(a, low_cut_hz=4, high_cut_hz=38,
                                                   filt_order=200, fs=250, zero_phase=False),
                            train_cnt_2)

    train_loader_3 = BCICompetition4Set2B(train_filepath_3, labels_filename=train_label_filepath_3)
    train_cnt_3 = train_loader_3.load()
    train_cnt_3 = mne_apply(lambda a: bandpass_cnt(a, low_cut_hz=4, high_cut_hz=38,
                                                   filt_order=200, fs=250, zero_phase=False),
                            train_cnt_3)

    # 加载并滤波测试数据
    test_loader_4 = BCICompetition4Set2B(test_filepath_4, labels_filename=test_label_filepath_4)
    test_cnt_4 = test_loader_4.load()
    test_cnt_4 = mne_apply(lambda a: bandpass_cnt(a, low_cut_hz=4, high_cut_hz=38,
                                                  filt_order=200, fs=250, zero_phase=False),
                           test_cnt_4)

    test_loader_5 = BCICompetition4Set2B(test_filepath_5, labels_filename=test_label_filepath_5)
    test_cnt_5 = test_loader_5.load()
    test_cnt_5 = mne_apply(lambda a: bandpass_cnt(a, low_cut_hz=4, high_cut_hz=38,
                                                  filt_order=200, fs=250, zero_phase=False),
                           test_cnt_5)

    # 提取试次数据和标签
    train_data_1, train_label_1 = extract_segment_trial(train_cnt_1)
    train_data_2, train_label_2 = extract_segment_trial(train_cnt_2)
    train_data_3, train_label_3 = extract_segment_trial(train_cnt_3)
    test_data_4, test_label_4 = extract_segment_trial(test_cnt_4)
    test_data_5, test_label_5 = extract_segment_trial(test_cnt_5)

    # 拼接训练和测试数据
    train_data = np.concatenate((train_data_1, train_data_2, train_data_3), axis=0)
    train_label = np.concatenate((train_label_1, train_label_2, train_label_3), axis=0)
    test_data = np.concatenate((test_data_4, test_data_5), axis=0)
    test_label = np.concatenate((test_label_4, test_label_5), axis=0)

    # 可选择是否调整标签（这里保持原始标签，注释掉减 1 操作）
    # train_label = train_label - 1
    # test_label = test_label - 1

    # 数据预处理
    preprocessed_train = preprocess4mi(train_data)
    preprocessed_test = preprocess4mi(test_data)

    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)

    # 保存为 .npy 文件
    np.save(f'{save_path}/{subject_id}T.npy', preprocessed_train)
    np.save(f'{save_path}/{subject_id}T_labels.npy', train_label)
    np.save(f'{save_path}/{subject_id}E.npy', preprocessed_test)
    np.save(f'{save_path}/{subject_id}E_labels.npy', test_label)


if __name__ == "__main__":
    # 遍历所有受试者 B01 到 B09
    for subject_id in [f'B0{i}' for i in range(1, 10)]:
        print(f'开始处理受试者: {subject_id}')
        print('- - ' * 20)
        bci4_2b(subject_id)
        print(f'完成受试者 {subject_id} 的处理')
        print('- - ' * 20)