

# import logging
# import numpy as np
# import pandas as pd
# import os
# import pickle
# import scipy.sparse as sp
# import sys
# import torch
# import csv
# from scipy.sparse import linalg
# import xarray as xr

# from sklearn.metrics import mean_squared_error  # MSE
# from sklearn.metrics import mean_absolute_error  # MAE
# from metrics import masked_mape_np
# import torch.nn.functional as F
# import random


# # statistic model parameters
# def count_parameters(model):
#     return sum(p.numel() for p in model.parameters() if p.requires_grad)

# def seq2instance(data, num_his, num_pred):
#     num_step, dims = data.shape
#     num_sample = num_step - num_his - num_pred + 1
#     x = torch.zeros(num_sample, num_his, dims)
#     y = torch.zeros(num_sample, num_pred, dims)
#     for i in range(num_sample):
#         x[i] = data[i: i + num_his]
#         y[i] = data[i + num_his: i + num_his + num_pred]
#     return x, y

# def load_sst_data(args):
#     """
#     加载SST数据
#     """
#     data_config = args['Data']
#     training_config = args['Training']
    
#     # 加载预处理后的数据
#     data_file = data_config['graph_signal_matrix_filename']
#     data = np.load(data_file)
    
#     # 获取训练数据用于标准化
#     trainX = torch.from_numpy(data['train_x']).float()
#     trainY = torch.from_numpy(data['train_target']).float()
#     valX = torch.from_numpy(data['val_x']).float()
#     valY = torch.from_numpy(data['val_target']).float()
#     testX = torch.from_numpy(data['test_x']).float()
#     testY = torch.from_numpy(data['test_target']).float()
    
#     # 时间嵌入
#     trainTE = torch.from_numpy(data['trainTE']).long()
#     valTE = torch.from_numpy(data['valTE']).long()
#     testTE = torch.from_numpy(data['testTE']).long()
    
#     # 标准化
#     mean = torch.mean(trainX)
#     std = torch.std(trainX)
    
#     trainX = (trainX - mean) / std
#     valX = (valX - mean) / std
#     testX = (testX - mean) / std
    
#     return (trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY, mean, std)

# def mae_rmse_mape(y_pred, y_true):
#     y_pred = y_pred.numpy()
#     y_true = y_true.numpy()
#     y_pred = y_pred.flatten()
#     y_true = y_true.flatten()
#     loss = mean_absolute_error(y_true, y_pred)
#     rmse = np.sqrt(mean_squared_error(y_true, y_pred))
#     mape = masked_mape_np(y_true, y_pred, null_val=0)
#     return loss, rmse, mape


# def get_normalized_adj(path):
#     """
#     返回度归一化邻接矩阵
#     """
#     A = np.load(path)
#     A = A + np.diag(np.ones(A.shape[0], dtype=np.float64))

#     D = np.array(np.sum(A, axis=1)).reshape((-1,))
#     D[D <= 10e-5] = 10e-5    
#     diag = np.reciprocal(np.sqrt(D))

#     A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A),
#                          diag.reshape((1, -1)))
#     del A, D, diag
#     return A_wave


# def get_adj_from_csv(path, num_of_vertices, id_filename=None):
#     """
#     从CSV文件读取邻接矩阵（保持兼容性）
#     """
#     A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
#                      dtype=np.float32)

#     distaneA = np.zeros((int(num_of_vertices), int(num_of_vertices)),
#                         dtype=np.float32)
#     if id_filename:
#         with open(id_filename, 'r') as f:
#             id_dict = {int(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}  
        
#         with open(path, 'r') as f:
#             f.readline()
#             reader = csv.reader(f)
#             for row in reader:
#                 if len(row) != 3:
#                     continue
#                 i, j, distance = int(row[0]), int(row[1]), float(row[2])
#                 A[id_dict[i], id_dict[j]] = 1
#                 distaneA[id_dict[i], id_dict[j]] = distance
#         return A, distaneA
#     else:
#         with open(path, 'r') as f:
#             f.readline()
#             reader = csv.reader(f)
#             for row in reader:
#                 if len(row)!=3:
#                     continue
#                 i , j, distance = int(row[0]), int(row[1]), float(row[2])
#                 A[i,j] = 1
#                 # A[j,i] = 1
#                 distaneA[i, j] = distance
#         return A, distaneA

# def calculate_normalized_laplacian(adj):
#     adj = sp.coo_matrix(adj)
#     d = np.array(adj.sum(1))
#     isolated_point_num = np.sum(np.where(d, 0, 1))
#     print(f"Number of isolated points: {isolated_point_num}")
#     d_inv_sqrt = np.power(d, -0.5).flatten()
#     d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
#     d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
#     normalized_laplacian = sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
#     return normalized_laplacian, isolated_point_num

# def cal_lape(adj_mx):
#     """
#     计算拉普拉斯位置编码
#     """
#     lape_dim = 32
#     L, isolated_point_num = calculate_normalized_laplacian(adj_mx)
#     EigVal, EigVec = np.linalg.eig(L.toarray())
#     idx = EigVal.argsort()
#     EigVal, EigVec = EigVal[idx], np.real(EigVec[:, idx])

#     laplacian_pe = EigVec[:, isolated_point_num + 1: lape_dim + isolated_point_num + 1]
#     return laplacian_pe

# def get_adj_from_npy(path):
#     """
#     从npy文件读取邻接矩阵
#     """
#     data = np.load(path)
#     num_of_vertices = data.shape[0]
#     A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
#                      dtype=np.float32) 
#     for i in range(num_of_vertices):
#         for j in range(num_of_vertices):
#             if i!=j and data[i,j]!=0:
#                 A[i,j] = 1
#     return A

# def get_sst_adj_from_npy(path):
#     """
#     专门为SST数据读取邻接矩阵
#     """
#     adj_matrix = np.load(path)
#     return adj_matrix.astype(np.float32)

# def create_sst_time_features(nc_file_path, variable_name='time'):
#     """
#     从NetCDF文件创建时间特征
#     """
#     ds = xr.open_dataset(nc_file_path)
#     time_coords = ds[variable_name]
#     times = pd.to_datetime(time_coords.values)
    
#     # 创建时间特征
#     month = times.month.values - 1  # 0-11
#     day_of_year = times.dayofyear.values - 1  # 0-364
    
#     return month, day_of_year

# def add_data(X, number = 2):
#     """
#     数据增强函数（如果需要）
#     """
#     size, times, nodes, feature = X.shape
#     return X

# def validate_sst_data(data_path, adj_path):
#     """
#     验证SST数据和邻接矩阵的兼容性
#     """
#     # 加载数据
#     data = np.load(data_path)
#     adj = np.load(adj_path)
    
#     # 检查维度
#     train_x = data['train_x']
#     num_nodes_data = train_x.shape[2]  # 节点数
#     num_nodes_adj = adj.shape[0]  # 邻接矩阵大小
    
#     print(f"Data nodes: {num_nodes_data}")
#     print(f"Adjacency matrix size: {num_nodes_adj}")
    
#     if num_nodes_data != num_nodes_adj:
#         print("WARNING: Node count mismatch between data and adjacency matrix!")
#         return False
    
#     print("Data validation passed!")
#     return True

# def sst_data_statistics(data_path):
#     """
#     显示SST数据统计信息
#     """
#     data = np.load(data_path)
    
#     print("=== SST Data Statistics ===")
#     for key in data.keys():
#         print(f"{key}: {data[key].shape}")
    
#     train_x = data['train_x']
#     print(f"\nTemperature range in training data:")
#     print(f"  Min: {train_x.min():.2f}")
#     print(f"  Max: {train_x.max():.2f}")
#     print(f"  Mean: {train_x.mean():.2f}")
#     print(f"  Std: {train_x.std():.2f}")
    
#     # 检查NaN值
#     nan_count = np.isnan(train_x).sum()
#     print(f"  NaN values: {nan_count}")
    
#     return data

# def load_sst_grid_info(grid_info_path):
#     """
#     加载网格信息
#     """
#     grid_info = np.load(grid_info_path)
#     return grid_info['lon_coords'], grid_info['lat_coords'], grid_info['original_shape']

# if __name__ == "__main__":
#     # 测试函数
#     data_path = "./data/SST/sst_samples_12_12.npz"
#     adj_path = "./data/SST/sst_adjacency.npy"
    
#     if os.path.exists(data_path) and os.path.exists(adj_path):
#         validate_sst_data(data_path, adj_path)
#         sst_data_statistics(data_path)
#     else:
#         print("Data files not found. Please run prepare_sst_data.py first.")



"""
工具函数模块
Utils for Physics-Informed SST-STDN

包含数据加载、评估指标计算、邻接矩阵处理等功能
"""

import logging
import numpy as np
import pandas as pd
import os
import pickle
import scipy.sparse as sp
import sys
import torch
import csv
from scipy.sparse import linalg
from sklearn.metrics import mean_squared_error, mean_absolute_error


def count_parameters(model):
    """统计模型可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def seq2instance(data, num_his, num_pred):
    """将时间序列数据转换为样本实例"""
    num_step, dims = data.shape
    num_sample = num_step - num_his - num_pred + 1
    x = torch.zeros(num_sample, num_his, dims)
    y = torch.zeros(num_sample, num_pred, dims)
    for i in range(num_sample):
        x[i] = data[i: i + num_his]
        y[i] = data[i + num_his: i + num_his + num_pred]
    return x, y


def masked_mape_np(y_true, y_pred, null_val=np.nan):
    """
    计算带掩码的平均绝对百分比误差(MAPE)
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype('float32'),
                      y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100


def mae_rmse_mape(y_pred, y_true):
    """
    计算MAE, RMSE, MAPE评估指标
    """
    y_pred = y_pred.numpy() if isinstance(y_pred, torch.Tensor) else y_pred
    y_true = y_true.numpy() if isinstance(y_true, torch.Tensor) else y_true
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()
    
    loss = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = masked_mape_np(y_true, y_pred, null_val=0)
    
    return loss, rmse, mape


def get_normalized_adj(path):
    """
    返回度归一化邻接矩阵
    对应专利公式(1)-(3)
    """
    A = np.load(path)
    A = A + np.diag(np.ones(A.shape[0], dtype=np.float64))

    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 10e-5] = 10e-5    
    diag = np.reciprocal(np.sqrt(D))

    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A),
                         diag.reshape((1, -1)))
    return A_wave


def get_adj_from_csv(path, num_of_vertices, id_filename=None):
    """
    从CSV文件读取邻接矩阵
    """
    A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                     dtype=np.float32)
    distaneA = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                        dtype=np.float32)
    
    if id_filename:
        with open(id_filename, 'r') as f:
            id_dict = {int(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}  
        
        with open(path, 'r') as f:
            f.readline()
            reader = csv.reader(f)
            for row in reader:
                if len(row) != 3:
                    continue
                i, j, distance = int(row[0]), int(row[1]), float(row[2])
                A[id_dict[i], id_dict[j]] = 1
                distaneA[id_dict[i], id_dict[j]] = distance
        return A, distaneA
    else:
        with open(path, 'r') as f:
            f.readline()
            reader = csv.reader(f)
            for row in reader:
                if len(row) != 3:
                    continue
                i, j, distance = int(row[0]), int(row[1]), float(row[2])
                A[i, j] = 1
                distaneA[i, j] = distance
        return A, distaneA


def calculate_normalized_laplacian(adj):
    """
    计算归一化拉普拉斯矩阵
    对应专利公式(11): L = I - D^(-1/2) * A * D^(-1/2)
    """
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1))
    isolated_point_num = np.sum(np.where(d, 0, 1))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    normalized_laplacian = sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
    return normalized_laplacian, isolated_point_num


def cal_lape(adj_mx, lape_dim=32):
    """
    计算拉普拉斯位置编码
    对应专利公式(24)-(25)
    
    参数:
        adj_mx: 邻接矩阵
        lape_dim: 拉普拉斯位置编码维度，默认32
    
    返回:
        laplacian_pe: [num_nodes, lape_dim]
    """
    L, isolated_point_num = calculate_normalized_laplacian(adj_mx)
    EigVal, EigVec = np.linalg.eig(L.toarray())
    idx = EigVal.argsort()
    EigVal, EigVec = EigVal[idx], np.real(EigVec[:, idx])

    # 取前lape_dim个非平凡特征向量
    laplacian_pe = EigVec[:, isolated_point_num + 1: lape_dim + isolated_point_num + 1]
    
    # 确保维度正确
    if laplacian_pe.shape[1] < lape_dim:
        padding = np.zeros((laplacian_pe.shape[0], lape_dim - laplacian_pe.shape[1]))
        laplacian_pe = np.concatenate([laplacian_pe, padding], axis=1)
    
    return laplacian_pe.astype(np.float32)


def get_adj_from_npy(path):
    """
    从npy文件读取邻接矩阵（二值化版本）
    """
    data = np.load(path)
    num_of_vertices = data.shape[0]
    A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                     dtype=np.float32) 
    for i in range(num_of_vertices):
        for j in range(num_of_vertices):
            if i != j and data[i, j] != 0:
                A[i, j] = 1
    return A


def get_sst_adj_from_npy(path):
    """
    为SST数据读取邻接矩阵（保留权重）
    对应专利公式(1)中的邻接矩阵构建
    """
    adj_matrix = np.load(path)
    
    # 确保是方阵
    if adj_matrix.ndim == 1:
        n = int(np.sqrt(len(adj_matrix)))
        adj_matrix = adj_matrix.reshape(n, n)
    
    # 添加自环
    adj_matrix = adj_matrix + np.eye(adj_matrix.shape[0])
    
    return adj_matrix.astype(np.float32)


def validate_sst_data(data_path, adj_path):
    """
    验证SST数据和邻接矩阵的兼容性
    """
    try:
        # 加载数据
        data = np.load(data_path)
        adj = np.load(adj_path)
        
        # 检查必要的键
        required_keys = ['train_x', 'train_target', 'trainTE', 
                        'val_x', 'val_target', 'valTE',
                        'test_x', 'test_target', 'testTE']
        
        for key in required_keys:
            if key not in data:
                print(f"Missing key: {key}")
                return False
        
        # 检查维度
        train_x = data['train_x']
        num_nodes_data = train_x.shape[2]
        
        if adj.ndim == 1:
            num_nodes_adj = int(np.sqrt(len(adj)))
        else:
            num_nodes_adj = adj.shape[0]
        
        print(f"Data nodes: {num_nodes_data}")
        print(f"Adjacency matrix size: {num_nodes_adj}")
        
        if num_nodes_data != num_nodes_adj:
            print("WARNING: Node count mismatch between data and adjacency matrix!")
            return False
        
        print("Data validation passed!")
        return True
        
    except Exception as e:
        print(f"Data validation error: {e}")
        return False


def sst_data_statistics(data_path):
    """
    显示SST数据统计信息
    """
    data = np.load(data_path)
    
    print("=== SST Data Statistics ===")
    for key in data.keys():
        print(f"{key}: {data[key].shape}")
    
    train_x = data['train_x']
    print(f"\nTemperature range in training data:")
    print(f"  Min: {train_x.min():.2f}")
    print(f"  Max: {train_x.max():.2f}")
    print(f"  Mean: {train_x.mean():.2f}")
    print(f"  Std: {train_x.std():.2f}")
    
    # 检查NaN值
    nan_count = np.isnan(train_x).sum()
    print(f"  NaN values: {nan_count}")
    
    return data


def create_gaussian_adjacency(coords, sigma=1.0, threshold=None):
    """
    基于地理距离创建高斯核加权邻接矩阵
    对应专利公式(1)
    
    参数:
        coords: [num_nodes, 2] 经纬度坐标
        sigma: 高斯核带宽
        threshold: 距离阈值
        
    返回:
        adj: [num_nodes, num_nodes] 邻接矩阵
    """
    from scipy.spatial.distance import cdist
    
    num_nodes = coords.shape[0]
    
    # 计算地理距离
    dist_matrix = cdist(coords, coords, metric='euclidean')
    
    # 高斯核加权
    adj = np.exp(-(dist_matrix ** 2) / (sigma ** 2))
    
    # 应用阈值
    if threshold is not None:
        adj[dist_matrix > threshold] = 0
    
    # 对角线设为1（自环）
    np.fill_diagonal(adj, 1)
    
    return adj.astype(np.float32)


if __name__ == "__main__":
    # 测试函数
    print("Utils module loaded successfully")