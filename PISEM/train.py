"""
基于物理约束时空分解图神经网络的海面温度智能预测 - 训练脚本
Physics-Informed Spatio-Temporal Decomposition Network Training for SST Prediction

对应专利技术交底书v4的完整实现
"""

import pandas as pd
import numpy as np
import os
import argparse
import configparser
import warnings
import torch
from copy import deepcopy
import time
import torch.utils.data
import torch.optim as optim
from model_ph_mgcn import PhysicsInformedSSTDN, make_physics_sst_model
import datetime
import math
import torch.nn as nn

warnings.filterwarnings('ignore')


def mae_rmse_mape(pred, true):
    """计算MAE, RMSE, MAPE评估指标"""
    pred = pred.numpy() if isinstance(pred, torch.Tensor) else pred
    true = true.numpy() if isinstance(true, torch.Tensor) else true
    
    mae = np.mean(np.abs(pred - true))
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    
    # 避免除零
    mask = np.abs(true) > 1e-5
    if np.sum(mask) > 0:
        mape = np.mean(np.abs((pred[mask] - true[mask]) / true[mask])) * 100
    else:
        mape = 0.0
    
    return mae, rmse, mape


def count_parameters(model):
    """统计模型可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cal_lape(adj, k=32):
    """
    计算拉普拉斯位置编码
    对应专利公式(24)-(25)
    """
    N = adj.shape[0]
    
    # 计算度矩阵
    D = np.diag(np.sum(adj, axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.sum(adj, axis=1) + 1e-10))
    
    # 计算归一化拉普拉斯矩阵 L = I - D^(-1/2) * A * D^(-1/2)
    L = np.eye(N) - D_inv_sqrt @ adj @ D_inv_sqrt
    
    # 特征分解
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    
    # 取前k个非平凡特征向量
    idx = np.argsort(eigenvalues)[1:k+1]  # 跳过第一个（对应特征值0）
    
    if len(idx) < k:
        # 如果特征向量不够，用零填充
        lape = np.zeros((N, k))
        lape[:, :len(idx)] = eigenvectors[:, idx]
    else:
        lape = eigenvectors[:, idx]
    
    return lape.astype(np.float32)


def get_sst_adj_from_npy(path):
    """加载SST邻接矩阵"""
    adj = np.load(path)
    
    # 确保是方阵
    if adj.ndim == 1:
        n = int(np.sqrt(len(adj)))
        adj = adj.reshape(n, n)
    
    # 添加自环
    adj = adj + np.eye(adj.shape[0])
    
    return adj


def validate_sst_data(data_path, adj_path):
    """验证SST数据兼容性"""
    try:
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
        
        # 检查维度匹配
        num_nodes = data['train_x'].shape[2]
        adj_size = adj.shape[0] if adj.ndim == 2 else int(np.sqrt(len(adj)))
        
        if num_nodes != adj_size:
            print(f"Node count mismatch: data has {num_nodes}, adj has {adj_size}")
            return False
        
        return True
        
    except Exception as e:
        print(f"Data validation error: {e}")
        return False


def compute_physics_aware_loss(pred, target, physics_terms, data_criterion,
                               physics_weight=0.1, 
                               spatial_weight=0.01, 
                               temporal_weight=0.01):
    """
    计算包含物理约束的总损失
    对应专利公式(52)-(53)
    
    L_total = L_data + λ_phys * L_physics + λ_spatial * L_spatial + λ_temporal * L_temporal
    """
    # 数据拟合损失 L_data
    data_loss = data_criterion(pred, target)
    
    # 物理约束损失 L_physics
    physics_loss = physics_terms['physics_loss']
    spatial_loss = physics_terms['spatial_smoothness_loss']
    temporal_loss = physics_terms['temporal_smoothness_loss']
    
    # 总损失 对应公式(52)
    total_loss = (data_loss + 
                  physics_weight * physics_loss + 
                  spatial_weight * spatial_loss + 
                  temporal_weight * temporal_loss)
    
    return total_loss, {
        'total_loss': total_loss.item(),
        'data_loss': data_loss.item(),
        'physics_loss': physics_loss.item(),
        'spatial_loss': spatial_loss.item(),
        'temporal_loss': temporal_loss.item()
    }


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", 
                       default='/root/WJ/STDN++/conf/SST_ph_gl_1dim_12.conf', 
                       type=str,
                       help="configuration file path")
    args = parser.parse_args()
    
    # 读取配置
    config = configparser.ConfigParser()
    print('=' * 60)
    print('Physics-Informed SST-STDN with MGCN')
    print('=' * 60)
    print(f'Configuration file: {args.config}')
    
    config.read(args.config)
    data_config = config['Data']
    training_config = config['Training']
    
    # 配置参数
    data_path = data_config['graph_signal_matrix_filename']
    adj_path = data_config['distance_csv_path']
    dataset_name = data_config['dataset_name']
    num_of_vertices = int(data_config['num_of_vertices'])
    
    # 训练参数
    mode = training_config['mode']
    ctx = int(training_config['ctx'])
    L = int(training_config['L'])
    K = int(training_config['K'])
    d = int(training_config['d'])
    order = int(training_config.get('order', 3))  # Chebyshev多项式阶数
    learning_rate = float(training_config['learning_rate'])
    max_epoch = int(training_config['epochs'])
    decay_epoch = int(training_config['decay_epoch'])
    batch_size = int(training_config['batch_size'])
    num_his = int(training_config['num_his'])
    num_pred = int(training_config['num_pred'])
    patience = int(training_config['patience'])
    in_channels = int(training_config['in_channels'])
    out_channels = int(training_config.get('out_channels', 1))  # 输出通道数
    
    # 物理约束权重
    physics_weight = float(training_config.get('physics_weight', 0.1))
    spatial_weight = float(training_config.get('spatial_weight', 0.01))
    temporal_weight = float(training_config.get('temporal_weight', 0.01))
    
    print(f"\n📊 Dataset: {dataset_name}")
    print(f"📐 Model Architecture: L={L}, K={K}, d={d}, D={K*d}, order={order}")
    print(f"🔬 Physics Constraints:")
    print(f"   - Physics Loss Weight: {physics_weight}")
    print(f"   - Spatial Smoothness Weight: {spatial_weight}")
    print(f"   - Temporal Smoothness Weight: {temporal_weight}")
    
    # 验证数据
    print("\n🔍 Validating SST data...")
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return
    if not os.path.exists(adj_path):
        print(f"❌ Adjacency file not found: {adj_path}")
        return
    
    # 加载数据
    print("📂 Loading SST data...")
    data = np.load(data_path)
    trainX, trainTE, trainY = data['train_x'], data['trainTE'], data['train_target']
    valX, valTE, valY = data['val_x'], data['valTE'], data['val_target']
    testX, testTE, testY = data['test_x'], data['testTE'], data['test_target']
    
    print(f"\n📈 Data shapes:")
    print(f"   Train: X={trainX.shape}, Y={trainY.shape}, TE={trainTE.shape}")
    print(f"   Val:   X={valX.shape}, Y={valY.shape}, TE={valTE.shape}")
    print(f"   Test:  X={testX.shape}, Y={testY.shape}, TE={testTE.shape}")
    
    # 加载网格信息
    grid_info = None
    # grid_info_path = data_path.replace('.npz', '_grid_info.npz')
    grid_info_path = os.path.join(os.path.dirname(data_path), 'grid_info.npz')
    print(f"🔍 Looking for grid_info at: {grid_info_path}") 
    if os.path.exists(grid_info_path):
        grid_data = np.load(grid_info_path)
        grid_info = {
            'lon_coords': grid_data.get('lon_coords'),
            'lat_coords': grid_data.get('lat_coords'),
            'original_shape': grid_data.get('original_shape')
        }
        print(f"✅ Grid info loaded: {grid_info.get('original_shape')}")
    
    # 更新节点数
    actual_num_vertices = trainX.shape[2]
    config.set('Data', 'num_of_vertices', str(actual_num_vertices))
    print(f"📍 Number of vertices: {actual_num_vertices}")
    
    # 转换为PyTorch张量
    trainX = torch.from_numpy(trainX.astype(np.float32))
    trainY = torch.from_numpy(trainY.astype(np.float32))
    valX = torch.from_numpy(valX.astype(np.float32))
    valY = torch.from_numpy(valY.astype(np.float32))
    testX = torch.from_numpy(testX.astype(np.float32))
    testY = torch.from_numpy(testY.astype(np.float32))
    trainTE = torch.from_numpy(trainTE.astype(np.int32))
    valTE = torch.from_numpy(valTE.astype(np.int32))
    testTE = torch.from_numpy(testTE.astype(np.int32))
    
    # 数据标准化 对应公式(5)
    mean_ = torch.mean(trainX.reshape(-1, in_channels), dim=0)
    std_ = torch.std(trainX.reshape(-1, in_channels), dim=0)
    std_[std_ == 0] = 1.0  # 避免除零
    
    print(f"📊 Normalization: mean={mean_.numpy()}, std={std_.numpy()}")
    
    trainX = (trainX - mean_) / std_
    valX = (valX - mean_) / std_
    testX = (testX - mean_) / std_
    
    # 选择设备
    gpu = int(training_config['gpu'])
    if gpu and torch.cuda.is_available():
        torch.cuda.set_device(ctx)
        device = torch.device("cuda")
        print(f"🖥️  Using CUDA device: {ctx}")
    else:
        device = torch.device("cpu")
        print("🖥️  Using CPU")
    
    # 创建模型
    print("\n🔧 Building Physics-Informed SST-STDN model...")
    model = make_physics_sst_model(config, grid_info=grid_info, bn_decay=0.1)
    model = model.to(device)
    
    mean_ = mean_.to(device)
    std_ = std_.to(device)
    
    # 加载邻接矩阵
    print("📊 Loading adjacency matrix...")
    A = get_sst_adj_from_npy(adj_path)
    print(f"   Adjacency matrix shape: {A.shape}")
    
    # 计算拉普拉斯位置编码
    print("🧮 Computing Laplacian positional encoding...")
    lpls = cal_lape(A.copy())
    lpls = torch.from_numpy(lpls).to(device)
    print(f"   Laplacian PE shape: {lpls.shape}")
    
    # 模型参数统计
    parameters = count_parameters(model)
    print(f"📊 Trainable parameters: {parameters:,}")
    
    # 训练设置
    val_loss_min = float('inf')
    wait = 0
    best_model = deepcopy(model.state_dict())
    best_epoch = -1
    
    num_train = trainX.shape[0]
    num_val = valX.shape[0]
    num_test = testX.shape[0]
    train_num_batch = math.ceil(num_train / batch_size)
    val_num_batch = math.ceil(num_val / batch_size)
    test_num_batch = math.ceil(num_test / batch_size)
    
    # 损失函数
    data_criterion = nn.L1Loss()
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=decay_epoch, gamma=0.9)
    
    # 训练记录
    train_losses_history = []
    physics_losses_history = []
    val_losses_history = []
    
    print("\n" + "=" * 60)
    print("🚀 Starting Training...")
    print("=" * 60)
    
    total_start_time = time.time()
    
    for epoch_num in range(max_epoch):
        if wait >= patience:
            print(f"\n⚠️  Early stopping at epoch {epoch_num}")
            break
        
        # 打乱训练数据
        permutation = torch.randperm(num_train)
        trainX = trainX[permutation]
        trainTE = trainTE[permutation]
        trainY = trainY[permutation]
        
        # 训练阶段
        start_train = time.time()
        model.train()
        train_loss = 0
        epoch_physics_loss = 0
        
        for batch_idx in range(train_num_batch):
            start_idx = batch_idx * batch_size
            end_idx = min(num_train, (batch_idx + 1) * batch_size)
            
            X = trainX[start_idx:end_idx].to(device)
            TE = trainTE[start_idx:end_idx].to(device)
            label = trainY[start_idx:end_idx].to(device)
            
            optimizer.zero_grad()
            
            # 前向传播（包含物理约束项）
            pred, physics_terms = model(X, TE, lpls, mode, return_physics_terms=True)
            
            # 反标准化
            pred = pred * std_[0] + mean_[0]
            
            # 计算损失
            loss_batch, loss_components = compute_physics_aware_loss(
                pred, label, physics_terms, data_criterion,
                physics_weight, spatial_weight, temporal_weight
            )
            
            train_loss += loss_components['total_loss'] * (end_idx - start_idx)
            epoch_physics_loss += loss_components['physics_loss'] * (end_idx - start_idx)
            
            # 反向传播
            loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch {batch_idx+1}/{train_num_batch}: "
                      f"Total={loss_components['total_loss']:.4f}, "
                      f"Data={loss_components['data_loss']:.4f}, "
                      f"Physics={loss_components['physics_loss']:.6f}")
        
        train_loss /= num_train
        epoch_physics_loss /= num_train
        end_train = time.time()
        
    #     # 验证阶段
    #     model.eval()
    #     val_loss = 0
        
    #     with torch.no_grad():
    #         for batch_idx in range(val_num_batch):
    #             start_idx = batch_idx * batch_size
    #             end_idx = min(num_val, (batch_idx + 1) * batch_size)
                
    #             X = valX[start_idx:end_idx].to(device)
    #             TE = valTE[start_idx:end_idx].to(device)
    #             label = valY[start_idx:end_idx].to(device)
                
    #             pred, physics_terms = model(X, TE, lpls, mode, return_physics_terms=True)
    #             pred = pred * std_[0] + mean_[0]
                
    #             _, loss_components = compute_physics_aware_loss(
    #                 pred, label, physics_terms, data_criterion,
    #                 physics_weight, spatial_weight, temporal_weight
    #             )
                
    #             val_loss += loss_components['total_loss'] * (end_idx - start_idx)
        
    #     val_loss /= num_val
    #     end_val = time.time()
        
    #     # 记录
    #     train_losses_history.append(train_loss)
    #     physics_losses_history.append(epoch_physics_loss)
    #     val_losses_history.append(val_loss)
        
    #     # 输出进度
    #     print(f"\nEpoch {epoch_num+1}/{max_epoch} | "
    #           f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
    #           f"Physics Loss: {epoch_physics_loss:.6f} | "
    #           f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
    #           f"Time: {end_train-start_train:.1f}s")
        
    #     # 早停检查
    #     if val_loss <= val_loss_min:
    #         wait = 0
    #         val_loss_min = val_loss
    #         best_model = deepcopy(model.state_dict())
    #         best_epoch = epoch_num
    #         print(f"  ✅ New best model saved!")
    #     else:
    #         wait += 1
    #         print(f"  ⏳ No improvement ({wait}/{patience})")
        
    #     scheduler.step()
    
    # total_time = time.time() - total_start_time
    # print(f"\n✅ Training completed in {total_time/60:.1f} minutes")
    # print(f"   Best epoch: {best_epoch+1}, Best val loss: {val_loss_min:.4f}")
        # 验证阶段
        model.eval()
        val_loss = 0
        val_data_loss = 0  # 单独记录数据损失用于早停
        
        with torch.no_grad():
            for batch_idx in range(val_num_batch):
                start_idx = batch_idx * batch_size
                end_idx = min(num_val, (batch_idx + 1) * batch_size)
                
                X = valX[start_idx:end_idx].to(device)
                TE = valTE[start_idx:end_idx].to(device)
                label = valY[start_idx:end_idx].to(device)
                
                pred, physics_terms = model(X, TE, lpls, mode, return_physics_terms=True)
                pred = pred * std_[0] + mean_[0]
                
                _, loss_components = compute_physics_aware_loss(
                    pred, label, physics_terms, data_criterion,
                    physics_weight, spatial_weight, temporal_weight
                )
                
                val_loss += loss_components['total_loss'] * (end_idx - start_idx)
                val_data_loss += loss_components['data_loss'] * (end_idx - start_idx)
        
        val_loss /= num_val
        val_data_loss /= num_val
        end_val = time.time()
        
        # 记录
        train_losses_history.append(train_loss)
        physics_losses_history.append(epoch_physics_loss)
        val_losses_history.append(val_loss)
        
        # 输出进度 (保持原格式，增加Val MAE显示)
        print(f"\nEpoch {epoch_num+1}/{max_epoch} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Physics Loss: {epoch_physics_loss:.6f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
              f"Time: {end_train-start_train:.1f}s")
        
        # 早停检查 (基于data_loss/MAE，而非total_loss)
        if val_data_loss <= val_loss_min:
            wait = 0
            val_loss_min = val_data_loss
            best_model = deepcopy(model.state_dict())
            best_epoch = epoch_num
            print(f"  ✅ New best model saved! (Val MAE: {val_data_loss:.4f})")
        else:
            wait += 1
            print(f"  ⏳ No improvement ({wait}/{patience}), Best Val MAE: {val_loss_min:.4f}")
        
        scheduler.step()
    
    total_time = time.time() - total_start_time
    print(f"\n✅ Training completed in {total_time/60:.1f} minutes")
    print(f"   Best epoch: {best_epoch+1}, Best Val MAE: {val_loss_min:.4f}")
    
    # 测试阶段
    print("\n" + "=" * 60)
    print("📊 Evaluation on Test Set")
    print("=" * 60)
    
    model.load_state_dict(best_model)
    model.eval()
    
    # 准备CPU版本的统计量
    mean_cpu = mean_.cpu().numpy()
    std_cpu = std_.cpu().numpy()
    trainY_cpu = trainY.cpu()
    valY_cpu = valY.cpu()
    testY_cpu = testY.cpu()
    
    with torch.no_grad():
        # 训练集预测
        trainPred = []
        for batch_idx in range(train_num_batch):
            start_idx = batch_idx * batch_size
            end_idx = min(num_train, (batch_idx + 1) * batch_size)
            X = trainX[start_idx:end_idx].to(device)
            TE = trainTE[start_idx:end_idx].to(device)
            pred = model(X, TE, lpls, mode)
            trainPred.append(pred.cpu().numpy())
        trainPred = np.concatenate(trainPred, axis=0)
        trainPred = trainPred * std_cpu[0] + mean_cpu[0]
        trainPred = torch.from_numpy(trainPred)
        
        # 验证集预测
        valPred = []
        for batch_idx in range(val_num_batch):
            start_idx = batch_idx * batch_size
            end_idx = min(num_val, (batch_idx + 1) * batch_size)
            X = valX[start_idx:end_idx].to(device)
            TE = valTE[start_idx:end_idx].to(device)
            pred = model(X, TE, lpls, mode)
            valPred.append(pred.cpu().numpy())
        valPred = np.concatenate(valPred, axis=0)
        valPred = valPred * std_cpu[0] + mean_cpu[0]
        valPred = torch.from_numpy(valPred)
        
        # 测试集预测
        testPred = []
        test_start = time.time()
        for batch_idx in range(test_num_batch):
            start_idx = batch_idx * batch_size
            end_idx = min(num_test, (batch_idx + 1) * batch_size)
            X = testX[start_idx:end_idx].to(device)
            TE = testTE[start_idx:end_idx].to(device)
            pred = model(X, TE, lpls, mode)
            testPred.append(pred.cpu().numpy())
        testPred = np.concatenate(testPred, axis=0)
        testPred = testPred * std_cpu[0] + mean_cpu[0]
        testPred = torch.from_numpy(testPred)
        test_time = time.time() - test_start
    
    # 计算评估指标
    train_mae, train_rmse, train_mape = mae_rmse_mape(trainPred, trainY_cpu)
    val_mae, val_rmse, val_mape = mae_rmse_mape(valPred, valY_cpu)
    test_mae, test_rmse, test_mape = mae_rmse_mape(testPred, testY_cpu)
    
    print(f"\n📊 Results Summary")
    print("-" * 50)
    print(f"{'Dataset':<10} {'MAE':<10} {'RMSE':<10} {'MAPE':<10}")
    print("-" * 50)
    print(f"{'Train':<10} {train_mae:<10.4f} {train_rmse:<10.4f} {train_mape:<10.2f}%")
    print(f"{'Val':<10} {val_mae:<10.4f} {val_rmse:<10.4f} {val_mape:<10.2f}%")
    print(f"{'Test':<10} {test_mae:<10.4f} {test_rmse:<10.4f} {test_mape:<10.2f}%")
    print("-" * 50)
    
    # 每步预测性能
    print(f"\n📈 Per-step Test Performance:")
    print("-" * 40)
    MAE, RMSE, MAPE = [], [], []
    for step in range(num_pred):
        mae, rmse, mape = mae_rmse_mape(testPred[:, step], testY_cpu[:, step])
        MAE.append(mae)
        RMSE.append(rmse)
        MAPE.append(mape)
        print(f"Step {step+1:02d}: MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}%")
    
    print("-" * 40)
    average_mae = np.mean(MAE)
    average_rmse = np.mean(RMSE)
    average_mape = np.mean(MAPE)
    print(f"Average: MAE={average_mae:.4f}, RMSE={average_rmse:.4f}, MAPE={average_mape:.2f}%")
    
    # 输出学习到的物理参数
    final_diffusivity = model.thermal_diffusivity.item()
    print(f"\n🔬 Learned thermal diffusivity: {final_diffusivity:.2e}")
    
    print(f"\n⏱️  Test inference time: {test_time:.2f}s")
    
    # ========== 保存模型和结果 ==========
    print("\n" + "=" * 60)
    print("💾 Saving Model and Results")
    print("=" * 60)
    
    # 创建实验输出目录 (与原始代码一致的路径格式)
    exp_datadir = os.path.dirname(data_path)
    if not os.path.exists(exp_datadir):
        os.makedirs(exp_datadir)
    
    # 保存最佳模型 (与原始代码格式一致)
    model_path = os.path.join(exp_datadir, "/root/WJ/STDN++/EastSea/keshihuamoxing/z/sst_stdn_physics_mgcn_best_model.pth1")
    torch.save(best_model, model_path)
    print(f"Best physics-informed MGCN model saved to: {model_path}")
    
    # 保存预测结果 (与原始代码格式一致)
    results_path = os.path.join(exp_datadir, "/root/WJ/STDN++/EastSea/keshihuamoxing/z/sst_physics_predictions.npz1")
    np.savez(results_path,
             train_pred=trainPred.numpy(),
             val_pred=valPred.numpy(),
             test_pred=testPred.numpy(),
             train_true=trainY_cpu.numpy(),
             val_true=valY_cpu.numpy(),
             test_true=testY_cpu.numpy(),
             train_losses=train_losses_history,
             physics_losses=physics_losses_history)
    print(f"Physics-informed MGCN predictions saved to: {results_path}")
    
    # 保存完整模型（包含模型结构、参数和训练信息）
    full_model_path = os.path.join(exp_datadir, "/root/WJ/STDN++/EastSea/keshihuamoxing/z/sst_stdn_physics_mgcn_full_model.pth1")
    torch.save({
        'model_state_dict': best_model,
        'model_config': {
            'num_of_vertices': num_of_vertices,
            'num_his': num_his,
            'num_pred': num_pred,
            'in_channels': in_channels,
            'out_channels': out_channels,
            'K': K,
            'd': d,
            'L': L,
            'order': order,
            'physics_weight': physics_weight,
            'spatial_weight': spatial_weight,
            'temporal_weight': temporal_weight
        },
        'training_info': {
            'best_epoch': best_epoch,
            'best_val_loss': val_loss_min,
            'train_time_minutes': total_time / 60,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_mape': test_mape,
            'thermal_diffusivity': final_diffusivity,
            'average_mae': average_mae,
            'average_rmse': average_rmse,
            'average_mape': average_mape
        },
        'normalization': {
            'mean': mean_cpu,
            'std': std_cpu
        }
    }, full_model_path)
    print(f"Full model checkpoint saved to: {full_model_path}")
    
    print("\n✅ Physics-Informed SST-STDN training completed!")


if __name__ == "__main__":
    main()