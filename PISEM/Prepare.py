#!/usr/bin/env python3
"""
SST日分辨率数据处理脚本（修复版）
================================
修复了时间坐标检测问题（valid_time vs time）
"""

import numpy as np
import xarray as xr
import pandas as pd
import argparse
import configparser
import os
from sklearn.neighbors import BallTree
from scipy.interpolate import griddata


def load_sst_data(nc_file_path, variable_name='sst'):
    """从NetCDF文件加载海表面温度数据"""
    ds = xr.open_dataset(nc_file_path)
    
    print(f"\n数据集变量: {list(ds.data_vars)}")
    print(f"数据集坐标: {list(ds.coords)}")
    print(f"数据集维度: {dict(ds.sizes)}")
    
    # 获取SST数据
    if variable_name in ds:
        sst_data = ds[variable_name]
    else:
        for var in ds.data_vars:
            if 'sst' in var.lower() or 'temp' in var.lower():
                sst_data = ds[var]
                variable_name = var
                print(f"自动检测到SST变量: {var}")
                break
        else:
            raise ValueError(f"未找到SST变量。可用变量: {list(ds.data_vars)}")
    
    print(f"\n原始SST数据维度: {sst_data.dims}")
    print(f"原始SST数据形状: {sst_data.shape}")
    
    # ========== 修复：正确检测时间坐标 ==========
    # 优先使用 valid_time（ERA5等数据常用）
    time_coord_name = None
    lon_coord_name = None
    lat_coord_name = None
    
    # 检查 valid_time
    if 'valid_time' in ds.coords or 'valid_time' in ds.sizes:
        time_coord_name = 'valid_time'
        print(f"使用 valid_time 作为时间坐标")
    else:
        # 找最大的时间维度
        for dim_name, dim_size in ds.sizes.items():
            if 'time' in dim_name.lower() and dim_size > 10:
                time_coord_name = dim_name
                break
    
    # 检测经纬度
    for coord_name in list(ds.coords) + list(ds.sizes.keys()):
        coord_lower = coord_name.lower()
        if 'lon' in coord_lower and lon_coord_name is None:
            lon_coord_name = coord_name
        elif 'lat' in coord_lower and lat_coord_name is None:
            lat_coord_name = coord_name
    
    print(f"检测到的坐标: 时间={time_coord_name}, 经度={lon_coord_name}, 纬度={lat_coord_name}")
    
    # 获取坐标值
    time_coords = ds[time_coord_name]
    lon_coords = ds[lon_coord_name]
    lat_coords = ds[lat_coord_name]
    
    print(f"时间坐标长度: {len(time_coords)}")
    
    # 转换为numpy数组
    sst_values = sst_data.values
    
    # 处理4维数据
    if len(sst_values.shape) == 4:
        print(f"\n检测到4维数据: {sst_values.shape}")
        print(f"取第一个ensemble成员...")
        sst_values = sst_values[0]
        print(f"处理后形状: {sst_values.shape}")
    
    print(f"\nSST数据形状: {sst_values.shape}")
    print(f"时间范围: {time_coords.values[0]} 到 {time_coords.values[-1]}")
    print(f"总天数: {sst_values.shape[0]}")
    print(f"经度范围: {float(lon_coords.min()):.2f}° ~ {float(lon_coords.max()):.2f}°")
    print(f"纬度范围: {float(lat_coords.min()):.2f}° ~ {float(lat_coords.max()):.2f}°")
    
    return sst_values, time_coords, lon_coords, lat_coords, ds


def create_spatial_graph(lon_coords, lat_coords, max_distance_km=200, max_neighbors=8):
    """创建空间邻接图（BallTree加速）"""
    print(f"\n创建空间邻接图...")
    
    lon_values = lon_coords.values if hasattr(lon_coords, 'values') else np.array(lon_coords)
    lat_values = lat_coords.values if hasattr(lat_coords, 'values') else np.array(lat_coords)
    
    lon_grid, lat_grid = np.meshgrid(lon_values, lat_values)
    grid_points = np.column_stack([lat_grid.ravel(), lon_grid.ravel()])
    
    n_points = len(grid_points)
    print(f"网格点数: {n_points}")
    
    print(f"构建BallTree...")
    grid_points_rad = np.radians(grid_points)
    tree = BallTree(grid_points_rad, metric='haversine')
    
    EARTH_RADIUS = 6371.0
    
    print(f"查询邻居（最大距离={max_distance_km}km, 最大邻居数={max_neighbors}）...")
    distances, indices = tree.query(grid_points_rad, k=min(max_neighbors + 1, n_points))
    
    adj_matrix = np.zeros((n_points, n_points))
    
    for i in range(n_points):
        for j_idx in range(1, len(indices[i])):
            j = indices[i][j_idx]
            dist_km = distances[i][j_idx] * EARTH_RADIUS
            if dist_km <= max_distance_km:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1
    
    print(f"邻接矩阵形状: {adj_matrix.shape}")
    print(f"边数: {int(np.sum(adj_matrix) / 2)}")
    
    return adj_matrix, grid_points


def reshape_sst_for_model(sst_data, lat_coords, lon_coords):
    """将SST数据重塑为模型输入格式"""
    print(f"\n重塑SST数据...")
    
    n_time = sst_data.shape[0]
    n_lat = len(lat_coords)
    n_lon = len(lon_coords)
    n_nodes = n_lat * n_lon
    
    print(f"n_time={n_time}, n_lat={n_lat}, n_lon={n_lon}, n_nodes={n_nodes}")
    
    sst_reshaped = np.zeros((n_time, n_nodes, 1))
    for t in range(n_time):
        sst_reshaped[t, :, 0] = sst_data[t].ravel()
    
    # 处理NaN - 强制填充所有NaN
    nan_count = np.sum(np.isnan(sst_reshaped))
    if nan_count > 0:
        print(f"发现 {nan_count} 个NaN值，进行插值填充...")
        lat_values = lat_coords.values if hasattr(lat_coords, 'values') else np.array(lat_coords)
        lon_values = lon_coords.values if hasattr(lon_coords, 'values') else np.array(lon_coords)
        
        for t in range(n_time):
            time_slice = sst_reshaped[t, :, 0]
            nan_indices = np.isnan(time_slice)
            
            if nan_indices.any() and (~nan_indices).any():
                temp_2d = time_slice.reshape(n_lat, n_lon)
                lon_grid, lat_grid = np.meshgrid(lon_values, lat_values)
                
                valid_points = np.column_stack([lat_grid[~np.isnan(temp_2d)], lon_grid[~np.isnan(temp_2d)]])
                valid_values = temp_2d[~np.isnan(temp_2d)]
                nan_points = np.column_stack([lat_grid[np.isnan(temp_2d)], lon_grid[np.isnan(temp_2d)]])
                
                if len(valid_points) > 0 and len(nan_points) > 0:
                    interpolated = griddata(valid_points, valid_values, nan_points, method='nearest')
                    temp_2d[np.isnan(temp_2d)] = interpolated
                    sst_reshaped[t, :, 0] = temp_2d.ravel()
    
    # ========== 强制处理剩余NaN ==========
    remaining_nan = np.sum(np.isnan(sst_reshaped))
    if remaining_nan > 0:
        print(f"仍有 {remaining_nan} 个NaN，使用全局均值填充...")
        global_mean = np.nanmean(sst_reshaped)
        sst_reshaped = np.nan_to_num(sst_reshaped, nan=global_mean)
    
    # 最终检查
    final_nan = np.sum(np.isnan(sst_reshaped))
    print(f"最终NaN数量: {final_nan}")
    print(f"数据范围: {np.min(sst_reshaped):.2f} ~ {np.max(sst_reshaped):.2f}")
    print(f"重塑后数据形状: {sst_reshaped.shape}")
    return sst_reshaped


def seq2instance(data, num_his, num_pred):
    """将时间序列转换为训练样本"""
    num_step = data.shape[0]
    num_sample = num_step - num_his - num_pred + 1
    
    if num_sample <= 0:
        raise ValueError(f"数据长度({num_step})不足以创建样本，需要至少 {num_his + num_pred} 个时间步")
    
    x = []
    y = []
    for i in range(num_sample):
        x.append(data[i: i + num_his])
        y.append(data[i + num_his: i + num_his + num_pred])
    
    return np.array(x), np.array(y)


def create_time_embedding_data(time_coords, num_his, num_pred):
    """创建时间嵌入数据"""
    times = pd.to_datetime(time_coords.values)
    
    month = times.month.values - 1
    day_of_year = times.dayofyear.values - 1
    
    print(f"时间特征: 月份范围={month.min()}-{month.max()}, 年中天数={day_of_year.min()}-{day_of_year.max()}")
    
    time_features = np.column_stack([month, day_of_year])
    
    num_step = len(time_features)
    num_sample = num_step - num_his - num_pred + 1
    
    if num_sample <= 0:
        raise ValueError(f"时间坐标长度({num_step})不足")
    
    time_x = []
    time_y = []
    for i in range(num_sample):
        time_x.append(time_features[i: i + num_his])
        time_y.append(time_features[i + num_his: i + num_his + num_pred])
    
    time_combined = np.concatenate([np.array(time_x), np.array(time_y)], axis=1)
    return time_combined.astype(np.int32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default='/root/WJ/STDN++/conf/SST_construct_samples.conf', type=str)
    args = parser.parse_args()
    
    config = configparser.ConfigParser()
    print('Read configuration file: %s' % (args.config))
    config.read(args.config)
    
    data_config = config['Data']
    training_config = config['Training']
    
    nc_file_path = data_config['nc_file_path']
    variable_name = data_config.get('variable_name', 'sst')
    output_dir = data_config['output_dir']
    train_ratio = float(data_config['train_ratio'])
    val_ratio = float(data_config['val_ratio'])
    test_ratio = float(data_config['test_ratio'])
    num_his = int(training_config['num_his'])
    num_pred = int(training_config['num_pred'])
    max_distance_km = float(data_config.get('max_distance_km', 200))
    max_neighbors = int(data_config.get('max_neighbors', 8))
    
    print("=" * 60)
    print(f"历史窗口: {num_his}天, 预测窗口: {num_pred}天")
    print("=" * 60)
    
    # 加载数据
    sst_data, time_coords, lon_coords, lat_coords, ds = load_sst_data(nc_file_path, variable_name)
    
    # 创建空间图
    adj_matrix, grid_points = create_spatial_graph(lon_coords, lat_coords, max_distance_km, max_neighbors)
    
    # 重塑数据
    sst_reshaped = reshape_sst_for_model(sst_data, lat_coords, lon_coords)
    
    # 数据集划分
    n_time = sst_reshaped.shape[0]
    train_size = int(n_time * train_ratio)
    val_size = int(n_time * val_ratio)
    test_size = n_time - train_size - val_size
    
    train_data = sst_reshaped[:train_size]
    val_data = sst_reshaped[train_size:train_size + val_size]
    test_data = sst_reshaped[-test_size:]
    
    # 时间坐标也要对应划分
    train_time = time_coords[:train_size]
    val_time = time_coords[train_size:train_size + val_size]
    test_time = time_coords[-test_size:]
    
    print(f"\n数据集划分:")
    print(f"  Train: {train_size}天 ({train_time.values[0]} ~ {train_time.values[-1]})")
    print(f"  Val: {val_size}天 ({val_time.values[0]} ~ {val_time.values[-1]})")
    print(f"  Test: {test_size}天 ({test_time.values[0]} ~ {test_time.values[-1]})")
    
    # 创建样本
    sets = {'train': train_data, 'val': val_data, 'test': test_data}
    times = {'train': train_time, 'val': val_time, 'test': test_time}
    xy = {}
    te = {}
    
    for set_name in sets.keys():
        data_set = sets[set_name]
        X, Y = seq2instance(data_set, num_his, num_pred)
        xy[set_name] = [X, Y]
        te[set_name] = create_time_embedding_data(times[set_name], num_his, num_pred)
    
    x_trains, y_trains = xy['train'][0], xy['train'][1]
    x_vals, y_vals = xy['val'][0], xy['val'][1]
    x_tests, y_tests = xy['test'][0], xy['test'][1]
    
    trainTEs = te['train']
    valTEs = te['val']
    testTEs = te['test']
    
    print("\n最终数据形状:")
    print(f"  train: X={x_trains.shape}, Y={y_trains.shape}")
    print(f"  val: X={x_vals.shape}, Y={y_vals.shape}")
    print(f"  test: X={x_tests.shape}, Y={y_tests.shape}")
    
    # 保存
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    adj_path = os.path.join(output_dir, "sst_adjacency.npy")
    np.save(adj_path, adj_matrix)
    print(f"\n✅ 邻接矩阵: {adj_path}")
    
    output_path = os.path.join(output_dir, f"sst_samples_{num_his}_{num_pred}.npz")
    np.savez_compressed(
        output_path,
        train_x=x_trains, train_target=y_trains,
        val_x=x_vals, val_target=y_vals,
        test_x=x_tests, test_target=y_tests,
        trainTE=trainTEs, testTE=testTEs, valTE=valTEs,
        lon_coords=lon_coords.values if hasattr(lon_coords, 'values') else lon_coords,
        lat_coords=lat_coords.values if hasattr(lat_coords, 'values') else lat_coords,
        grid_points=grid_points,
        original_shape=np.array([len(lat_coords), len(lon_coords)])  # 添加这个字段
    )
    print(f"✅ 训练数据: {output_path}")
    
    grid_info_path = os.path.join(output_dir, "grid_info.npz")
    np.savez(
        grid_info_path,
        lon_coords=lon_coords.values if hasattr(lon_coords, 'values') else lon_coords,
        lat_coords=lat_coords.values if hasattr(lat_coords, 'values') else lat_coords,
        grid_points=grid_points,
        original_shape=(len(lat_coords), len(lon_coords))
    )
    print(f"✅ 网格信息: {grid_info_path}")
    
    ds.close()
    print("\n✅ 数据处理完成!")