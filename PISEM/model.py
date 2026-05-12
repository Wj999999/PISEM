"""
基于物理约束时空分解图神经网络的海面温度智能预测方法
Physics-Informed Spatio-Temporal Decomposition Graph Neural Network for SST Prediction

根据专利技术交底书v4实现的完整模型，包含：
1. 数据预处理与图构建
2. 动态关系图学习
3. 时空嵌入学习及融合
4. 趋势-季节性分解机制
5. 编码器-解码器架构
6. 物理约束项
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")


class conv2d_(nn.Module):
    """2D卷积层，用于特征变换"""
    def __init__(self, input_dims, output_dims, kernel_size, stride=(1, 1), 
                 padding='SAME', use_bias=True, activation=F.relu, bn_decay=None):
        super(conv2d_, self).__init__()
        self.activation = activation
        if padding == 'SAME':
            self.padding_size = math.ceil(kernel_size)
        else:
            self.padding_size = [0, 0]
        self.conv = nn.Conv2d(input_dims, output_dims, kernel_size, 
                             stride=stride, padding=0, bias=use_bias)
        self.batch_norm = nn.BatchNorm2d(output_dims, momentum=bn_decay)
        torch.nn.init.xavier_uniform_(self.conv.weight)
        if use_bias:
            torch.nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        x = x.permute(0, 3, 2, 1)
        x = F.pad(x, ([self.padding_size[1], self.padding_size[1], 
                       self.padding_size[0], self.padding_size[0]]))
        x = self.conv(x)
        x = self.batch_norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x.permute(0, 3, 2, 1)


class FC(nn.Module):
    """全连接层模块"""
    def __init__(self, input_dims, units, activations, bn_decay, use_bias=True):
        super(FC, self).__init__()
        if isinstance(units, int):
            units = [units]
            input_dims = [input_dims]
            activations = [activations]
        elif isinstance(units, tuple):
            units = list(units)
            input_dims = list(input_dims)
            activations = list(activations)
        assert type(units) == list
        self.convs = nn.ModuleList([conv2d_(
            input_dims=input_dim,
            output_dims=num_unit,
            kernel_size=[1, 1],
            stride=[1, 1],
            padding='VALID',
            use_bias=use_bias,
            activation=activation,
            bn_decay=bn_decay) for input_dim, num_unit, activation in 
            zip(input_dims, units, activations)])

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        return x


class FeedForward(nn.Module):
    """
    前馈网络模块，用于趋势和季节性分量的特征增强
    对应专利公式(29): Z = LayerNorm(ReLU(W1*input)*W2 + input)
    """
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i+1]) 
                                     for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)
            if i != self.L-1:
                x = F.relu(x)
        if self.res_ln:
            x += inputs
        x = self.ln(x)
        return x


class TEmbedding(nn.Module):
    """
    时间嵌入模块
    对应专利4.1节：将月份(0-11)和天数(0-364)编码为时间嵌入
    
    公式(16)-(21):
    TE = concat(onehot(month), onehot(day))
    TE_embedding = sigmoid(ReLU(W1 * TE) * W2)
    TE_final = sin(TE_embedding)
    """
    def __init__(self, input_dim, D, num_nodes, bn_decay):
        super(TEmbedding, self).__init__()
        # input_dim = 12 (months) + 365 (days) = 377
        self.FC = FC(input_dims=[input_dim, D, D], 
                     units=[D, D, D], 
                     activations=[F.relu, F.relu, torch.sigmoid], 
                     bn_decay=bn_decay)
        self.D = D

    def forward(self, X, T, num_vertex, num_his):
        """
        X: 时间特征 [batch, time_steps, 2] 包含(month, day)
        T: 一年的天数 (365)
        num_vertex: 节点数
        num_his: 历史时间步数
        
        Returns:
            His: 历史时间嵌入 [batch, num_his, num_vertex, D]
            Pred: 预测时间嵌入 [batch, num_pred, num_vertex, D]
        """
        X = X.float()
        
        # 安全地提取月份和日期索引
        month_indices = torch.clamp(X[..., 0].long(), 0, 11)
        day_indices = torch.clamp(X[..., 1].long(), 0, T-1)
        
        # One-hot编码
        batch_size, time_steps = X.shape[0], X.shape[1]
        month_onehot = torch.zeros(batch_size, time_steps, 12, device=X.device)
        day_onehot = torch.zeros(batch_size, time_steps, T, device=X.device)
        
        for i in range(batch_size):
            month_onehot[i] = F.one_hot(month_indices[i], 12).float()
            day_onehot[i] = F.one_hot(day_indices[i], T).float()
        
        # 拼接时间特征 对应公式(16)
        X_processed = torch.cat((month_onehot, day_onehot), dim=-1)
        X_processed = X_processed.unsqueeze(dim=2)  # [batch, time, 1, input_dim]
        
        # 扩展到所有节点 对应公式(17)
        add_vertex = torch.zeros(1, 1, num_vertex, 1, device=X.device)
        X_processed = X_processed + add_vertex  # 广播到 [batch, time, num_vertex, input_dim]
        
        # 全连接层变换 对应公式(18)
        X_processed = self.FC(X_processed)
        
        # 正弦编码 对应公式(20)
        X_processed = torch.sin(X_processed)
        
        # 分离历史和预测时间嵌入 对应公式(22)-(23)
        His = X_processed[:, :num_his]
        Pred = X_processed[:, num_his:]
        
        return His, Pred


class SEmbedding(nn.Module):
    """
    空间嵌入模块
    对应专利4.2节：使用拉普拉斯位置编码获得空间嵌入
    
    公式(24)-(26):
    Z_s = 前k个非零特征向量
    SE = sigmoid(LeakyReLU(LayerNorm(Linear(Z_s))) * W2)
    """
    def __init__(self, D, laplacian_dim=32):
        super(SEmbedding, self).__init__()
        # 拉普拉斯位置编码处理
        self.LaplacianPE1 = nn.Linear(laplacian_dim, laplacian_dim)
        self.Norm1 = nn.LayerNorm(laplacian_dim, elementwise_affine=False)
        self.act = nn.LeakyReLU()
        self.LaplacianPE2 = nn.Linear(laplacian_dim, D)
        self.Norm2 = nn.LayerNorm(D, elementwise_affine=False)
        self.D = D

    def forward(self, lpls, batch_size, time_steps):
        """
        lpls: 拉普拉斯位置编码 [num_nodes, laplacian_dim]
        batch_size: 批次大小
        time_steps: 时间步数
        
        Returns:
            SE: 空间嵌入 [batch_size, time_steps, num_nodes, D]
        """
        # 空间嵌入计算 对应公式(26)
        lap_pos_enc = self.Norm1(self.LaplacianPE1(lpls))
        lap_pos_enc = self.act(lap_pos_enc)
        lap_pos_enc = self.Norm2(self.LaplacianPE2(lap_pos_enc))
        lap_pos_enc = torch.sigmoid(lap_pos_enc)
        
        # 扩展到batch和time维度
        # [num_nodes, D] -> [batch, time, num_nodes, D]
        tensor_neb = lap_pos_enc.unsqueeze(0).expand(batch_size, -1, -1)
        tensor_neb = tensor_neb.unsqueeze(1).repeat(1, time_steps, 1, 1)
        
        return tensor_neb


class SpatioTemporalEmbeddingFusion(nn.Module):
    """
    时空嵌入融合模块
    对应专利4.3节：将时间嵌入和空间嵌入进行融合
    
    公式(27): M = sin(TE_broadcast) + ReLU(SE_broadcast)
    
    其中：
    - TE_broadcast: 时间嵌入在空间维度N上广播
    - SE_broadcast: 空间嵌入在时间维度T上广播
    """
    def __init__(self):
        super(SpatioTemporalEmbeddingFusion, self).__init__()

    def forward(self, TE, SE):
        """
        TE: 时间嵌入 [batch, time, num_nodes, D] (已在空间维度广播)
        SE: 空间嵌入 [batch, time, num_nodes, D] (已在时间维度广播)
        
        Returns:
            M: 融合后的时空嵌入 [batch, time, num_nodes, D]
        """
        # 对应公式(27): M = sin(TE) + ReLU(SE)
        # 使用正弦函数标准化时间嵌入到[-1, 1]范围
        # 使用ReLU保持空间嵌入的非负性
        M = torch.sin(TE) + F.relu(SE)
        
        return M


class Trend(nn.Module):
    """
    趋势分量提取模块
    对应公式(28): X_trend = X ⊙ M (Hadamard积)
    """
    def __init__(self):
        super(Trend, self).__init__()

    def forward(self, X, STEmbedding):
        """
        X: 图卷积后的特征 [batch, time, nodes, D]
        STEmbedding: 融合后的时空嵌入 [batch, time, nodes, D]
        
        Returns:
            trend: 趋势分量 [batch, time, nodes, D]
        """
        return torch.mul(X, STEmbedding)


class Seasonal(nn.Module):
    """
    季节性分量提取模块
    对应公式(29): X_seasonal = X - X_trend
    """
    def __init__(self):
        super(Seasonal, self).__init__()

    def forward(self, X, Trend):
        """
        X: 图卷积后的特征 [batch, time, nodes, D]
        Trend: 趋势分量 [batch, time, nodes, D]
        
        Returns:
            seasonal: 季节性分量 [batch, time, nodes, D]
        """
        return X - Trend


class MAB(nn.Module):
    """
    多头注意力块 (Multi-head Attention Block)
    用于编码器中的时间/空间注意力
    """
    def __init__(self, K, d, input_dim, output_dim, bn_decay):
        super(MAB, self).__init__()
        D = K * d
        self.K = K
        self.d = d
        self.FC_q = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_k = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_v = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC = FC(input_dims=D, units=output_dim, activations=F.relu, bn_decay=bn_decay)

    def forward(self, Q, K, batch_size, type="spatial", mask=None):
        query = self.FC_q(Q)
        key = self.FC_k(K)
        value = self.FC_v(K)
        query = torch.cat(torch.split(query, self.K, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.K, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.K, dim=-1), dim=0)
        
        if type == "temporal":
            query = query.permute(0, 2, 1, 3)
            key = key.permute(0, 2, 1, 3)
            value = value.permute(0, 2, 1, 3)
        
        # 缩放点积注意力 对应公式(35)-(36)
        attention = torch.matmul(query, key.transpose(2, 3))
        attention /= (self.d ** 0.5)
        
        if mask is not None:
            attention = attention.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(attention, dim=-1)
        result = torch.matmul(attention, value)
        
        if type == "temporal":
            result = result.permute(0, 2, 1, 3)
        
        result = torch.cat(torch.split(result, batch_size, dim=0), dim=-1)
        result = self.FC(result)
        
        return result


class MAB_new(nn.Module):
    """
    改进的多头注意力块，用于解码器
    """
    def __init__(self, K, d, input_dim, output_dim, bn_decay):
        super(MAB_new, self).__init__()
        D = K * d
        self.K = K
        self.d = d
        self.FC_q = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_k = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_v = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC = FC(input_dims=D, units=output_dim, activations=F.relu, bn_decay=bn_decay)

    def forward(self, Q, K, batch_size):
        query = self.FC_q(Q)
        key = self.FC_k(K)
        value = self.FC_v(K)
        query = torch.cat(torch.split(query, self.K, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.K, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.K, dim=-1), dim=0)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)
        attention = torch.matmul(query, key.transpose(2, 3))
        attention /= (self.d ** 0.5)
        attention = F.softmax(attention, dim=-1)
        result = torch.matmul(attention, value)
        result = result.permute(0, 2, 1, 3)
        result = torch.cat(torch.split(result, batch_size, dim=0), dim=-1)
        result = self.FC(result)
        return result


class AttentionDecoder(nn.Module):
    """
    瓶颈Transformer解码器块 (BT Block)
    对应专利公式(37)-(39)
    
    通过引入瓶颈向量I，压缩并聚合信息，减少时空维度的复杂度
    """
    def __init__(self, K, d, num_of_vertices, set_dim, bn_decay):
        super(AttentionDecoder, self).__init__()
        D = K * d
        self.d = d
        self.K = K
        self.num_of_vertices = num_of_vertices
        self.set_dim = set_dim
        
        # 瓶颈向量 对应专利中的I
        self.I = nn.Parameter(torch.randn(1, set_dim, self.num_of_vertices, 3*D))
        nn.init.xavier_uniform_(self.I)
        
        # 两阶段的多头注意力
        self.mab0 = MAB_new(K, d, 3*D, 3*D, bn_decay)  # 对应公式(37)
        self.mab1 = MAB_new(K, d, 3*D, D, bn_decay)    # 对应公式(38)

    def forward(self, X, TE, SE, mask=None):
        """
        X: 编码器输出 [batch, time, nodes, D]
        TE: 预测时间嵌入 [batch, time, nodes, D]
        SE: 空间嵌入 [batch, time, nodes, D]
        
        Returns:
            result: 解码器输出 [batch, time, nodes, D]
        """
        batch_size = X.shape[0]
        mid = X
        
        # 拼接输入 对应公式(34): H = [Z || TE || SE]
        X = torch.cat((X, TE, SE), dim=-1)
        
        # 扩展瓶颈向量
        I = self.I.repeat(X.size(0), 1, 1, 1)
        
        # 第一阶段：压缩信息 对应公式(37)
        H = self.mab0(I, X, batch_size)
        
        # 第二阶段：恢复信息 对应公式(38)
        result = self.mab1(X, H, batch_size)
        
        # 残差连接
        return torch.add(mid, result)


class GRU(nn.Module):
    """GRU单元"""
    def __init__(self, outfea):
        super(GRU, self).__init__()
        self.ff = nn.Linear(2*outfea, 2*outfea)
        self.zff = nn.Linear(2*outfea, outfea)
        self.outfea = outfea

    def forward(self, x, xh):
        r, u = torch.split(torch.sigmoid(self.ff(torch.cat([x, xh], -1))), self.outfea, -1)
        z = torch.tanh(self.zff(torch.cat([x, r*xh], -1)))
        x = u * z + (1-u) * xh
        return x


class GRUEncoder(nn.Module):
    """
    GRU编码器
    对应专利公式(30)-(32)
    """
    def __init__(self, outfea, num_step):
        super(GRUEncoder, self).__init__()
        self.gru = nn.ModuleList([GRU(outfea) for i in range(num_step)])

    def forward(self, x):
        B, T, N, F = x.shape
        hidden_state = torch.zeros([B, N, F], device=x.device)
        output = []
        for i in range(T):
            gx = x[:, i, :, :]
            gh = hidden_state
            hidden_state = self.gru[i](gx, gh)
            output.append(hidden_state)
        output = torch.stack(output, 1)
        return output


class MGCNGraphLayer(nn.Module):
    """
    记忆图卷积网络(MGCN)图卷积层
    对应专利3.2节 图卷积层
    
    使用Chebyshev多项式近似图卷积操作
    对应公式(11)-(15)
    """
    def __init__(self, c_in, c_out, K=3, dropout=0.3, bn_decay=0.1):
        super(MGCNGraphLayer, self).__init__()
        self.K = K  # 切比雪夫多项式阶数
        self.c_in = c_in
        self.c_out = c_out
        self.dropout = dropout
        
        # 切比雪夫多项式系数参数 对应θ_k
        self.theta = nn.Parameter(torch.FloatTensor(K, c_in, c_out))
        nn.init.xavier_uniform_(self.theta)
        
        # 残差连接的线性层
        if c_in != c_out:
            self.residual_conv = nn.Linear(c_in, c_out)
        else:
            self.residual_conv = None
            
        self.bn = nn.BatchNorm1d(c_out, momentum=bn_decay)
        self.dropout_layer = nn.Dropout(dropout)

    def compute_laplacian(self, adj):
        """
        计算归一化拉普拉斯矩阵
        对应公式(11): L = I - D^(-1/2) * A * D^(-1/2)
        """
        N = adj.shape[-1]
        
        if adj.dim() == 3:
            # 批量邻接矩阵，取平均
            adj = torch.mean(adj, dim=0)
        
        # 计算度矩阵
        d = torch.sum(adj, dim=1)
        d[d == 0] = 1e-5
        
        # 计算 D^(-1/2)
        d_inv_sqrt = torch.pow(d, -0.5)
        d_inv_sqrt_diag = torch.diag(d_inv_sqrt)
        
        # 计算归一化拉普拉斯矩阵
        identity = torch.eye(N, device=adj.device)
        L = identity - torch.matmul(torch.matmul(d_inv_sqrt_diag, adj), d_inv_sqrt_diag)
        
        return L

    def chebyshev_polynomials(self, L, K):
        """
        计算切比雪夫多项式
        对应公式(12)-(13):
        T_0 = I
        T_1 = L_scaled  
        T_k = 2*L_scaled*T_{k-1} - T_{k-2}
        """
        N = L.shape[0]
        
        # 计算最大特征值 对应公式(12)
        try:
            eigenvals = torch.linalg.eigvalsh(L)
            lambda_max = torch.max(eigenvals)
        except:
            lambda_max = torch.tensor(2.0, device=L.device)
        
        # 尺度变换: L_scaled = 2*L/lambda_max - I
        if lambda_max > 1e-5:
            L_scaled = 2 * L / lambda_max - torch.eye(N, device=L.device)
        else:
            L_scaled = L
        
        # 初始化切比雪夫多项式
        cheb_polynomials = []
        
        # T_0 = I
        T_0 = torch.eye(N, device=L.device)
        cheb_polynomials.append(T_0)
        
        if K > 1:
            # T_1 = L_scaled
            T_1 = L_scaled.clone()
            cheb_polynomials.append(T_1)
            
            # T_k = 2*L_scaled*T_{k-1} - T_{k-2}
            for k in range(2, K):
                T_k = 2 * torch.matmul(L_scaled, cheb_polynomials[k-1]) - cheb_polynomials[k-2]
                cheb_polynomials.append(T_k)
        
        return cheb_polynomials

    def forward(self, x, support):
        """
        前向传播
        对应公式(14): H_L = Σ(T_k(L) * X * θ_k)
        
        x: [batch_size, time_steps, num_nodes, features]
        support: 邻接矩阵列表
        """
        batch_size, time_steps, num_nodes, _ = x.shape
        
        # 重塑为 [batch_size * time_steps, num_nodes, features]
        x_reshaped = x.contiguous().view(-1, num_nodes, self.c_in)
        
        outputs = []
        
        for adj in support:
            # 计算拉普拉斯矩阵
            L = self.compute_laplacian(adj)
            
            # 计算切比雪夫多项式
            cheb_polys = self.chebyshev_polynomials(L, self.K)
            
            # 应用图卷积 对应公式(14)
            graph_signal = []
            for k in range(self.K):
                # T_k(L) * X
                Tk_x = torch.matmul(cheb_polys[k], x_reshaped)
                # 应用参数矩阵
                Tk_x_theta = torch.matmul(Tk_x, self.theta[k])
                graph_signal.append(Tk_x_theta)
            
            # 求和所有阶的结果
            output = torch.stack(graph_signal, dim=0).sum(dim=0)
            outputs.append(output)
        
        # 如果有多个支持矩阵，求平均
        if len(outputs) > 1:
            h = torch.stack(outputs, dim=0).mean(dim=0)
        else:
            h = outputs[0]
        
        # 残差连接 对应公式(15)
        if self.residual_conv is not None:
            residual = self.residual_conv(x_reshaped)
        else:
            residual = x_reshaped
        
        # 应用残差连接和激活函数
        h = h + residual
        h = F.relu(h)
        
        # Batch normalization
        h = h.transpose(1, 2).contiguous()
        h = self.bn(h)
        h = h.transpose(1, 2).contiguous()
        
        # Dropout
        h = self.dropout_layer(h)
        
        # 重塑回原始形状
        h = h.contiguous().view(batch_size, time_steps, num_nodes, self.c_out)
        
        return h


class PhysicsInformedSSTDN(nn.Module):
    """
    基于物理约束时空分解图神经网络的海面温度智能预测模型
    Physics-Informed Spatio-Temporal Decomposition Network for SST Prediction
    
    完整实现专利中描述的所有模块：
    1. 动态关系图学习
    2. 时空嵌入学习及融合
    3. 趋势-季节性分解
    4. 编码器-解码器架构
    5. 物理约束损失
    """
    def __init__(self, args, bn_decay, grid_info=None):
        super(PhysicsInformedSSTDN, self).__init__()
        
        data_config = args['Data']
        training_config = args['Training']
        
        # 模型参数
        L = int(training_config['L'])  # 解码器层数
        K = int(training_config['K'])  # 注意力头数
        d = int(training_config['d'])  # 每个头的维度
        D = K * d  # 隐藏层维度
        
        self.L = L
        self.K = K
        self.d = d
        self.D = D
        self.order = int(training_config['order'])  # Chebyshev多项式阶数
        self.num_his = int(training_config['num_his'])
        self.num_pred = int(training_config['num_pred'])
        self.num_of_vertices = int(data_config['num_of_vertices'])
        set_dim = int(training_config['reference'])
        
        # 时间嵌入维度: 12(月) + 365(天)
        self.input_dim = 365 + 12
        
        # 网格信息用于物理约束
        self.grid_info = grid_info
        
        # 可学习的热扩散系数 对应公式(43)中的α
        self.thermal_diffusivity = nn.Parameter(torch.tensor(1e-5, dtype=torch.float32))
        
        # ========== 模块1: 初始处理 ==========
        # 对应公式(6): 将输入从1维映射到D维
        self.FC_1 = FC(input_dims=[1, D], units=[D, D], 
                       activations=[F.relu, None], bn_decay=bn_decay)
        
        # ========== 模块2: 动态关系图学习 ==========
        # 对应公式(7)-(10)
        # 时隙嵌入 E^t
        self.nodevec_p1 = nn.Parameter(torch.randn(365, D), requires_grad=True)
        # 起始节点嵌入 E^s
        self.nodevec_p2 = nn.Parameter(torch.randn(self.num_of_vertices, D), requires_grad=True)
        # 结束节点嵌入 E^e
        self.nodevec_p3 = nn.Parameter(torch.randn(self.num_of_vertices, D), requires_grad=True)
        # 核心张量 K
        self.nodevec_pk = nn.Parameter(torch.randn(D, D, D), requires_grad=True)
        
        # 融合系数 对应公式(10)中的β
        self.fusion_beta = nn.Parameter(torch.tensor(0.5))
        
        # MGCN图卷积层
        self.MGCN = MGCNGraphLayer(D, D, K=self.order, dropout=0.3, bn_decay=bn_decay)
        
        # ========== 模块3: 时空嵌入学习 ==========
        # 时间嵌入
        self.TEmbedding = TEmbedding(self.input_dim, D, self.num_of_vertices, bn_decay)
        # 空间嵌入
        self.SEmbedding = SEmbedding(D)
        # 时空嵌入融合 对应公式(27)
        self.STFusion = SpatioTemporalEmbeddingFusion()
        
        # ========== 模块4: 趋势-季节性分解 ==========
        # 对应公式(28)-(29)
        self.Trend = Trend()
        self.Seasonal = Seasonal()
        self.FeedForward_for_t = FeedForward([D, D], res_ln=True)
        self.FeedForward_for_s = FeedForward([D, D], res_ln=True)
        
        # ========== 模块5: 编码器 ==========
        # 对应公式(30)-(32)
        self.GRU_Trend = GRUEncoder(D, self.num_his)
        self.GRU_Seasonal = GRUEncoder(D, self.num_his)
        
        # ========== 模块6: 解码器 ==========
        # 对应公式(34)-(39)
        self.decoder = nn.ModuleList([
            AttentionDecoder(K, d, self.num_of_vertices, set_dim, bn_decay) 
            for _ in range(L)
        ])
        
        # ========== 模块7: 输出层 ==========
        # 对应公式(40)-(41)
        out_channels = int(training_config['out_channels'])
        self.FC_2 = FC(input_dims=[D, D], units=[D, out_channels], 
                       activations=[F.relu, None], bn_decay=bn_decay)

    def dgconstruct(self, time_embedding, source_embedding, target_embedding, core_embedding):
        """
        动态邻接矩阵构建
        对应公式(7)-(9)
        
        A'_{t,i,j} = Σ K_{o,q,r} * E^t_{t,o} * E^e_{i,q} * E^s_{j,r}
        """
        # 三线性映射 对应公式(7)
        adp = torch.einsum('ai,ijk->ajk', time_embedding, core_embedding)
        adp = torch.einsum('bj,ajk->abk', source_embedding, adp)
        adp = torch.einsum('ck,abk->abc', target_embedding, adp)
        
        # 非负裁剪和softmax归一化 对应公式(8)-(9)
        adp = F.softmax(F.relu(adp), dim=2)
        
        return adp

    def compute_spatial_derivatives(self, sst_pred, grid_shape):
        """
        计算SST的空间二阶导数（拉普拉斯算子）
        对应公式(46)-(48)
        """
        batch_size, time_steps, num_nodes, _ = sst_pred.shape
        
        if grid_shape is None:
            return torch.zeros_like(sst_pred)
        
        n_lat, n_lon = grid_shape
        
        if num_nodes != n_lat * n_lon:
            return torch.zeros_like(sst_pred)
        
        # 重塑为网格格式
        sst_grid = sst_pred.squeeze(-1).view(batch_size, time_steps, n_lat, n_lon)
        
        # 计算拉普拉斯算子
        laplacian = torch.zeros_like(sst_grid)
        
        # x方向二阶导数 对应公式(46)
        d2_dx2 = torch.zeros_like(sst_grid)
        d2_dx2[:, :, :, 1:-1] = (sst_grid[:, :, :, 2:] - 
                                 2 * sst_grid[:, :, :, 1:-1] + 
                                 sst_grid[:, :, :, :-2])
        
        # y方向二阶导数 对应公式(47)
        d2_dy2 = torch.zeros_like(sst_grid)
        d2_dy2[:, :, 1:-1, :] = (sst_grid[:, :, 2:, :] - 
                                 2 * sst_grid[:, :, 1:-1, :] + 
                                 sst_grid[:, :, :-2, :])
        
        # 总拉普拉斯 对应公式(48)
        laplacian = d2_dx2 + d2_dy2
        
        return laplacian.view(batch_size, time_steps, num_nodes, 1)

    def compute_temporal_derivative(self, sst_pred):
        """
        计算SST的时间导数
        对应公式(44)
        """
        batch_size, time_steps, num_nodes, _ = sst_pred.shape
        
        dt_sst = torch.zeros_like(sst_pred)
        if time_steps > 1:
            dt_sst[:, :-1, :, :] = sst_pred[:, 1:, :, :] - sst_pred[:, :-1, :, :]
        
        return dt_sst

    def physics_loss(self, sst_pred, grid_shape=None):
        """
        物理约束损失
        基于热扩散方程 对应公式(42)-(43): ∂T/∂t = α∇²T
        物理残差 对应公式(49)
        """
        dt_sst = self.compute_temporal_derivative(sst_pred)
        laplacian_sst = self.compute_spatial_derivatives(sst_pred, grid_shape)
        
        # 物理残差 R = ∂T/∂t - α∇²T
        physics_residual = dt_sst - self.thermal_diffusivity * laplacian_sst
        
        # 物理损失 对应公式(49)
        physics_loss = torch.mean(physics_residual ** 2)
        
        return physics_loss

    def spatial_smoothness_loss(self, sst_pred):
        """
        空间平滑性损失
        对应公式(50)
        """
        batch_size, time_steps, num_nodes, _ = sst_pred.shape
        
        smoothness_loss = torch.tensor(0.0, device=sst_pred.device)
        if num_nodes > 1:
            diff = sst_pred[:, :, 1:, :] - sst_pred[:, :, :-1, :]
            smoothness_loss = torch.mean(diff ** 2)
        
        return smoothness_loss

    def temporal_smoothness_loss(self, sst_pred):
        """
        时间平滑性损失
        对应公式(51)
        """
        batch_size, time_steps, num_nodes, _ = sst_pred.shape
        
        if time_steps > 1:
            diff = sst_pred[:, 1:, :, :] - sst_pred[:, :-1, :, :]
            temporal_loss = torch.mean(diff ** 2)
        else:
            temporal_loss = torch.tensor(0.0, device=sst_pred.device)
        
        return temporal_loss

    def forward(self, X, TE, lpls, mode, mask=None, return_physics_terms=False):
        """
        前向传播
        
        Args:
            X: 输入SST序列 [batch, time, nodes, 1]
            TE: 时间特征 [batch, time, 2] (month, day)
            lpls: 拉普拉斯位置编码 [nodes, 32]
            mode: 训练/测试模式
            mask: 可选的掩码
            return_physics_terms: 是否返回物理约束项
            
        Returns:
            result: 预测结果 [batch, num_pred, nodes, out_channels]
            physics_terms: (可选) 物理约束相关的损失项
        """
        batch_size = X.shape[0]
        
        # ========== 步骤1: 初始处理 ==========
        # 对应公式(6): 将输入映射到隐藏维度
        X = self.FC_1(X)  # [batch, time, nodes, D]
        
        # ========== 步骤2: 动态关系图学习 ==========
        # 2.1 构建动态邻接矩阵 对应公式(7)-(9)
        ind = TE[:, 0, 1]  # 获取day of year索引
        ind = torch.clamp(ind.long(), 0, 364)
        
        adp = self.dgconstruct(
            self.nodevec_p1[ind],  # 时间嵌入
            self.nodevec_p2,       # 起始节点嵌入
            self.nodevec_p3,       # 结束节点嵌入
            self.nodevec_pk        # 核心张量
        )
        
        new_supports = [adp]
        
        # 2.2 MGCN图卷积 对应公式(14)-(15)
        X = self.MGCN(X, new_supports)  # [batch, time, nodes, D]
        
        # ========== 步骤3: 时空嵌入学习及融合 ==========
        # 3.1 获取空间嵌入 对应公式(26)
        SE = self.SEmbedding(lpls, batch_size, self.num_his)  # [batch, num_his, nodes, D]
        
        # 3.2 获取时间嵌入 对应公式(18)-(21)
        TE_his, TE_pred = self.TEmbedding(TE, 365, self.num_of_vertices, self.num_his)
        # TE_his: [batch, num_his, nodes, D]
        # TE_pred: [batch, num_pred, nodes, D]
        
        # 3.3 时空嵌入融合 对应公式(27)
        # M = sin(TE) + ReLU(SE)
        STE_his = self.STFusion(TE_his, SE)  # [batch, num_his, nodes, D]
        
        # 为预测部分准备空间嵌入
        SE_pred = self.SEmbedding(lpls, batch_size, self.num_pred)
        
        # ========== 步骤4: 趋势-季节性分解 ==========
        # 4.1 提取趋势分量 对应公式(28)
        trend = self.Trend(X, STE_his)  # [batch, num_his, nodes, D]
        
        # 4.2 提取季节性分量 对应公式(29)
        seasonal = self.Seasonal(X, trend)  # [batch, num_his, nodes, D]
        
        # 4.3 前馈网络增强
        trend = self.FeedForward_for_t(trend)
        seasonal = self.FeedForward_for_s(seasonal)
        
        # ========== 步骤5: 编码 ==========
        # 对应公式(30)-(32)
        trend_encoded = self.GRU_Trend(trend)
        seasonal_encoded = self.GRU_Seasonal(seasonal)
        
        # 对应公式(33): Y = Y_trend + Y_seasonal
        result = trend_encoded + seasonal_encoded
        
        # ========== 步骤6: 解码 ==========
        # 对应公式(34)-(39)
        for net in self.decoder:
            result = net(result, TE_pred, SE_pred, None)
        
        # ========== 步骤7: 输出 ==========
        # 对应公式(40)-(41)
        result = self.FC_2(result)
        
        if return_physics_terms:
            grid_shape = getattr(self, 'grid_shape', None)
            physics_loss = self.physics_loss(result, grid_shape)
            spatial_loss = self.spatial_smoothness_loss(result)
            temporal_loss = self.temporal_smoothness_loss(result)
            
            return result, {
                'physics_loss': physics_loss,
                'spatial_smoothness_loss': spatial_loss,
                'temporal_smoothness_loss': temporal_loss,
                'thermal_diffusivity': self.thermal_diffusivity
            }
        
        return result


def make_physics_sst_model(config, grid_info=None, bn_decay=0.1):
    """
    创建带物理约束的SST-STDN模型
    
    Args:
        config: 配置文件
        grid_info: 网格信息（用于物理约束计算）
        bn_decay: 批归一化衰减率
        
    Returns:
        model: 初始化后的模型
    """
    model = PhysicsInformedSSTDN(config, bn_decay=bn_decay, grid_info=grid_info)
    
    # 设置网格形状
    if grid_info is not None and 'original_shape' in grid_info:
        model.grid_shape = tuple(grid_info['original_shape'])
    else:
        model.grid_shape = None
    
    # 初始化参数
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return model