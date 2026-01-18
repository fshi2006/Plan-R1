import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.utils import dense_to_sparse
from typing import Dict

from layers import GraphAttention
from layers import TwoLayerMLP
from utils import compute_angles_lengths_2D
from utils import init_weights
from utils import wrap_angle
from utils import drop_edge_between_samples
from utils import transform_point_to_local_coordinate
from utils import move_dict_to_device

class Backbone(nn.Module):
    def __init__(self,
                 token_dict: Dict,
                 num_tokens: int,
                 interval: int,
                 hidden_dim: int,
                 num_historical_steps: int,
                 num_future_steps: int,
                 agent_radius: float,
                 polygon_radius: float,
                 num_attn_layers: int, 
                 num_heads: int,
                 dropout: float) -> None:
        super(Backbone, self).__init__()
        self.token_dict = token_dict
        self.num_tokens = num_tokens
        self.interval = interval
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.num_historical_intervals = num_historical_steps // interval
        self.num_intervals = (num_future_steps + num_historical_steps) // interval
        self.agent_radius = agent_radius
        self.polygon_radius = polygon_radius
        self.num_attn_layers = num_attn_layers
        self.num_heads = num_heads
        self.dropout = dropout

        # 1. 静态属性 Embedding
        # 能够区分 车、人、骑行者
        self._agent_types = ['Vehicle', 'Pedestrian', 'Bicycle']
        self._agent_type_embs = nn.Embedding(len(self._agent_types), hidden_dim)
        self._identity_types = ['Ego', 'Agent']
        self._identity_type_embs = nn.Embedding(len(self._identity_types), hidden_dim)

        # 2. 物理属性编码器
        # 输入维度4: [长度, 宽度, 高度, ?] -> 映射到 hidden_dim
        self.agent_emb_layer = TwoLayerMLP(input_dim=4, hidden_dim=hidden_dim, output_dim=hidden_dim)

        # 3. 动作 Token Embedding (核心)
        # 把离散的动作 ID (0~1024) 变成向量。不同类型的 Agent 动作模式不同，所以用不同的表。
        self.token_emb_vehicle = nn.Embedding(num_tokens, hidden_dim)
        self.token_emb_pedestrian = nn.Embedding(num_tokens, hidden_dim)
        self.token_emb_bicycle = nn.Embedding(num_tokens, hidden_dim)

        # 4. 融合层
        # 将 (静态属性 + 物理属性) 与 (动作 Token 特征) 融合
        # 输入维度 * 2 是因为它是 concat 操作
        self.fusion_layer = TwoLayerMLP(input_dim=hidden_dim * 2, hidden_dim=hidden_dim, output_dim=hidden_dim)

        # 5. 边特征编码器 (Edge Encoders)
        # k2k_t (Key-to-Key Temporal): 同一个 Agent 不同时刻的关系。输入6维
        self.k2k_t_emb_layer = TwoLayerMLP(input_dim=6, hidden_dim=hidden_dim, output_dim=hidden_dim)
        # g2k (Graph/Map-to-Key): 地图到 Agent 的关系
        self.g2k_emb_layer = TwoLayerMLP(input_dim=6, hidden_dim=hidden_dim, output_dim=hidden_dim)
        # k2k_a (Key-to-Key Agent): Agent 到 Agent 的关系
        self.k2k_a_emb_layer = TwoLayerMLP(input_dim=5, hidden_dim=hidden_dim, output_dim=hidden_dim)

        # 6. Attention 层堆叠 (多层 Transformer)
        # 这里用了 ModuleList 堆叠 num_attn_layers 层
        # has_edge_attr=True 表示我们会把相对位置编码放进去
        self.k2k_t_attn_layers = nn.ModuleList([GraphAttention(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout, has_edge_attr=True, if_self_attention=True) for _ in range(num_attn_layers)])
        self.g2k_attn_layers = nn.ModuleList([GraphAttention(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout, has_edge_attr=True, if_self_attention=False) for _ in range(num_attn_layers)])
        self.k2k_a_attn_layers = nn.ModuleList([GraphAttention(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout, has_edge_attr=True, if_self_attention=True) for _ in range(num_attn_layers)])

        self.apply(init_weights)

    def forward(self, data: Batch, g_embs: torch.Tensor) -> torch.Tensor:
        # agent embedding
        a_box = data['agent']['box']                                     #[(N1,...,Nb),4]
        a_type = data['agent']['type'].long()
        a_identity = data['agent']['identity'].long()
        # 融合 物理尺寸 + 类型 + 身份
        a_embs = self.agent_emb_layer(input=a_box) + self._agent_type_embs(a_type) + self._identity_type_embs(a_identity)    #[(N1,...,Nb),D]

        num_agents, num_intervals, _ = data['agent']['recon_position'].size()   #[(N1,...,Nb),T,2]
        device = data['agent']['recon_position'].device

        # === 2. Token 特征编码 ===
        # 根据 Agent 类型查不同的 Embedding 表
        vehicle_mask = a_type == 0
        pedestrian_mask = a_type == 1
        bicycle_mask = a_type == 2
        a_token_embs = torch.zeros(num_agents, num_intervals, self.hidden_dim, device=device)
        # data['agent']['recon_token'] 包含了整个历史+未来的 Token 序列
        a_token_embs[vehicle_mask] = self.token_emb_vehicle(data['agent']['recon_token'][vehicle_mask])
        a_token_embs[pedestrian_mask] = self.token_emb_pedestrian(data['agent']['recon_token'][pedestrian_mask])
        a_token_embs[bicycle_mask] = self.token_emb_bicycle(data['agent']['recon_token'][bicycle_mask])
        # === 3. 特征融合 ===
        # a_embs 是静态的 [N, D]，扩展成 [N, T, D]
        # a_token_embs 是动态的 [N, T, D]
        # Concat 后通过 fusion_layer
        k_embs = self.fusion_layer(torch.cat([a_embs.unsqueeze(1).expand(-1, num_intervals, -1), a_token_embs], dim=-1)).reshape(-1, self.hidden_dim)   #[(N1,...,Nb)*T,D]
        # 最终 k_embs 形状变平了: [Total_Agents * T, D]
        # 这意味着 PyG 把 (Agent, Time) 视作图中的一个大节点集合

        # === 4. 构建边 (Edge Construction) - 这一步最复杂 ===
        # edge embedding
        # --- A. k2k_t (时间边) ---
        # 目标：构建同一个 Agent 在不同时刻之间的连接
        k2k_t_position = data['agent']['recon_position'].reshape(-1, 2)     #[(N1,...,Nb)*T,2]
        k2k_t_heading = data['agent']['recon_heading'].reshape(-1)          #[(N1,...,Nb)*T]
        # 生成 Mask 矩阵: [N, T, T]
        # valid_mask 表示该时刻是否有数据。这里做外积，看时刻 i 和时刻 j 是否都有效
        k2k_t_valid_mask = data['agent']['recon_valid_mask'].clone()        #[(N1,...,Nb),T]
        k2k_t_valid_mask = k2k_t_valid_mask.unsqueeze(2) & k2k_t_valid_mask.unsqueeze(1)  #[(N1,...,Nb),T,T]
        # 转换成稀疏边列表 [2, Num_Edges]
        k2k_t_edge_index = dense_to_sparse(k2k_t_valid_mask)[0]
        # 【关键点：Causal Mask (因果掩码)】
        # edge_index[0] 是 Source (过去), edge_index[1] 是 Target (现在)
        #  【核心代码】 强制切断来自未来的连接 只保留 Source <= Target 的边。模型只能看过去，不能看未来。
        # 这行代码的意思是：只有当 "过去的时间(Source) <= 当前的时间(Target)" 时，边才存在
        k2k_t_edge_index = k2k_t_edge_index[:, k2k_t_edge_index[0] <= k2k_t_edge_index[1]]
        # 窗口限制：只看过去 6 帧 (Local Attention)，减少计算量
        # k2k_t_edge_index 的 Shape 大约为 [2, N * T * window_size]。
        # 在代码中，PyG 把 “每一个 Agent 的每一个时间步” 都看作图中的一个 独立节点。节点总数 (Total Nodes)：N * T，
        # 在 PyTorch Geometric 中，图的连接关系不是用 N * N 的大矩阵（邻接矩阵）存储的（太浪费内存），而是用 COO (Coordinate) 格式 的稀疏矩阵存储的，其标准形状永远是 [2, Num_Edges]。
        # 这个形状为 [2, E] 的张量告诉 Attention 机制：“请把 第一行 指定的那些节点的特征，传递给 第二行 指定的那些节点。”，
        # 是图神经网络定义边的标准格式：[From, To]。 不管你有多少个节点、多少条边，0维度永远是 2。
        # 假设只有 3 个时间步（节点 0, 1, 2），我们希望建立如下连接（看过去）  0 连接到 0， 0 连接到 1， 1 连接到 1， 0-2， 1 连接到 2， 2 连接到 2
        # tensor([
        #   [0, 0, 1, 0, 1, 2],  # 第1行: 起点 (Source / Key) -> "过去"
        #   [0, 1, 1, 2, 2, 2]   # 第2行: 终点 (Target / Query) -> "现在"
        # ])
        k2k_t_edge_index = k2k_t_edge_index[:, k2k_t_edge_index[1] - k2k_t_edge_index[0] <= 6]
        # 对于每一个 当前时刻 (Target/Query)，计算它与其 历史时刻 (Source/Key) 之间的 相对物理关系（距离、角度、朝向差、时间差），
        # 并将这些物理特征编码成高维向量，供 Transformer 使用。
        k2k_t_edge_vector = transform_point_to_local_coordinate(k2k_t_position[k2k_t_edge_index[0]], k2k_t_position[k2k_t_edge_index[1]], k2k_t_heading[k2k_t_edge_index[1]])
        k2k_t_edge_attr_length, k2k_t_edge_attr_theta = compute_angles_lengths_2D(k2k_t_edge_vector)
        k2k_t_edge_attr_heading = wrap_angle(k2k_t_heading[k2k_t_edge_index[0]] - k2k_t_heading[k2k_t_edge_index[1]])
        k2k_t_edge_attr_interval = (k2k_t_edge_index[0] - k2k_t_edge_index[1]).float() * self.interval
        #  用了以下的相对关系
        #         k2k_t_edge_attr_input = torch.stack([
        #     k2k_t_edge_attr_length,          # 1. 距离
        #     torch.cos(k2k_t_edge_attr_theta), # 2. 方位角 Cos
        #     torch.sin(k2k_t_edge_attr_theta), # 3. 方位角 Sin
        #     torch.cos(k2k_t_edge_attr_heading), # 4. 相对朝向 Cos
        #     torch.sin(k2k_t_edge_attr_heading), # 5. 相对朝向 Sin
        #     k2k_t_edge_attr_interval          # 6. 时间差
        # ], dim=-1)
        k2k_t_edge_attr_input = torch.stack([k2k_t_edge_attr_length, torch.cos(k2k_t_edge_attr_theta), torch.sin(k2k_t_edge_attr_theta), torch.cos(k2k_t_edge_attr_heading), torch.sin(k2k_t_edge_attr_heading), k2k_t_edge_attr_interval], dim=-1)
        k2k_t_edge_attr_embs = self.k2k_t_emb_layer(input=k2k_t_edge_attr_input)

        # g2k
        # g2k: g (Graph/Polygon, 地图元素) to k (Key/Agent, 动态物体)。在这里，g 是起点 (Source)，k 是终点 (Target)。
        # 通过以下步骤实现了Agent 对地图的感知：
        # Flatten: 将所有时间步的 Agent 展开为独立节点。
        # Batching: 利用索引确保只连接同一场景的元素。
        # Pruning: 通过距离阈值（Radius）剔除无关的远方地图元素，构建稀疏图。
        # Encoding: 在 Agent 的局部坐标系下计算地图元素的相对位置，并编码为向量
        # 所有地图多边形（车道中心线片段等）的中心点坐标。
        g2k_position_g = data['polygon']['position']                                    #[(M1,...,Mb),2]
        # 所有 Agent 在每一个时间步的位置。
        g2k_position_k = data['agent']['recon_position'].reshape(-1, 2)                 #[(N1,...,Nb)*T,2]
        g2k_heading_g = data['polygon']['heading']                                      #[(M1,...,Mb)]
        g2k_heading_k = data['agent']['recon_heading'].reshape(-1)                      #[(N1,...,Nb)*T]
        # 每个 Polygon 属于哪个场景。例如 [0, 0, ..., 1, 1]。
        g2k_batch_g = data['polygon']['batch']                                          #[(M1,...,Mb)]
        # 含义: 每个 Agent-Time 节点属于哪个场景
        g2k_batch_k = data['agent']['batch'].repeat_interleave(num_intervals)           #[(N1,...,Nb)*T]
        # 构建初始邻接矩阵（全连接掩码）
        g2k_valid_mask = data['agent']['recon_valid_mask'].reshape(-1).unsqueeze(0).expand(data['polygon']['position'].size(0), -1)    #[(M1,...,Mb), (N1,...,Nb)*T]
        # drop_edge_between_samples: 隔离逻辑。
        # 输入: 上面的全连接 Mask，以及 Source 和 Target 的 batch 索引。
        # 逻辑: 遍历矩阵，如果 batch_g[i] != batch_k[j]，则将 mask[i, j] 设为 False。
        g2k_valid_mask = drop_edge_between_samples(g2k_valid_mask, batch=(g2k_batch_g, g2k_batch_k))   #[(M1,...,Mb), (N1,...,Nb)*T]
        # Shape: [2, Num_Potential_Edges]。
        g2k_edge_index = dense_to_sparse(g2k_valid_mask)[0]
        # 几何过滤 (Radius Graph):
        # 计算距离: 取出所有边的起点位置 g 和终点位置 k，算欧式距离 (p=2)。
        # 筛选: 只保留距离小于 self.polygon_radius (例如 20米) 的边。
        # 物理意义: 局部注意力 (Local Attention)。车只关心自己附近的地图，不关心 500 米外的路口。
        g2k_edge_index = g2k_edge_index[:, torch.norm(g2k_position_g[g2k_edge_index[0]] - g2k_position_k[g2k_edge_index[1]], p=2, dim=-1) < self.polygon_radius]
        # 计算相对几何特征 (Edge Attributes)
        g2k_edge_vector = transform_point_to_local_coordinate(g2k_position_g[g2k_edge_index[0]], g2k_position_k[g2k_edge_index[1]], g2k_heading_k[g2k_edge_index[1]])
        # 直角坐标转极坐标: 算出距离 (length) 和相对方位角 (theta)。
        g2k_edge_attr_length, g2k_edge_attr_theta = compute_angles_lengths_2D(g2k_edge_vector)
        g2k_edge_attr_heading_valid_mask = data['polygon']['heading_valid_mask'][g2k_edge_index[0]]
        g2k_edge_attr_heading = wrap_angle(g2k_heading_g[g2k_edge_index[0]] - g2k_heading_k[g2k_edge_index[1]])
        # 特征堆叠与编码
        # g2k_edge_attr_input = torch.stack([
        #     g2k_edge_attr_length,             # 1. 距离
        #     torch.cos(g2k_edge_attr_theta),   # 2. 方位角 Cos
        #     torch.sin(g2k_edge_attr_theta),   # 3. 方位角 Sin
        #     torch.cos(g2k_edge_attr_heading), # 4. 相对朝向 Cos
        #     torch.sin(g2k_edge_attr_heading), # 5. 相对朝向 Sin
        #     g2k_edge_attr_heading_valid_mask  # 6. 朝向是否有效
        # ], dim=-1)
        g2k_edge_attr_input = torch.stack([g2k_edge_attr_length, torch.cos(g2k_edge_attr_theta), torch.sin(g2k_edge_attr_theta), torch.cos(g2k_edge_attr_heading), torch.sin(g2k_edge_attr_heading), g2k_edge_attr_heading_valid_mask], dim=-1)
        g2k_edge_attr_embs = self.g2k_emb_layer(input=g2k_edge_attr_input)

        # k2k_a
        # 实现 Agent 之间的交互感知：
        # Transpose: 将数据按时间 $t$ 分组，确保交互发生在同一时刻。
        # Valid Mask & Batch Drop: 建立连接图，同时剔除无效车和不同场景的车。
        # Radius Cutoff: 仅保留附近的车辆，构建稀疏图。
        # Local Coordinate: 在局部坐标系下描述邻居的位置和朝向，保证几何不变性

        # 每一个时刻t，让每一辆车都能感知到它周围（Radius范围内）的其他车辆
        # 需要把相同时刻的所有车 $(Agent_1, Agent_2...)$ 放在一起处理。所以做了transpose
        k2k_a_position = data['agent']['recon_position'].transpose(0, 1).reshape(-1, 2)     #[T*(N1,...,Nb),2]
        k2k_a_heading = data['agent']['recon_heading'].transpose(0, 1).reshape(-1)          #[T*(N1,...,Nb)]
        # 构建交互掩码
        k2k_a_valid_mask = data['agent']['recon_valid_mask'].transpose(0, 1)                #[T, (N1,...,Nb)]
        k2k_a_valid_mask = k2k_a_valid_mask.unsqueeze(2) & k2k_a_valid_mask.unsqueeze(1)    #[T, (N1,...,Nb), (N1,...,Nb)]
        # 功能: 隔离不同场景。由于我们的 Batch 是把不同场景（比如场景 A 和场景 B）拼在一起的。
        k2k_a_valid_mask = drop_edge_between_samples(k2k_a_valid_mask, batch=data['agent']['batch'])    #[T, (N1,...,Nb), (N1,...,Nb)]
        # 生成稀疏边并进行距离过滤
        k2k_a_edge_index = dense_to_sparse(k2k_a_valid_mask)[0]
        k2k_a_edge_index = k2k_a_edge_index[:, torch.norm(k2k_a_position[k2k_a_edge_index[0]] - k2k_a_position[k2k_a_edge_index[1]], p=2, dim=-1) < self.agent_radius]
        k2k_a_edge_vector = transform_point_to_local_coordinate(k2k_a_position[k2k_a_edge_index[0]], k2k_a_position[k2k_a_edge_index[1]], k2k_a_heading[k2k_a_edge_index[1]])
        k2k_a_edge_attr_length, k2k_a_edge_attr_theta = compute_angles_lengths_2D(k2k_a_edge_vector)
        k2k_a_edge_attr_heading = wrap_angle(k2k_a_heading[k2k_a_edge_index[0]] - k2k_a_heading[k2k_a_edge_index[1]])
        k2k_a_edge_attr_input = torch.stack([k2k_a_edge_attr_length, torch.cos(k2k_a_edge_attr_theta), torch.sin(k2k_a_edge_attr_theta), torch.cos(k2k_a_edge_attr_heading), torch.sin(k2k_a_edge_attr_heading)], dim=-1)
        k2k_a_edge_attr_embs = self.k2k_a_emb_layer(input=k2k_a_edge_attr_input)

        # attention
        for i in range(self.num_attn_layers):
            # k2k_t
            k_embs = self.k2k_t_attn_layers[i](x=k_embs, edge_index=k2k_t_edge_index, edge_attr=k2k_t_edge_attr_embs)
            # g2k
            k_embs = self.g2k_attn_layers[i](x=[g_embs, k_embs], edge_index=g2k_edge_index, edge_attr=g2k_edge_attr_embs)
            # k2k_a
            k_embs = k_embs.reshape(-1, num_intervals, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)   #[T*(N1,...,Nb), D]
            k_embs = self.k2k_a_attn_layers[i](x=k_embs, edge_index=k2k_a_edge_index, edge_attr=k2k_a_edge_attr_embs)
            k_embs = k_embs.reshape(num_intervals, -1, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)   #[(N1,...,Nb)*T, D]
        k_embs = k_embs.reshape(-1, num_intervals, self.hidden_dim)  #[(N1,...,Nb), T, D]

        return k_embs

    def pre_inference(self, data: Batch) -> torch.Tensor:
        device = data['agent']['infer_position'].device
        self.token_dict = move_dict_to_device(self.token_dict, device)

        # agent_encoding
        a_box = data['agent']['box']                                     #[(N1,...,Nb),4]
        a_type = data['agent']['type'].long()
        a_identity = data['agent']['identity'].long()
        a_embs = self.agent_emb_layer(input=a_box) + self._agent_type_embs(a_type) + self._identity_type_embs(a_identity)    #[(N1,...,Nb),D]

        num_agents, num_intervals, _ = data['agent']['infer_position'].size()   #[(N1,...,Nb),T,2]
        vehicle_mask = a_type == 0
        pedestrian_mask = a_type == 1
        bicycle_mask = a_type == 2
        a_token_embs = torch.zeros(num_agents, num_intervals, self.hidden_dim, device=a_embs.device)
        a_token_embs[vehicle_mask] = self.token_emb_vehicle(data['agent']['infer_token'][vehicle_mask])
        a_token_embs[pedestrian_mask] = self.token_emb_pedestrian(data['agent']['infer_token'][pedestrian_mask])
        a_token_embs[bicycle_mask] = self.token_emb_bicycle(data['agent']['infer_token'][bicycle_mask])

        k_embs = self.fusion_layer(torch.cat([a_embs.unsqueeze(1).expand(-1, num_intervals, -1), a_token_embs], dim=-1))   #[(N1,...,Nb),T,D]
        k_embs_dict = {}
        k_embs_dict[0] = k_embs
        return a_embs, k_embs_dict

    def inference(self, data: Batch, g_embs: torch.Tensor, a_embs: torch.Tensor, k_embs_dict: Dict) -> torch.Tensor:
        device = data['agent']['position'].device
        num_agents, num_intervals, _ = data['agent']['infer_position'].size()   #[(N1,...,Nb),T,2]
        self.token_dict = move_dict_to_device(self.token_dict, device)

        if num_intervals == self.num_historical_intervals:
            # the first step of inference
            inference_mask = data['agent']['infer_valid_mask']              #[(N1,...,Nb),T]
        else:
            # other steps of inference
            inference_mask = torch.zeros_like(data['agent']['infer_valid_mask'], device=device, dtype=torch.bool)   #[(N1,...,Nb),T]
            inference_mask[:, -1] = data['agent']['infer_valid_mask'][:, -1]   #[(N1,...,Nb),1]

            a_type = data['agent']['type'].long()
            vehicle_mask = a_type == 0
            pedestrian_mask = a_type == 1
            bicycle_mask = a_type == 2
            a_token_embs = torch.zeros(num_agents, self.hidden_dim, device=a_embs.device)
            a_token_embs[vehicle_mask] = self.token_emb_vehicle(data['agent']['infer_token'][vehicle_mask, -1])
            a_token_embs[pedestrian_mask] = self.token_emb_pedestrian(data['agent']['infer_token'][pedestrian_mask, -1])
            a_token_embs[bicycle_mask] = self.token_emb_bicycle(data['agent']['infer_token'][bicycle_mask, -1])

            k_embs_cur = self.fusion_layer(torch.cat([a_embs, a_token_embs], dim=-1))   #[(N1,...,Nb),D]
            k_embs_dict[0] = torch.cat([k_embs_dict[0], k_embs_cur.unsqueeze(1)], dim=1)   #[(N1,...,Nb),t,D]

        # Interaction
        infer_position = data['agent']['infer_position']    #[(N1,...,Nb),t,2]
        infer_heading = data['agent']['infer_heading']      #[(N1,...,Nb),t]
        infer_valid_mask = data['agent']['infer_valid_mask']    #[(N1,...,Nb),t]

        # edge embedding
        # k2k_t
        k2k_t_position = infer_position.reshape(-1, 2)     #[(N1,...,Nb)*t,2]
        k2k_t_heading = infer_heading.reshape(-1)          #[(N1,...,Nb)*t]
        k2k_t_valid_mask = infer_valid_mask.unsqueeze(2) & inference_mask.unsqueeze(1)  #[(N1,...,Nb),t,t]
        k2k_t_edge_index = dense_to_sparse(k2k_t_valid_mask)[0]
        k2k_t_edge_index = k2k_t_edge_index[:, k2k_t_edge_index[0] <= k2k_t_edge_index[1]]
        k2k_t_edge_index = k2k_t_edge_index[:, k2k_t_edge_index[1] - k2k_t_edge_index[0] <= 6]
        k2k_t_edge_vector = transform_point_to_local_coordinate(k2k_t_position[k2k_t_edge_index[0]], k2k_t_position[k2k_t_edge_index[1]], k2k_t_heading[k2k_t_edge_index[1]])
        k2k_t_edge_attr_length, k2k_t_edge_attr_theta = compute_angles_lengths_2D(k2k_t_edge_vector)
        k2k_t_edge_attr_heading = wrap_angle(k2k_t_heading[k2k_t_edge_index[0]] - k2k_t_heading[k2k_t_edge_index[1]])
        k2k_t_edge_attr_interval = (k2k_t_edge_index[0] - k2k_t_edge_index[1]).float() * self.interval
        k2k_t_edge_attr_input = torch.stack([k2k_t_edge_attr_length, torch.cos(k2k_t_edge_attr_theta), torch.sin(k2k_t_edge_attr_theta), torch.cos(k2k_t_edge_attr_heading), torch.sin(k2k_t_edge_attr_heading), k2k_t_edge_attr_interval], dim=-1)
        k2k_t_edge_attr_embs = self.k2k_t_emb_layer(input=k2k_t_edge_attr_input)

        # g2k
        g2k_position_g = data['polygon']['position']                                    #[(M1,...,Mb),2]
        g2k_position_k = infer_position.reshape(-1, 2)                                  #[(N1,...,Nb)*t,2]
        g2k_heading_g = data['polygon']['heading']                                      #[(M1,...,Mb)]
        g2k_heading_k = infer_heading.reshape(-1)                                       #[(N1,...,Nb)*t]
        g2k_batch_g = data['polygon']['batch']                                          #[(M1,...,Mb)]
        g2k_batch_k = data['agent']['batch'].repeat_interleave(num_intervals)           #[(N1,...,Nb)*t]
        g2k_valid_mask = inference_mask.reshape(-1).unsqueeze(0).expand(data['polygon']['position'].size(0), -1)    #[(M1,...,Mb), (N1,...,Nb)*t]
        g2k_valid_mask = drop_edge_between_samples(g2k_valid_mask, batch=(g2k_batch_g, g2k_batch_k))   #[(M1,...,Mb), (N1,...,Nb)*t]
        g2k_edge_index = dense_to_sparse(g2k_valid_mask)[0]
        g2k_edge_index = g2k_edge_index[:, torch.norm(g2k_position_g[g2k_edge_index[0]] - g2k_position_k[g2k_edge_index[1]], p=2, dim=-1) < self.polygon_radius]
        g2k_edge_vector = transform_point_to_local_coordinate(g2k_position_g[g2k_edge_index[0]], g2k_position_k[g2k_edge_index[1]], g2k_heading_k[g2k_edge_index[1]])
        g2k_edge_attr_length, g2k_edge_attr_theta = compute_angles_lengths_2D(g2k_edge_vector)
        g2k_edge_attr_heading_valid_mask = data['polygon']['heading_valid_mask'][g2k_edge_index[0]]
        g2k_edge_attr_heading = wrap_angle(g2k_heading_g[g2k_edge_index[0]] - g2k_heading_k[g2k_edge_index[1]])
        g2k_edge_attr_input = torch.stack([g2k_edge_attr_length, torch.cos(g2k_edge_attr_theta), torch.sin(g2k_edge_attr_theta), torch.cos(g2k_edge_attr_heading), torch.sin(g2k_edge_attr_heading), g2k_edge_attr_heading_valid_mask], dim=-1)
        g2k_edge_attr_embs = self.g2k_emb_layer(input=g2k_edge_attr_input)

        # k2k_a
        k2k_a_position = infer_position.transpose(0, 1).reshape(-1, 2)      #[t*(N1,...,Nb),2]
        k2k_a_heading = infer_heading.transpose(0, 1).reshape(-1)           #[t*(N1,...,Nb)]
        k2k_a_valid_mask = inference_mask.transpose(0, 1)                   #[t, (N1,...,Nb)]
        k2k_a_valid_mask = k2k_a_valid_mask.unsqueeze(2) & k2k_a_valid_mask.unsqueeze(1)    #[t, (N1,...,Nb), (N1,...,Nb)]
        k2k_a_valid_mask = drop_edge_between_samples(k2k_a_valid_mask, batch=data['agent']['batch'])    #[t, (N1,...,Nb), (N1,...,Nb)]
        k2k_a_edge_index = dense_to_sparse(k2k_a_valid_mask)[0]
        k2k_a_edge_index = k2k_a_edge_index[:, torch.norm(k2k_a_position[k2k_a_edge_index[0]] - k2k_a_position[k2k_a_edge_index[1]], p=2, dim=-1) < self.agent_radius]
        k2k_a_edge_vector = transform_point_to_local_coordinate(k2k_a_position[k2k_a_edge_index[0]], k2k_a_position[k2k_a_edge_index[1]], k2k_a_heading[k2k_a_edge_index[1]])
        k2k_a_edge_attr_length, k2k_a_edge_attr_theta = compute_angles_lengths_2D(k2k_a_edge_vector)
        k2k_a_edge_attr_heading = wrap_angle(k2k_a_heading[k2k_a_edge_index[0]] - k2k_a_heading[k2k_a_edge_index[1]])
        k2k_a_edge_attr_input = torch.stack([k2k_a_edge_attr_length, torch.cos(k2k_a_edge_attr_theta), torch.sin(k2k_a_edge_attr_theta), torch.cos(k2k_a_edge_attr_heading), torch.sin(k2k_a_edge_attr_heading)], dim=-1)
        k2k_a_edge_attr_embs = self.k2k_a_emb_layer(input=k2k_a_edge_attr_input)

        # attention
        for i in range(self.num_attn_layers):
            k_embs = k_embs_dict[i].reshape(-1, self.hidden_dim)   #[(N1,...,Nb)*t,D]
            # k2k_t
            k_embs = self.k2k_t_attn_layers[i](x=k_embs, edge_index=k2k_t_edge_index, edge_attr=k2k_t_edge_attr_embs)
            # g2k
            k_embs = self.g2k_attn_layers[i](x=[g_embs, k_embs], edge_index=g2k_edge_index, edge_attr=g2k_edge_attr_embs)
            # k2k_a
            k_embs = k_embs.reshape(-1, num_intervals, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)    #[t*(N1,...,Nb), D]
            k_embs = self.k2k_a_attn_layers[i](x=k_embs, edge_index=k2k_a_edge_index, edge_attr=k2k_a_edge_attr_embs)
            k_embs = k_embs.reshape(num_intervals, -1, self.hidden_dim).transpose(0, 1)                                 #[(N1,...,Nb), t, D]
            # update k_embs_dict
            if i+1 in k_embs_dict:
                k_embs_dict[i+1] = torch.cat([k_embs_dict[i+1], k_embs[:, -1:]], dim=1)   #[(N1,...,Nb),t,D]
            else:
                k_embs_dict[i+1] = k_embs                #[(N1,...,Nb),t,D]

        return k_embs_dict, k_embs[:, -1]