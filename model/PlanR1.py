import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch_geometric.data import Batch
from torch_geometric.utils import unbatch
import math
from copy import deepcopy

from layers import TwoLayerMLP
from modules import Backbone, MapEncoder
from metrics import minJointADE, minJointFDE, TokenClsAcc, CumulativeReward
from rewards import AgentCollisionReward, ObstacleCollisionReward, ComfortReward, ProgressReward, SpeedLimitReward, OnRoadReward, TTCReward 
from visualization import visualization
from utils import sample_with_top_k_top_p, move_dict_to_device, transform_point_to_global_coordinate, wrap_angle

class PlanR1(pl.LightningModule):
    def __init__(self,
                 mode: str, # 模式：'pred' (预训练) 或 'plan' (RL微调)
                 token_dict_path: str, # Token 词表的路径 (K-means 聚类中心)
                 num_tokens: int = 1024, # 词表大小
                 interval: int = 5, # 采样间隔 (例如每5帧作为一个点)
                 hidden_dim: int = 128,
                 num_historical_steps: int = 20,
                 num_future_steps: int = 80,
                 agent_radius: float = 60,
                 polygon_radius: float = 30,
                 num_attn_layers: int = 6,
                 pred_top_k: int = 1,
                 plan_top_k: int = 1,
                 rollout_top_k: int = 50, # RL Rollout 时为了探索，通常 K 会大一点
                 num_samples: int = 4, # GRPO 的 Group Size (一组采几个样本)
                 beta: float = 0.1, # KL 散度惩罚系数
                 scaling_factor: float = 0.1, # VD-GRPO 中的缩放因子
                 num_hops: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 lr: float = 0.0003,
                 weight_decay: float = 0.0001,
                 warmup_epochs: int = 4,
                 T_max: int = 32,
                 val_visualization: bool = False,
                 comfort_reward_weight: float = 2,
                 ttc_reward_weight: float = 5,
                 speed_limit_reward_weight: float = 4,
                 progress_reward_weight: float = 2) -> None:
        super(PlanR1, self).__init__()
        self.save_hyperparameters()
        self.mode = mode
        self.token_dict = torch.load(token_dict_path)
        self.num_tokens = num_tokens
        self.interval = interval
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.num_historical_intervals = num_historical_steps // interval
        self.num_future_intervals = num_future_steps // interval
        self.agent_radius = agent_radius
        self.polygon_radius = polygon_radius
        self.num_attn_layers = num_attn_layers
        self.pred_top_k = pred_top_k
        self.plan_top_k = plan_top_k
        self.rollout_top_k = rollout_top_k
        self.num_samples = num_samples
        self.beta = beta
        self.scaling_factor = scaling_factor
        self.num_hops = num_hops
        self.num_heads = num_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.T_max = T_max

        # vis in validation
        self.val_visualization = val_visualization

        # reward weights
        self.comfort_reward_weight = comfort_reward_weight
        self.ttc_reward_weight = ttc_reward_weight
        self.speed_limit_reward_weight = speed_limit_reward_weight
        self.progress_reward_weight = progress_reward_weight

        # pred model (预测模型 / World Model)
        self.pred_backbone = Backbone(
            token_dict=self.token_dict,
            num_tokens=num_tokens,
            interval=interval,
            hidden_dim=hidden_dim,
            num_historical_steps=num_historical_steps,
            num_future_steps=num_future_steps,
            agent_radius=agent_radius,
            polygon_radius=polygon_radius,
            num_attn_layers=num_attn_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        self.pred_map_encoder = MapEncoder(
            hidden_dim=hidden_dim,
            num_hops=num_hops,
            num_heads=num_heads,
            dropout=dropout
        )
        self.pred_decoder_head = TwoLayerMLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=num_tokens)

        # plan model (规划模型 / Ego Planner)
        self.plan_backbone = Backbone(
            token_dict=self.token_dict,
            num_tokens=num_tokens,
            interval=interval,
            hidden_dim=hidden_dim,
            num_historical_steps=num_historical_steps,
            num_future_steps=num_future_steps,
            agent_radius=agent_radius,
            polygon_radius=polygon_radius,
            num_attn_layers=num_attn_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        self.plan_map_encoder = MapEncoder(
            hidden_dim=hidden_dim,
            num_hops=num_hops,
            num_heads=num_heads,
            dropout=dropout
        )
        self.plan_decoder_head = TwoLayerMLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=num_tokens)

        # metric
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.token_cls_acc = TokenClsAcc()
        self.min_joint_ade = minJointADE()
        self.min_joint_fde = minJointFDE()
        self.reward = CumulativeReward()

        # reward
        self.on_road_reward = OnRoadReward()
        self.agent_collision_reward = AgentCollisionReward()
        self.obstacle_collision_reward = ObstacleCollisionReward()

        self.speed_limit_reward = SpeedLimitReward()
        self.comfort_reward = ComfortReward()
        self.progress_reward = ProgressReward()
        self.ttc_reward = TTCReward()


    # 训练时 (Parallel Training)：输入是完整的序列 T_{0:N}。
    # 虽然没有显式的 kv_cache 变量，
    # 但 Transformer 内部通过 Causal Attention Mask（因果掩码） 实现了相同的逻辑。
    # Mask 的作用：计算 $t$ 时刻的 Attention 时，强制将 $t+1$ 之后的权重设为 $-\infty$
    # 。这意味着 $t$ 时刻“只能看到” $0$ 到 $t$ 的 Key/Value
    # 。代码对应：model/PlanR1.py 的 training_step 中直接调用 self.pred_backbone(data=...)
    # ，底层就是这种并行 Mask 机制。

    # 推理时 (Sequential Inference)：
    # 我们是一个个生成 Token 的。
    # 当我们在 $t$ 时刻生成时，
    # 需要计算 Query($t$) 与 Key($0:t$) 的点积。
    # Key($0:t-1$) 在之前的步骤里已经算过了。
    # 为了不重复计算，我们将它们存入 k_embs_dict（即 KV Cache）。
    # 等价性：这等同于训练时的 Mask 机制——训练时用 Mask 遮住未来，推理时因为还没发生所以天然没有未来。
    # 两者算出来的 Attention Score 和 Hidden States 是完全一致的。
    # 代码对应：model/PlanR1.py 的 pred_inference 中调用 backbone.inference 并传递 k_embs_dict。

    # 在 pred 阶段（预训练），训练和推理确实存在不一致
    # 训练时 (Teacher Forcing)：输入是 Ground Truth (GT)。
    # 预测 $t=3$ 时，模型看到的历史 $t=0,1,2$ 是完美的专家轨迹。
    def training_step(self, data: Batch) -> None:
        if self.mode == 'pred':
            # pred token and reward
            # --- 阶段一：预训练 (Imitation Learning) ---
            # 直接调用 backbone 的 forward 方法，而不是 inference 方法
            # data 里已经包含了完整的 Ground Truth 轨迹序列
            polygon_embs = self.pred_map_encoder(data=data) 
            feat = self.pred_backbone(data=data, g_embs=polygon_embs)
            logits = self.pred_decoder_head(feat)
            # compute loss
            # 计算分类 Loss (Teacher Forcing)
            # target 是将输入向后移一位 (roll(-1, 1))
            # 输入序列: [A, B, C]
            # 目标序列: [B, C, D]
            target = data['agent']['recon_token'].roll(-1,1)
            target_mask = data['agent']['recon_token_mask'].roll(-1,1)
            target_mask[:, -1] = False
            cls_loss = self.cls_loss(logits[target_mask], target[target_mask])
            self.log('train_cls_loss', cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1, sync_dist=True)
            return cls_loss
        
        elif self.mode == 'plan':
            # --- 阶段二：微调 (RL with GRPO) ---
            # 1. 执行 Rollout (采样多条轨迹，计算奖励和优势)
            advantages, pred_logps, plan_logps, rewards, valid_mask = self.rollout(data)

            # 2. 计算 Policy Loss (类似 PPO/GRPO 的更新公式)
            ratio = (plan_logps - plan_logps.detach()).exp() # 重要性采样比率
            # 注意：VD-GRPO 的核心在于 advantages 的计算方式 (在 rollout 里)
            policy_loss = - (ratio * advantages * valid_mask).sum() / valid_mask.sum()

            # 3. 计算 KL 散度 Loss (防止偏离预训练模型太远)
            kl_loss = torch.exp(pred_logps - plan_logps) - (pred_logps - plan_logps) - 1
            kl_loss = (kl_loss * valid_mask).sum() / valid_mask.sum()

            loss = policy_loss + self.beta * kl_loss

            self.log('train_policy_loss', policy_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1, sync_dist=True)
            self.log('train_kl_loss', kl_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1, sync_dist=True)
            self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1, sync_dist=True)
            self.log('train_reward', rewards.mean(), prog_bar=True, on_step=True, on_epoch=True, batch_size=1, sync_dist=True)

            return loss

    # 推理/验证时用
    def pred_inference(self, data: Batch):
        # 提取模型的三个核心组件
        map_encoder = self.pred_map_encoder
        backbone = self.pred_backbone
        decoder_head = self.pred_decoder_head

        # 1. 编码地图信息
        polygon_embs = map_encoder(data=data)
        # 2. 编码历史轨迹信息 (Prefill 阶段)
        # agent_embs: 历史轨迹特征
        # k_embs_dict: 这里的关键！它是 Transformer 的 KV-Cache 初始化。
        #              它存储了历史时刻的 Key/Value，避免在自回归生成时重复计算历史信息。

        # k_embs_dict 就是 KV Cache。逻辑：代码里把 Ego 和 Agent 统一放在一个 batch 维度里
        # 包含内容：它存储了所有 Agent（包含 Ego）在之前所有时刻（$t=0, 1, 2$）的特征向量（Embeddings）。
        # Query 是谁：在 $t=3$ 时，Query 是基于 $t=3$ 的状态生成的（如果是推理，
        # 是基于 $t=2$ 预测出的位置计算得到的 embedding；如果是训练，是基于 $t=3$ 的真值）。

        # k_embs_dict 是一个字典，它缓存了 每一层 Transformer Layer 的输入/输出特征。
        # Input Layer (k_embs_dict[0]): 存储了最原始的 Agent Embedding 融合了 Token Embedding 后的序列。
        # Middle Layers (k_embs_dict[i]): 第 i 层 Attention 处理完后，准备喂给第 i+1 层的特征。
        # 计算第 2 层在 $t=3$ 的输出，需要用到第 2 层在 $t=0,1,2$ 的历史特征（作为 Key/Value）来做 Self-Attention。所以每一层的历史输出都必须被缓存下来。
        agent_embs, k_embs_dict = backbone.pre_inference(data=data)

        # 循环预测未来的每一个时间步 (Interval)
        # num_future_intervals 例如是 16 (80帧 / 5帧间隔)
        for _ in range(self.num_future_intervals):
            # --- 3.1 Transformer 推理 ---
            # data: 包含当前所有 Agent 的状态
            # k_embs_dict: 传入上一步的 KV-Cache，并返回更新后的 Cache
            # k_embs_step: 当前这一步生成的隐藏层特征 (Hidden States)
            k_embs_dict, k_embs_step = backbone.inference(data=data, g_embs=polygon_embs, a_embs=agent_embs, k_embs_dict=k_embs_dict)
            # --- 3.2 解码 Logits ---
            # 将特征映射到 1024 维的 Token 空间
            # logits_step shape: [Batch_Agents, Num_Tokens]
            logits_step = decoder_head(k_embs_step)
            # --- 3.3 动作采样 (Sampling) ---
            # 使用 Top-K / Top-P 采样策略选择具体的 Motion Token
            # self.pred_top_k 通常设为 1 (Greedy Search) 或小数值 (增加多样性)
            # action_step: 选出的 Token ID，代表了具体的位移和航向变化
            action_step = sample_with_top_k_top_p(logits_step.unsqueeze(1), top_k=self.pred_top_k).squeeze(1).squeeze(1)
            
            # --- 3.4 状态转移 (State Transition) ---
            # 这是一个物理层面的操作。
            # 它将抽象的 Token ID 转换回物理坐标 (x, y, heading)，
            # 并将其 append 到 data 字典中。
            # 这样，下一次循环时，模型就能“看到”自己刚刚走的那一步。

            # 确保了模型是在闭环（Closed-loop）中运行的
            # 模型基于自己预测出的位置进行下一步预测。
            # transition 只负责更新“地图上的位置”。它不碰神经网络的内部参数或缓存
            data = self.transition(data, action_step)
        
        # 提取预测出的未来部分 (切片去掉历史部分)
        position = data['agent']['infer_position'][:, self.num_historical_intervals:]
        heading = data['agent']['infer_heading'][:, self.num_historical_intervals:]
        valid_mask = data['agent']['infer_valid_mask'][:, self.num_historical_intervals:]

        return data, position, heading, valid_mask

    # 推理/验证时用
    def plan_inference(self, data: Batch):
        # data['agent']['ptr'] 是 PyTorch Geometric 中用于标识不同 Batch 的指针
        # [:-1] 的操作是为了提取每个场景中 Ego 车的索引
        ego_index = data['agent']['ptr'][:-1]

        # --- 模型 A: World Model (冻结的) ---
        # 负责“想象”环境，预测地图和其他车的特征
        pred_polygon_embs = self.pred_map_encoder(data=data)
        pred_agent_embs, pred_k_embs_dict = self.pred_backbone.pre_inference(data=data)

        # --- 模型 B: Ego Planner (可训练的) ---
        # 负责“规划”自车，提取自车视角的特征
        plan_polygon_embs = self.plan_map_encoder(data=data)
        plan_agent_embs, plan_k_embs_dict = self.plan_backbone.pre_inference(data=data)


        # Transformer 的工作流
        # 时刻 $t$ (Generation Step)输入 (Input): 
        #   我是基于 $t$ 时刻的状态（Embeding $E_{in, t}$）进入网络的。
        #   处理: 经过 6 层 Transformer。
        #   输出 (Output): 最后一层的输出 $H_t$ 经过 MLP 解码头，输出了 Logits。
        #   采样: 根据 Logits，我们采样得到了一个离散的 Token ID (Action $A_t$)。
        # 
        #  时刻 $t+1$ (Next Step) 
        #   KV Cache 的定义是：“过去所有时刻的 Input Feature”
        #  （对于 Layer 0 来说）。如果直接 Cat 上一步的输出 ($H_t$)？
        #   $H_t$ 是一个“预测意图”的向量，它包含的信息是“我认为概率分布是怎样的”。它还没有坍缩成一个具体的动作。
        #   我们实际需要的 Input ($E_{in, t+1}$)：我们需要告诉网络：“刚才实际上发生了什么（Fact）”。
        #   因为我们采样了 Token $A_t$，这是一个确定的事实。
        #   所以，我们需要把 Token $A_t$ 查表（token_emb_vehicle）变回 Embedding，再融合静态特征，变成 $E_{in, t+1}$。

        for _ in range(self.num_future_intervals):
            # --- 3.1 并行推理 ---
            # World Model 推理：计算当前时刻环境应该怎么演变
            pred_k_embs_dict, pred_k_embs_step = self.pred_backbone.inference(data=data, g_embs=pred_polygon_embs, a_embs=pred_agent_embs, k_embs_dict=pred_k_embs_dict)
            # Ego Planner 推理：计算 Planner 认为应该怎么走
            plan_k_embs_dict, plan_k_embs_step = self.plan_backbone.inference(data=data, g_embs=plan_polygon_embs, a_embs=plan_agent_embs, k_embs_dict=plan_k_embs_dict)

            # --- 3.2 解码 Logits ---
            pred_logits_step = self.pred_decoder_head(pred_k_embs_step)
            plan_logits_step = self.plan_decoder_head(plan_k_embs_step)
            # --- 3.3 动作采样与混合 (Action Mixing) ---
            # 1. World Model 为所有车（包括 Ego）生成一个动作建议
            action_step = sample_with_top_k_top_p(pred_logits_step.unsqueeze(1), top_k=self.pred_top_k).squeeze(1).squeeze(1)
            ego_action_step = sample_with_top_k_top_p(plan_logits_step[ego_index].unsqueeze(1), top_k=self.plan_top_k).squeeze(1).squeeze(1)
            # 把 action_step 中属于 Ego 的部分，强制替换为 Planner 的决策
            # 其他 Agent 的动作保持不变（由 World Model 决定）
            action_step[ego_index] = ego_action_step

            # --- 3.4 物理状态更新 ---
            # 使用混合后的 action_step 更新整个世界的状态
            # 这样，下一步 World Model 推理时，看到的将是 Ego 采取了新动作后的世界
            data = self.transition(data, action_step)

        position = data['agent']['infer_position'][:, self.num_historical_intervals:]
        heading = data['agent']['infer_heading'][:, self.num_historical_intervals:]
        valid_mask = data['agent']['infer_valid_mask'][:, self.num_historical_intervals:]

        return data, position, heading, valid_mask

    def validation_step(self, data: Batch, batch_idx: int) -> None:
        # pred 模式：看预测得准不准（分类准确率 + 轨迹误差）。
        # plan 模式：看规划得好不好（奖励分高不高 + 轨迹误差）。
        if self.mode == 'pred':
            # 在 pred 模式下，代码计算了两次。
            # 一次是 logits = self.pred_decoder_head(feat)：这是为了算 Loss。这时候用的是 Teacher Forcing（输入全是 GT），速度快，并行计算。
            # 一次是 self.pred_inference(data)：这是为了算 ADE/FDE。这时候必须用 Autoregressive（自己预测下一步作为输入）。
            # 因为如果用 Teacher Forcing 的结果算轨迹误差，那是“作弊”。模型在实际部署时是拿不到 GT 的，必须看它自回归生成的效果。

            # pred token and reward
            # 1. 前向传播 (Teacher Forcing)
            # 这一步和 training_step 里的逻辑完全一样，为了算 Loss
            polygon_embs = self.pred_map_encoder(data=data) 
            feat = self.pred_backbone(data=data, g_embs=polygon_embs)
            logits = self.pred_decoder_head(feat)
            # compute loss
            # 2. 准备标签 (Next-Token Prediction)
            # data['agent']['recon_token'] 是 Ground Truth (GT) Token 序列
            # .roll(-1, 1) 的意思是把序列往左移一位。
            # 比如 GT 是 [A, B, C, D]，输入是 [A, B, C]，目标就是 [B, C, D]
            target = data['agent']['recon_token'].roll(-1,1)
            target_mask = data['agent']['recon_token_mask'].roll(-1,1)
            target_mask[:, -1] = 0
            cls_loss = self.cls_loss(logits[target_mask], target[target_mask])
            # 3. 计算分类 Loss 和 Accuracy
            # 这是衡量模型“模仿能力”的核心指标
            self.log('val_token_cls_acc', self.token_cls_acc(logits[target_mask], target[target_mask]), prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
            self.log('val_cls_loss', cls_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
            # inference
            # 4. 自回归推理 (Autoregressive Inference)
            # 注意！为了算 ADE/FDE，我们不能用上面的 logits（那是 Teacher Forcing 的结果）。
            # 我们必须调用 pred_inference，让模型自己一步步“走”出来，看它累积误差后的轨迹长啥样。
            _, position, heading, valid_mask = self.pred_inference(data)

        elif self.mode == 'plan':
            # inference
            # 1. 闭环规划推理
            # 直接调用 plan_inference (双模型交互)。
            # 让 Ego Planner 自己决定怎么走，World Model 决定其他车怎么走。
            data, position, heading, valid_mask = self.plan_inference(data)
            # compute rewards
            # 2. 计算奖励 (Reward)
            # 这里不算 CrossEntropy Loss 了，因为没有 GT。
            # 我们关心的是：撞没撞？舒服不舒服？
            rewards, _, _ = self.reward_fn(data)
            self.reward.update(rewards)
            self.log('val_reward', self.reward, prog_bar=True, on_step=False, on_epoch=True)

        agent_batch = data['agent']['batch']
        agent_pred_traj = unbatch(position.unsqueeze(1), agent_batch)
        agent_target_traj = unbatch(data['agent']['position'][:, self.num_historical_steps+self.interval::self.interval], agent_batch)
        agent_mask = unbatch(data['agent']['visible_mask'][:, self.num_historical_steps+self.interval::self.interval] & valid_mask, agent_batch)

        self.min_joint_ade.update(agent_pred_traj, agent_target_traj, agent_mask)
        self.min_joint_fde.update(agent_pred_traj, agent_target_traj, agent_mask)
        self.log('val_min_joint_ade', self.min_joint_ade, prog_bar=True, on_step=False, on_epoch=True)
        self.log('val_min_joint_fde', self.min_joint_fde, prog_bar=True, on_step=False, on_epoch=True)

        if self.val_visualization:
            visualization(data, position, heading)

    def freeze_pred_model(self):
        # eval mode
        self.pred_map_encoder.eval()
        self.pred_backbone.eval()
        self.pred_decoder_head.eval()
        # freeze
        for p in self.pred_map_encoder.parameters():
            p.requires_grad = False
        for p in self.pred_backbone.parameters():
            p.requires_grad = False
        for p in self.pred_decoder_head.parameters():
            p.requires_grad = False

    def on_train_start(self):
        if self.mode == 'plan':
            self.plan_map_encoder.load_state_dict(self.pred_map_encoder.state_dict())
            self.plan_backbone.load_state_dict(self.pred_backbone.state_dict())
            self.plan_decoder_head.load_state_dict(self.pred_decoder_head.state_dict())
            self.freeze_pred_model()

    def transition(self, data, action):
        next_data = data.clone()

        next_data['agent']['infer_token'] = torch.cat([next_data['agent']['infer_token'], action.unsqueeze(1)], dim=1)
        next_data['agent']['infer_token_mask'] = torch.cat([next_data['agent']['infer_token_mask'], next_data['agent']['infer_token_mask'][:, -1:]], dim=1)

        a_type = data['agent']['type']
        vehicle_mask = a_type == 0
        pedestrian_mask = a_type == 1
        bicycle_mask = a_type == 2

        token = torch.zeros(action.size(0), 3, device=action.device)
        self.token_dict = move_dict_to_device(self.token_dict, action.device)
        token[vehicle_mask] = self.token_dict['Vehicle'][action[vehicle_mask]]
        token[pedestrian_mask] = self.token_dict['Pedestrian'][action[pedestrian_mask]]
        token[bicycle_mask] = self.token_dict['Bicycle'][action[bicycle_mask]]
        token_position = transform_point_to_global_coordinate(token[:, :2], next_data['agent']['infer_position'][:, -1], next_data['agent']['infer_heading'][:, -1])
        token_heading = wrap_angle(token[:, 2] + next_data['agent']['infer_heading'][:, -1])

        next_data['agent']['infer_position'] = torch.cat([next_data['agent']['infer_position'], token_position.unsqueeze(1)], dim=1)
        next_data['agent']['infer_heading'] = torch.cat([next_data['agent']['infer_heading'], token_heading.unsqueeze(1)], dim=1)
        next_data['agent']['infer_valid_mask'] = torch.cat([next_data['agent']['infer_valid_mask'], next_data['agent']['infer_valid_mask'][:, -1:]], dim=1)

        return next_data
        
    def rollout(self, data):
        # copy data
        data_list = data.to_data_list()
        data_list_copy = deepcopy(data_list)
        for _ in range(self.num_samples - 1):
            data_list += data_list_copy
        data = Batch.from_data_list(data_list)
        ego_index = data['agent']['ptr'][:-1]

        # initialize
        pred_polygon_embs = self.pred_map_encoder(data=data)
        pred_agent_embs, pred_k_embs_dict = self.pred_backbone.pre_inference(data=data)
        plan_polygon_embs = self.plan_map_encoder(data=data)
        plan_agent_embs, plan_k_embs_dict = self.plan_backbone.pre_inference(data=data)

        # inference
        for step in range(self.num_future_intervals):
            pred_k_embs_dict, pred_k_embs_step = self.pred_backbone.inference(data=data, g_embs=pred_polygon_embs, a_embs=pred_agent_embs, k_embs_dict=pred_k_embs_dict)
            plan_k_embs_dict, plan_k_embs_step = self.plan_backbone.inference(data=data, g_embs=plan_polygon_embs, a_embs=plan_agent_embs, k_embs_dict=plan_k_embs_dict)
            
            pred_logits_step = self.pred_decoder_head(pred_k_embs_step)
            plan_logits_step = self.plan_decoder_head(plan_k_embs_step)

            action_step = sample_with_top_k_top_p(pred_logits_step.unsqueeze(1), top_k=1).squeeze(1).squeeze(1)
            ego_action_step = sample_with_top_k_top_p(plan_logits_step[ego_index].unsqueeze(1), top_k=self.rollout_top_k).squeeze(1).squeeze(1)
            
            pred_dist_step = Categorical(logits=pred_logits_step[ego_index])
            plan_dist_step = Categorical(logits=plan_logits_step[ego_index])
            if step == 0:
                pred_logps = pred_dist_step.log_prob(ego_action_step).unsqueeze(1)
                plan_logps = plan_dist_step.log_prob(ego_action_step).unsqueeze(1)
            else:
                pred_logps = torch.cat([pred_logps, pred_dist_step.log_prob(ego_action_step).unsqueeze(1)], dim=1)
                plan_logps = torch.cat([plan_logps, plan_dist_step.log_prob(ego_action_step).unsqueeze(1)], dim=1)

            action_step[ego_index] = ego_action_step
            data = self.transition(data, action_step)

        rewards, _, valid_mask = self.reward_fn(data)
        advantages = self.compute_ae_process_supervision(rewards, valid_mask)

        return advantages, pred_logps, plan_logps, rewards, valid_mask
    
    def compute_ae_outcome_supervision(self, rewards):
        # group computation
        rewards_reshape = rewards.view(self.num_samples, -1)
        rewards_mean = rewards_reshape.mean(dim=0)
        rewards_std = rewards_reshape.std(dim=0)

        advantages = (rewards_reshape - rewards_mean) / (rewards_std + 1e-4)
        advantages = advantages.view(-1).unsqueeze(-1).expand(-1, self.num_future_intervals)

        return advantages
    
    def compute_ae_process_supervision(self, rewards, valid_mask):
        B, T = rewards.shape

        rewards_reshape = rewards.view(self.num_samples, -1, T).transpose(0, 1)
        valid_mask_reshape = valid_mask.view(self.num_samples, -1, T).transpose(0, 1)
        rewards_reshape = rewards_reshape * valid_mask_reshape.float()

        rewards_mean = rewards_reshape.sum(dim=[1, 2]) / valid_mask_reshape.sum(dim=[1, 2])

        # normalization
        # rewards_std = (rewards_reshape ** 2).sum(dim=[1, 2]) / valid_mask_reshape.sum(dim=[1, 2]) - rewards_mean ** 2
        # rewards_std = torch.sqrt(rewards_std.clamp(min=1e-4))
        # rewards_norm = (rewards_reshape - rewards_mean.view(-1, 1, 1)) / (rewards_std.view(-1, 1, 1) + 1e-4)

        # centering + scaling
        rewards_norm = (rewards_reshape - rewards_mean.view(-1, 1, 1)) / self.scaling_factor

        rewards_norm = rewards_norm.transpose(0, 1).reshape(B, T)

        rewards_norm[~valid_mask] = 0.0
        advantages = torch.zeros_like(rewards_norm)
        for step in reversed(range(T)):
            if step == T - 1:
                advantages[:, step] = rewards_norm[:, step]
            else:
                advantages[:, step] = rewards_norm[:, step] + advantages[:, step + 1] * valid_mask[:, step + 1].float()

        return advantages

    def reward_fn(self, data):
        # progress reward
        agent_collision_done, agent_collision_reward = self.agent_collision_reward(data)
        obstacle_collision_done, obstacle_collision_reward = self.obstacle_collision_reward(data)
        on_road_done, on_road_reward = self.on_road_reward(data)
        done = agent_collision_done | obstacle_collision_done | on_road_done

        valid_mask = (~done).float().cumprod(dim=1).bool()
        valid_mask = torch.cat([torch.ones(done.size(0), 1, device=done.device, dtype=torch.bool), valid_mask[:, :-1]], dim=1)

        comfort_reward = self.comfort_reward(data)
        ttc_reward = self.ttc_reward(data)

        # outcome reward
        progress_reward = self.progress_reward(data)
        speed_limit_reward = self.speed_limit_reward(data)
        progress_reward = progress_reward.unsqueeze(1).expand(-1, self.num_future_intervals) 
        speed_limit_reward = speed_limit_reward.unsqueeze(1).expand(-1, self.num_future_intervals)

        reward = on_road_reward * obstacle_collision_reward * agent_collision_reward * (
                 self.comfort_reward_weight * comfort_reward + 
                 self.ttc_reward_weight * ttc_reward + 
                 self.speed_limit_reward_weight * speed_limit_reward + 
                 self.progress_reward_weight * progress_reward) / (self.comfort_reward_weight + self.ttc_reward_weight + self.speed_limit_reward_weight + self.progress_reward_weight)

        return reward, done, valid_mask
    
    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM,
                                    nn.LSTMCell, nn.GRU, nn.GRUCell)
        blacklist_weight_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
                if 'bias' in param_name:
                    no_decay.add(full_param_name)
                elif 'weight' in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ('weight' in param_name or 'bias' in param_name):
                    no_decay.add(full_param_name)
        param_dict = {param_name: param for param_name, param in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
             "weight_decay": self.weight_decay},
            {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.lr, weight_decay=self.weight_decay)
        
        warmup_epochs = self.warmup_epochs
        T_max = self.T_max

        def warmup_cosine_annealing_schedule(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs + 1) / (T_max - warmup_epochs + 1)))

        scheduler = {
            'scheduler': torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_annealing_schedule),
            'interval': 'epoch',
            'frequency': 1
        }

        return [optimizer], [scheduler]
