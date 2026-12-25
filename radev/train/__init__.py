"""RADAR(冻结视觉编码器) + projector + 小型 LLM 的决策原生（decision-native）训练。

分工：
    volume        体数据预处理，逐字复用上游口径（HU clip / resample / pad / 滑窗）
    radar_encoder VisionBranch 移植层 + 滑窗读出，产出每器官一个 256-d 嵌入
    vendor/       dynamic_network_architectures 整包移植（保留上游许可头）
    cache         stage 1：全库器官嵌入落盘（plan/run，编码器身份哈希断言）；
                  入口 build_features.sh（GO=1 门控），几何上界读 geometry_scan.json
    visual_frontend  冻结塔在训练进程里现算特征（三级取数：RAM LRU -> 盘上 npz -> 现算）
    slice_frontend   体数据 -> N 张切片 -> 宿主 processor 张量（原生多模态通路）
    projector     mlp2x_gelu 256 -> D_llm，36/37 个器官槽 + 器官 id 嵌入
    fusion        切片 token 与器官向量的交叉注意力融合 / 器官读切片池化
    views         证据视图（full / target_mask / distractor / blind）的外挂包装
    pack          导出记录 -> (input_ids, labels, candidate_ids)，答案模板保证合法单 token 应答
    dataset       study 级 shuffle、题级 batch 的数据集（一序列一题，避免跨题标签捷径）
    model         三段组装 + 受限 softmax 读出
    losses        题型分组的决策损失 + 证据视图校准阶段（racd）
    floor         两级地板：state-only（人口学）与 radar-cosine（编码器能力）
    metrics       逐题 balanced accuracy / AUROC / QWK / level MAE + 地板显著性判定
    loop          训练循环（bf16 + 梯度累积 + 检查点续跑 + --limit dry run）

纪律（都是踩过的坑，不是装饰）：
    1. 加载的 checkpoint 必须是 checkpoint_radar_pretrain.pth。
       用 checkpoint_radar_plus_finetuned.pth 会让 RADAR 的概率从「第三方佐证」
       退化成「在 the source cohort 上训过的拟合器」，② 级地板当场失效。
    2. --rules 无默认值。判据真值只在发布名单（仓库根 question_keep.tsv / newq_keep.tsv）
       与 doc/DATASET_DOC.md（四条极性规则、implied 逐绑定反对闸）里。代码里不抄第二份数字。
    3. 不许改上游预处理来"救"被 [-300,400] clip 饱和掉的钙化/结石信号 —— in_channels=1
       加 BatchNorm3d，改了就不是 RADAR。改为标记 + 计数。
    4. ③ 级不显著超过 ① ② 两级地板的题，拒绝报数。
"""
