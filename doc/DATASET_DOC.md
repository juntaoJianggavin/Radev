# Radev 数据集文档（以实际 train / test 文件为准）

第 1–3 节的数字均由脚本从**发布文件**直接统计，可复现：
`doc/final_stats.py` → `final_stats.json`（逐 split 分布），
`doc/iid_stats.py` → `iid_stats.json`（发布名单组成、名单↔文件对账、划分泄漏检查）。
第 4–7 节描述上游标注核验与清洗流程，其输入（出厂题库、读者投票、抽检记录）不随发布分发。

**训练集 = HF `data/iid/train.jsonl.gz`（train+val，223,286）；
测试集 = HF `data/iid/test.jsonl.gz`（56,825）。合计 280,111。**
（答案为符号版 a/b/1–5；OOD 见 `data/ood/test.jsonl.gz`，2,055。）

---

## 1. 数据划分细节 + 每 split 样本量 + 泄漏

- **来源**：IID = the source cohort 腹部 CT（`reports_final.xlsx`+`metadata.csv`+`five_years_disease_task.csv`），
  图像 `iid/<study_id>.nii.gz`；labeler=rule_v4，schema 2.0，route t2。
- **划分单位 = study（study_id）**，split 继承源数据 `Split` 列（非重新随机）。
- **已在实际文件上验证**：train_val 与 test **study 重叠=0、image 重叠=0** ⇒ **无同 study/同报告/同图像泄漏**
  （`iid_stats.json` 的 `D_leakage_checks`）。
- **⚠️ 不是 patient 级**：无 patient_id，同一病人不同 study 可能跨 split；源数据对全部 study 打
  `patient_leakage_possible=True`。**只能声称防同 study/同报告，不能声称防同病人。**
- 题面泄漏断言（state_leak=0 / state_acq_leak=0）查的是**题面是否泄答案**，另一回事，已通过。
- **名单↔文件对账**：仓库根 `question_keep.tsv`（253,558）+ `newq_keep.tsv`（26,553）= 280,111，
  与发布文件的 id 集合**逐条相同**（双向差集均为 0）；25,270 个 study 无一跨 split。

**每 split（实际文件）：**

| split | 问题数 | study 数 |
|---|---|---|
| train | 168,109 | 15,180 |
| val | 55,177 | 5,010 |
| test | 56,825 | 5,080 |
| 合计 | **280,111** | **25,270** |

---

## 2. Question type 分布

**按答案类型（实际文件，test 自带 qtype，train_val 按题面推断并在 test 上 0 误差验证）：**

| split | noul(Yes/No) | choice(MC) | score(L0–L4) | 合计 |
|---|---|---|---|---|
| train | 112,336 | 47,799 | 7,974 | 168,109 |
| val | 36,928 | 15,702 | 2,547 | 55,177 |
| test | 37,925 | 16,210 | 2,690 | 56,825 |
| 合计 | 187,189 | 79,711 | 13,211 | 280,111 |

**按题族：** finding 174,093 / organ 60,014 / **newq 26,553** / score 13,211 / triage 4,997 / side 1,243。
- finding=极性 noul；organ=器官最显著异常 MC；score=严重度；side=左右；triage=急症；
  newq=后加新题族（141 唯一题名，如 diverticulum/wall_change/extent/hernia_site/acute_chronic，含 noul+choice）。
- prog_ / acq_ 整族不保留。

---

## 3. Organ / Disease 分布

**Organ（实际文件只剩 8 个；spleen/pancreas/lymph/prostate 四个「退化 2 选项」器官整族移除）：**
liver 12,684 / lower(胸腔下部) 9,543 / gastrointestinal 8,140 / kidneys 7,842 /
musculoskeletal 6,981 / peritoneal 6,398 / vasculature 5,486 / gallbladder 2,940。

**Finding（30 病种，合计 174,093；pos 65,189 = 37.4% / neg 108,904）：**

| disease | tot | pos | neg | | disease | tot | pos | neg |
|---|---|---|---|---|---|---|---|---|
| gallstones | 15,087 | 1,985 | 13,102 | | lymphadenopathy | 4,857 | 979 | 3,878 |
| atelectasis | 12,272 | 11,721 | 551 | | ascites | 3,476 | 2,577 | 899 |
| renal_hypodensities | 11,930 | 5,631 | 6,299 | | fracture | 3,194 | 1,345 | 1,849 |
| surgically_absent_gallbladder | 11,689 | 577 | 11,112 | | submucosal_edema | 3,126 | 1,667 | 1,459 |
| bowel_obstruction | 11,298 | 564 | 10,734 | | appendicitis | 2,956 | 133 | 2,823 |
| hydronephrosis | 10,616 | 935 | 9,681 | | pancreatic_atrophy | 2,933 | 1,695 | 1,238 |
| biliary_ductal_dilation | 10,041 | 2,625 | 7,416 | | cardiomegaly | 1,869 | 792 | 1,077 |
| renal_cyst | 9,248 | 8,087 | 1,161 | | coronary_calcification | 1,776 | 1,644 | 132 |
| metastatic_disease | 8,660 | 793 | 7,867 | | hiatal_hernia | 1,690 | 1,650 | 40 |
| anasarca | 8,409 | 1,465 | 6,944 | | osteopenia | 1,627 | 1,023 | 604 |
| pleural_effusion | 8,162 | 3,810 | 4,352 | | splenomegaly | 1,601 | 876 | 725 |
| atherosclerosis | 7,657 | 7,264 | 393 | | hepatomegaly | 1,467 | 425 | 1,042 |
| free_air | 5,998 | 579 | 5,419 | | thrombosis | 869 | 707 | 162 |
| abdominal_aortic_aneurysm | 5,784 | 219 | 5,565 | | prostatomegaly | 659 | 650 | 9 |
| hepatic_steatosis | 4,899 | 2,646 | 2,253 | | aortic_valve_calcification | 243 | 125 | 118 |

（逐 split 的 organ/disease/pos 明细见 `final_stats.json`。）

---

## 4. Label verification 流程

1. **规则打标**（rule_v4）：从报告器官段抽 finding 极性 / organ 最显著异常 / score / side / triage。出厂 733,452 题。
2. **双基座 LLM 盲审**：qwen32b=Qwen3-32B、phi4=Phi-4，对去重后的器官段文本单元（tid）独立投票。
3. **第三读者仲裁**：qwen38=**Qwen3.8-27B**（不是 8B），仅对「一票 S」平票集补判。
4. **Gate V2 = 三读者 ≥2 票 Support** 才保留。organ 族吃自己的三票；triage 并入同一流程。
5. **implied negative 也过三读者**：「没提⇒没有」的隐含阴性用**中性模板**重问（避免诱导性 yes/no），
   同样由 qwen32b/phi4 + qwen38 三读者判（中性模板批次），
   走**同一个 ≥2/3 闸**，再叠加**逐绑定 ≤20% 反对闸**；回收者改标 `implied_negative_v2`。
   （审计批次里这些行 readers=None 只是汇总时没去中性模板批次取票，不是没审。）
6. `organ_backed_negative`：器官段「Normal」背书的 finding 阴性，单独打标。
7. **发布组装**：在保留集上剔除 `organ_backed_negative` finding、移除 4 个退化 organ、
   下采样 organ `no_abnormality`（保留集里占 81%，平凡基线过高），并纳入 newq ⇒ 280,111。
8. **人工抽检**：见第 6 节。

---

## 5. LLM reader consistency threshold

- **主闸 V2：3 读者 ≥2 票 Support**（两票制，非相关系数阈值）。
- **implied_negative_v2 附加闸：逐绑定反对率 ≤20%**。
- 平票由第三读者 Qwen3.8-27B 裁决。

**读者同意率 / 分歧 / 第三读者裁决（实测账）**

IID（全族，读者核验阶段）：
- 两基座读者都认规则、无需裁决：**333,202 items**。
- finding 族同意率 **96.0%**（82,836 条双判文本里 79,494 都认）；读者间一致 **97.8%，κ=0.955**。
  organ 族较难：都认 73,588/110,375=66.7%，读者间一致 86.6%，κ=0.826。
- 两者分歧（恰一票 S）→ 第三读者：**26,932 items**；第三读者**救回/保留 6,790（25.2%）、丢弃 20,142（74.8%）**。
  - finding 单族：分歧 1,854 条 → 留 1,564 / 弃 290。
  - organ 单族：分歧 13,082 条 → 留 2,941（items 3,029）/ 弃其余。

OOD（the external OOD cohort，613 条审计）：
- 两读者都认规则 **567=92.5%**；都反对 26=4.2%；分歧 **19=3.1%**；读者间一致 96.7%。
- 第三读者对 19 分歧：**留 9 / 弃 10**。

---

## 6. Human audit sample size

- **IID：400 条**（从清洗保留集 keep=1 随机抽）：
  **388 OK / 12 WEAK / 0 WRONG**（错误率 0%，WEAK 3.0%）。
  12 WEAK = 7 organ 选项集覆盖不足 + 3 证据混合/含糊 + 2 读者边界分歧；无标签错误。
  （注：抽检对象是清洗保留集；发布文件在其上再做 organ 下采样/去退化器官并加 newq。）
- **OOD：200 条**（记录在案：4 WRONG / 8 WEAK）。
- 判读标准：OK=证据支持 gold 或 gold 为最佳 MC 选项且读者一致；WEAK=边界/混合/选项覆盖；WRONG=证据与 gold 矛盾。

---

## 7. 丢弃问题比例

**清洗闸（label verification 阶段，上游）**：出厂 733,452 → keep=1 395,971 / keep=0 337,481，**丢弃率 46.0%**。

| keep=0 原因 | n |
|---|---|
| implied_boilerplate_only（仅模板套话） | 79,551 |
| not_auditable（不可审计） | 73,519 |
| implied_binding_oppose_above_threshold（绑定反对 >20%） | 53,775 |
| implied_opposed | 48,126 |
| readers_not_agree（读者不一致） | 44,742 |
| implied_no_valid_vote | 27,929 |
| implied_direction_wrong | 5,278 |
| implied_gate_v2_requires_two_of_three（不足两票） | 4,200 |
| negated_hedged_excluded | 361 |

**发布组装再过滤**：keep=1 395,971 → 发布 280,111（剔 organ_backed_negative finding 39,919、
移除 4 退化 organ、下采样 organ no_abnormality；另纳入 newq 26,553 及新增项）。
发布名单即仓库根 `question_keep.tsv` / `newq_keep.tsv`，与发布文件逐条对账一致（见第 1 节）。

---

## 8. OOD 与 IID 的分布差异

| 维度 | IID（the source cohort，实际文件） | OOD（the external OOD cohort） |
|---|---|---|
| 来源 | the source cohort 腹部 CT，报告衍生 | the external OOD cohort 外部（`the external OOD cohort/imagesTr/ood_*.nii.gz`） |
| split | train/val/test | **仅 test**（prediction-only，不进拟合/不驱动选模） |
| study 数 | 25,270 | 421 |
| 题量 | 280,111 | 2,055（冻结 test） |
| 答案类型 | noul 187,189 / choice 79,711 / score 13,211 | noul 1,195 / choice 801 / score 59 |
| finding 病种 | 30 | 24 |
| 题族 | finding 174,093 / organ 60,014 / newq 26,553 / score 13,211 / triage 4,997 / side 1,243 | finding 1,194 / organ 769 / newq 33 / score 59 |
| organ | 8 个器官（60,014 条） | 8 个选项组（769 条；合并组 lymph_spleen_prostate_pancreas 305、peritoneal 197） |
| 年龄/性别 | 有 | 常「age not available」 |

**关键差异**：
- OOD **缺 6 个 IID 病种**：atelectasis / pleural_effusion / coronary_calcification /
  aortic_valve_calcification / cardiomegaly（5 个胸腔下部）+ anasarca —— the external OOD cohort 偏腹部。
- **患病率排序不同**：IID 以常见/incidental 为主（gallstones、atelectasis、renal_hypodensities 居前）；
  OOD 富集病理（lymphadenopathy 151 / renal_cyst 123 / renal_hypodensities 109 / ascites 98 / splenomegaly 92）。
- **器官绑定**：IID 逐器官绑定；OOD 题名带 `ood_` 前缀，不在 `organ_map.tsv`（241 行全是 IID 题名）里
  ⇒ 读侧记 no_row，**全部 2,055 条 OOD 题走整图**，既无器官绑定也无器官证据。
  合并组名（lymph_spleen_prostate_pancreas / peritoneal）只是 OOD 题面的选项分组，不是器官绑定；
  adrenal 在 OOD 只以 newq 出现（`ood_newq_extent_adrenal` 1 条），不是 organ 组。
- **泄漏约束**：OOD gold 不进拟合、OOD 读出不驱动选模，仅预测。