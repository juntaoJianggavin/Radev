# organ_map 覆盖报告

绑定表：仓库根 `organ_map.tsv`（question 模板 → 器官列表），241 个题名、16 个解剖组。
分母 = **发布名单**：`question_keep.tsv` 253,558 行 + `newq_keep.tsv` 26,553 行 = 280,111
（与发布文件逐条对账一致，见 `DATASET_DOC.md` 第 1 节）。

口径：命中 = 题名有 map 行且组有器官（crop 可用）；无类目 = 组在 RADAR 无类目
（5 个空组）→ crop=None，回退整图；无行 = 题名不在 map（读侧记 no_row）。

## 逐组覆盖（发布名单全行）

| 组 | 器官数 | 发布行数 | 命中 | 无类目(整图回退) |
|---|---|---|---|---|
| Lower thorax | 7 | 41,841 | 41,841 | 0 |
| Liver and biliary tree | 2 | 42,051 | 42,051 | 0 |
| Gallbladder | 1 | 30,336 | 30,336 | 0 |
| Spleen | 1 | 2,019 | 2,019 | 0 |
| Pancreas | 1 | 3,867 | 3,867 | 0 |
| Adrenal glands | 1 | 242 | 242 | 0 |
| Kidneys and ureters | 1 | 41,245 | 41,245 | 0 |
| Gastrointestinal tract | 5 | 37,983 | 37,983 | 0 |
| Lymph nodes | 0 | 7,069 | 0 | 7,069 |
| Vasculature | 6 | 22,829 | 22,829 | 0 |
| Peritoneal cavity | 0 | 26,948 | 0 | 26,948 |
| Abdominal wall | 0 | 3,333 | 0 | 3,333 |
| Musculoskeletal | 12 | 12,871 | 12,871 | 0 |
| Bladder | 1 | 1,546 | 1,546 | 0 |
| Uterus and ovaries | 0 | 101 | 0 | 101 |
| Prostate and seminal vesicles | 0 | 832 | 0 | 832 |
| （无绑定：triage_acuity / side_musculoskeletal_osteopenia） | - | 4,998 | 0 | 0 |

**合计**：命中 236,830 / 无类目 38,283 / 无行 4,998 = 280,111；
整图回退（无类目 + 无行）43,281 = **15.45%**。

## 逐题族覆盖

| 题族 | 行数 | 命中 | 无类目 | 无行 |
|---|---|---|---|---|
| finding_ | 174,093 | 150,694 | 23,399 | 0 |
| organ_ | 60,014 | 53,616 | 6,398 | 0 |
| newq_ | 26,553 | 19,550 | 7,003 | 0 |
| score_ | 13,211 | 11,750 | 1,461 | 0 |
| triage_ | 4,997 | 0 | 0 | 4,997 |
| side_ | 1,243 | 1,220 | 22 | 1 |

`triage_acuity`（急症分级，不绑定单一器官）与 `side_musculoskeletal_osteopenia`（1 行）
不在绑定表里，读侧记 no_row 并走整图。其余题名全部有 map 行。

## 16 组 → RADAR 器官

| 组 | 器官数 | organs |
|---|---|---|
| Lower thorax | 7 | 心脏 肺 食管 肋骨 锁骨 胸椎 肺动脉 |
| Liver and biliary tree | 2 | 肝 门静脉 |
| Gallbladder | 1 | 胆囊 |
| Spleen | 1 | 脾 |
| Pancreas | 1 | 胰腺 |
| Adrenal glands | 1 | 肾上腺 |
| Kidneys and ureters | 1 | 肾 |
| Gastrointestinal tract | 5 | 食管 胃 小肠 大肠 十二指肠 |
| Lymph nodes | 0 | **（无类目→整图回退）** |
| Vasculature | 6 | 主动脉 下腔静脉 髂动脉 髂静脉 门静脉 肺动脉 |
| Peritoneal cavity | 0 | **（无类目→整图回退）** |
| Abdominal wall | 0 | **（无类目→整图回退）** |
| Musculoskeletal | 12 | 竖脊肌 臀肌 髂腰肌 股骨 肱骨 肩胛骨 骶骨 颈椎 腰椎 胸椎 髋关节 锁骨 |
| Bladder | 1 | 膀胱 |
| Uterus and ovaries | 0 | **（无类目→整图回退）** |
| Prostate and seminal vesicles | 0 | **（无类目→整图回退）** |

绑定表是四族出厂题 + 新题族题名的并集（241 个题名，其中 221 个出现在发布名单里）；
`acq_` / `prog_` 整族不保留，故不在发布名单里。