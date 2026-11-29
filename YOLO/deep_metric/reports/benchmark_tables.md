## 合成极端压测集 (强透视 + 3★ 换星 + 绿拇指 + 横幅遮挡)

| 模型 | Top-1 | Top-5 | 平均 Margin | 样本 |
|---|---|---|---|---|
| ArcFace(新) | 99.91% | 100.00% | 0.9992 | 1074 |
| DINOv2(旧) | 30.82% | 54.38% | 0.0315 | 1074 |
| MobileNetV3(旧) | 53.54% | 71.42% | 0.0714 | 1074 |

### 易混组最小 Margin (同一候选切片)

| 易混组 | 模型 | Top-1 | 最小 Margin | 平均 Margin |
|---|---|---|---|---|
| 同色系二次元 (zgnqg/kldl/bl/zgn/syq/fj) (36 样本) | ArcFace(新) | 100.00% | 0.8499 | 0.9958 |
| 同色系二次元 (zgnqg/kldl/bl/zgn/syq/fj) (36 样本) | DINOv2(旧) | 11.11% | 0.0035 | 0.0226 |
| 同色系二次元 (zgnqg/kldl/bl/zgn/syq/fj) (36 样本) | MobileNetV3(旧) | 52.78% | 0.0022 | 0.0677 |
| 景元系 (jy/shen/jq) (18 样本) | ArcFace(新) | 100.00% | 1.0000 | 1.0000 |
| 景元系 (jy/shen/jq) (18 样本) | DINOv2(旧) | 16.67% | 0.0018 | 0.0213 |
| 景元系 (jy/shen/jq) (18 样本) | MobileNetV3(旧) | 77.78% | 0.0022 | 0.0623 |
| 丹恒/瓦尔特系 (wet/dh/dhyy) (12 样本) | ArcFace(新) | 100.00% | 1.0000 | 1.0000 |
| 丹恒/瓦尔特系 (wet/dh/dhyy) (12 样本) | DINOv2(旧) | 33.33% | 0.0025 | 0.0243 |
| 丹恒/瓦尔特系 (wet/dh/dhyy) (12 样本) | MobileNetV3(旧) | 50.00% | 0.0015 | 0.0384 |

## 真实截图槽位推理 (shot_0020_135952.png)

**shot_0020_135952.png** — 23 槽位, YOLO 3876.3ms, 推理耗时 {'ArcFace(新)': 43.9, 'DINOv2(旧)': 1042.6, 'MobileNetV3(旧)': 51.9}

> ArcFace 给出的是校准闭集概率(softmax); 旧度量模型给出的是余弦相似度(与运行时 matcher 语义一致)。

| 槽位 | 尺寸 | ArcFace Top-1 (p1/p2) | 旧 DINOv2 Top-1 (sim1/sim2) | 旧 MobileNetV3 Top-1 (sim1/sim2) |
|---|---|---|---|---|
| slot_bench | 155x185 | empty (1.000/0.000) | empty (0.962/0.358) | empty (0.986/0.359) |
| slot_bench | 157x186 | empty (1.000/0.000) | empty (0.964/0.353) | empty (0.988/0.365) |
| slot_bench | 156x183 | empty (1.000/0.000) | empty (0.940/0.345) | empty (0.986/0.357) |
| slot_bench | 146x175 | gnf (1.000/0.000) | gnf (0.923/0.878) | gnf (0.958/0.692) |
| slot_bench | 154x178 | empty (1.000/0.000) | empty (0.917/0.361) | empty (0.976/0.367) |
| slot_bench | 142x172 | tp (1.000/0.000) | tp (0.931/0.903) | tp (0.991/0.663) |
| slot_bench | 139x170 | kldl (1.000/0.000) | kldl (0.905/0.904) | kldl (0.988/0.687) |
| slot_bench | 144x172 | gnf (1.000/0.000) | gnf (0.934/0.876) | gnf (0.951/0.690) |
| slot_bench | 142x168 | ls (1.000/0.000) | ls (0.935/0.889) | ls (0.986/0.671) |
| slot_front | 167x167 | df (1.000/0.000) | df (0.929/0.914) | df (0.987/0.663) |
| slot_front | 167x169 | kldl (1.000/0.000) | kldl (0.946/0.885) | kldl (0.991/0.687) |
| slot_front | 177x184 | empty (1.000/0.000) | empty (0.854/0.391) | empty (0.989/0.334) |
| slot_front | 173x179 | empty (1.000/0.000) | empty (0.920/0.410) | empty (0.996/0.350) |
| slot_front | 172x179 | empty (1.000/0.000) | empty (0.952/0.448) | empty (0.933/0.387) |
| slot_front | 164x169 | syq (1.000/0.000) | kldl (0.896/0.895) | syq (0.989/0.672) |
| slot_front | 173x176 | empty (1.000/0.000) | empty (0.931/0.422) | empty (0.996/0.344) |
| slot_front | 171x176 | empty (1.000/0.000) | empty (0.940/0.436) | empty (0.956/0.362) |
| slot_item | 100x100 | czbs (1.000/0.000) | czbs (0.925/0.729) | czbs (0.961/0.632) |
| slot_item | 95x96 | smzh (1.000/0.000) | smzh (0.876/0.486) | smzh (0.978/0.471) |
| slot_item | 52x130 | empty (1.000/0.000) | pjxp (0.481/0.470) | empty (0.623/0.566) |
| slot_item | 96x96 | lcxzj (1.000/0.000) | lcxzj (0.780/0.598) | lcxzj (0.944/0.497) |
| slot_item | 101x98 | hpsq (1.000/0.000) | hpsq (0.962/0.510) | hpsq (0.971/0.379) |
| slot_partner | 122x127 | ppl (1.000/0.000) | ztg (0.849/0.805) | ppl (0.962/0.590) |

**shot_0021_135955.png** — 32 槽位, YOLO 374.9ms, 推理耗时 {'ArcFace(新)': 93.3, 'DINOv2(旧)': 1398.3, 'MobileNetV3(旧)': 83.7}

> ArcFace 给出的是校准闭集概率(softmax); 旧度量模型给出的是余弦相似度(与运行时 matcher 语义一致)。

| 槽位 | 尺寸 | ArcFace Top-1 (p1/p2) | 旧 DINOv2 Top-1 (sim1/sim2) | 旧 MobileNetV3 Top-1 (sim1/sim2) |
|---|---|---|---|---|
| slot_bench | 153x182 | empty (1.000/0.000) | empty (0.942/0.347) | empty (0.982/0.354) |
| slot_bench | 152x177 | empty (1.000/0.000) | empty (0.937/0.354) | empty (0.974/0.363) |
| slot_bench | 143x170 | gnf (1.000/0.000) | gnf (0.914/0.874) | gnf (0.955/0.676) |
| slot_bench | 138x166 | tp (1.000/0.000) | tp (0.934/0.899) | tp (0.990/0.669) |
| slot_bench | 149x172 | empty (1.000/0.000) | empty (0.918/0.331) | empty (0.957/0.368) |
| slot_bench | 150x174 | empty (1.000/0.000) | empty (0.930/0.344) | empty (0.961/0.369) |
| slot_bench | 137x164 | kldl (1.000/0.000) | kldl (0.907/0.903) | kldl (0.987/0.697) |
| slot_bench | 141x167 | gnf (1.000/0.000) | gnf (0.925/0.881) | gnf (0.956/0.678) |
| slot_bench | 139x165 | ls (1.000/0.000) | ls (0.920/0.879) | ls (0.987/0.667) |
| slot_front | 145x149 | tp (1.000/0.000) | tp (0.900/0.883) | tp (0.942/0.686) |
| slot_front | 144x146 | kldl (1.000/0.000) | kldl (0.933/0.892) | kldl (0.970/0.701) |
| slot_front | 143x143 | df (1.000/0.000) | df (0.923/0.922) | df (0.985/0.660) |
| slot_front | 143x145 | ls (1.000/0.000) | ls (0.957/0.876) | ls (0.993/0.672) |
| slot_front | 145x146 | empty (1.000/0.000) | empty (0.904/0.386) | empty (0.992/0.338) |
| slot_front | 135x140 | syq (1.000/0.000) | syq (0.928/0.902) | syq (0.989/0.678) |
| slot_front | 139x136 | empty (1.000/0.000) | empty (0.908/0.451) | empty (0.996/0.347) |
| slot_front | 139x135 | empty (1.000/0.000) | empty (0.962/0.407) | empty (0.997/0.350) |
| slot_front | 139x134 | empty (1.000/0.000) | empty (0.951/0.388) | empty (0.990/0.378) |
| slot_front | 141x133 | empty (1.000/0.000) | empty (0.903/0.446) | empty (0.993/0.359) |
| slot_item | 106x103 | czbs (1.000/0.000) | czbs (0.930/0.735) | czbs (0.967/0.626) |
| slot_item | 99x97 | smzh (1.000/0.000) | smzh (0.930/0.518) | smzh (0.990/0.464) |
| slot_item | 99x98 | lcxzj (1.000/0.000) | lcxzj (0.941/0.607) | lcxzj (0.986/0.513) |
| slot_item | 99x96 | hpsq (1.000/0.000) | hpsq (0.942/0.567) | hpsq (0.978/0.406) |
| slot_item | 49x46 | hlfbc (1.000/0.000) | hlfbc (0.718/0.614) | hlfbc (0.671/0.601) |
| slot_item | 49x43 | slzq (1.000/0.000) | slzq (0.724/0.655) | slzq (0.911/0.603) |
| slot_item | 45x41 | xyx (1.000/0.000) | xyx (0.771/0.669) | xyx (0.921/0.558) |
| slot_item | 45x42 | xyx (1.000/0.000) | xyx (0.770/0.648) | xyx (0.903/0.552) |
| slot_partner | 121x130 | ppl (1.000/0.000) | ztg (0.853/0.792) | ppl (0.975/0.629) |
| slot_shop | 311x341 | ly (1.000/0.000) | ly (0.949/0.885) | ly (0.902/0.712) |
| slot_shop | 312x341 | fy (1.000/0.000) | fy (0.938/0.813) | fy (0.939/0.735) |
| slot_shop | 308x341 | jy (1.000/0.000) | jy (0.950/0.859) | jy (0.953/0.676) |
| slot_shop | 311x340 | wet (1.000/0.000) | wet (0.926/0.859) | wet (0.926/0.669) |

## 延迟 (batch=10 / batch=1)

| 模型 | 输入 | CPU b10 | CPU b1 | GPU |
|---|---|---|---|---|
| ArcFace(新) | 192 | 13.35ms | 2.36ms | - |
| DINOv2(旧) | 224 | 385.87ms | 45.4ms | - |
| MobileNetV3(旧) | 128 | 3.52ms | 1.2ms | - |

PyTorch CUDA 实测 (ArcFace): fp32 b10=7.42ms / b1=7.25ms, fp16 b10=8.93ms / b1=9.04ms

> onnxruntime 的 CUDAExecutionProvider 加载失败(本机 onnxruntime 1.30 需要 CUDA 13 + cuDNN 9.7, 而 torch 环境为 CUDA 12.4), 已回退 CPU EP; GPU 延迟改用 PyTorch CUDA 实测作为参照。
