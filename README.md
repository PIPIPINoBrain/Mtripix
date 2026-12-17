# MTRANS 标注格式转换工具 — 使用说明 (README)

> 西安燧仓科技有限公司 · 三重像素部门  
> 作者：@PIPIPINoBrain · 联系：PIPIPINoBrain@163.com

`MTRANS` 是一个面向目标检测 / 旋转框检测 / 语义分割的标注格式互转工具，支持
**Pascal VOC (XML)**、**YOLO (TXT)**、**DOTA OBB (TXT)**、**LabelMe JSON**、
**语义分割 Mask (PNG)** 之间的转换，并提供标签统计与数据集均值方差计算。

---

## 1. 环境依赖

| 依赖                    | 说明               |
| ----------------------- | ------------------ |
| Python                  | ≥ 3.7              |
| `numpy`                 | 数值计算           |
| `opencv-python` (`cv2`) | 图像读写           |
| `Pillow` (`PIL`)        | Mask 读写与绘制    |
| `imgviz`                | 语义分割调色板     |
| `lxml`                  | VOC XML 解析与生成 |

安装：

```bash
pip install numpy opencv-python Pillow imgviz lxml
```

## 2. 快速开始

把 `Mutils.py` 放到你的工程目录下。

python

```
from Mutils import Mtrans          # 模块底部已提供单例 Mtrans = MTRANS()

# ① 先建立统一的标签字典: {标签名: 类别id}
namedict = Mtrans.labels2dict(
    labels=['person', 'car', 'bicycle'],
    idxs=['0', '1', '2']
)
# => {'person': '0', 'car': '1', 'bicycle': '2'}

# ② 按需调用各转换方法
Mtrans.voc2yolo('data/xml/001.xml', 'data/labels/001.txt', namedict)
```



> ⚠️ **重要约定**：所有涉及 `namedict` 的方法（`voc2yolo` / `json2yolo` /
> `voc2yoloobb` / `yolo2voc` / `json2mask_sem`）**统一使用 `{标签名: 类别id}` 方向**。
> `yolo2voc` 内部会自动反转，调用方无需关心。

------

## 3. 功能示例

### 3.1 生成标签字典 `labels2dict`

python

```
namedict = Mtrans.labels2dict(
    labels=['cat', 'dog'],   # list/tuple, 元素必须为 str, 不可重复
    idxs=['0', '1']          # list/tuple, 元素必须为数字字符串, 不可重复
)
```



校验项：`labels` 与 `idxs` 长度一致、各自无重复、元素类型正确。

------

### 3.2 标签统计 `labelsCheck`

统计目录下所有标签的出现次数，返回 `{类别: 次数}`。

python

```
# Pascal VOC XML
count = Mtrans.labelsCheck('data/xml', format='voc')

# YOLO TXT (每行第一列为类别 id)
count = Mtrans.labelsCheck('data/yolo_labels', format='yolo')

# DOTA OBB TXT (每行第 9 列为类别名)
count = Mtrans.labelsCheck('data/dota_labels', format='dota')

# LabelMe JSON (shapes[].label); 'json' 为 'labelme' 的别名
count = Mtrans.labelsCheck('data/labelme_json', format='labelme')
count = Mtrans.labelsCheck('data/labelme_json', format='json')
```



- 支持的 `format`：`voc` / `yolo` / `dota` / `labelme`（别名 `json`）。
- JSON 解析失败的文件会被跳过并打印警告，不影响整体统计。
- 非 LabelMe 结构（如 COCO JSON，无 `shapes` 字段）**会自动跳过**，不会报错。
- 传入未知 `format` 会抛出 `ValueError`。

------

### 3.3 VOC → YOLO (水平框检测)

python

```
Mtrans.voc2yolo(
    path_xml='data/xml/001.xml',
    path_txt='data/yolo/001.txt',   # 输出: label x y w h (归一化)
    namedict=namedict
)
```



输出行格式：`<类别id> <x_center_norm> <y_center_norm> <w_norm> <h_norm>`。

若 XML 中无 `object` 节点，返回 `0` 并生成空 txt；否则返回 `1`。

------

### 3.4 VOC → DOTA OBB

python

```
Mtrans.voc2dotaobb(
    path_xml='data/xml/001.xml',
    path_txt='data/dota/001.txt'
)
```



输出行格式：`<x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4> <类别名> <difficult>`。

- 自动兼容 `robndbox`（旋转框）与 `bndbox`（水平框）。
- 无 `type` 节点时按水平框处理。
- 输出为绝对像素坐标（整数）。

------

### 3.5 VOC → YOLO OBB

python

```
Mtrans.voc2yoloobb(
    path_xml='data/xml/001.xml',
    path_txt='data/yolo_obb/001.txt',
    namedict=namedict
)
```



输出行格式：`<类别id> <x1_norm> <y1_norm> <x2_norm> <y2_norm> <x3_norm> <y3_norm> <x4_norm> <y4_norm>`。

------

### 3.6 LabelMe JSON → YOLO

<!-- 更新: 补充 shapes 缺失时的安全行为, 并明确 imageHeight/Width 仍需存在 -->

支持两种模式：`detection`（水平框）与 `segmentation`（多边形）。

python

```
# 检测模式: label x y w h (归一化)
Mtrans.json2yolo(
    path_json='data/json/001.json',
    path_txt='data/yolo/001.txt',
    namedict=namedict,
    mode='detection'
)

# 分割模式: label x1 y1 x2 y2 ... xn yn (归一化)
Mtrans.json2yolo(
    path_json='data/json/001.json',
    path_txt='data/yolo_seg/001.txt',
    namedict=namedict,
    mode='segmentation'
)
```



- 分割模式下若多边形点数 `< 3` 会自动跳过。
- 若 `shapes` 字段缺失（`data.get("shapes", [])`）或为空，返回 `0` 并生成空 txt。
- ⚠️ 仍需 `imageHeight` / `imageWidth` 字段存在，否则会 `KeyError`（即只支持 LabelMe JSON，不支持 COCO JSON）。

------

### 3.7 LabelMe JSON → 语义分割 Mask

<!-- 更新: 补充 shapes 缺失时的安全行为, 并明确 imageHeight/Width 仍需存在 -->

python

```
cls_matrix = Mtrans.json2mask_sem(
    path_json='data/json/001.json',
    path_mask='data/mask/001.png',    # 必须为 .png
    namedict=namedict
)
```



- 输出为 8 位深度、带调色板的 PNG。
- 返回值 `cls_matrix`：形状 `(H, W)` 的 `int32` 类别矩阵，可直接用于分割训练。
- 仅支持 `.png` 扩展名，其他扩展名会触发断言。
- 支持 `shape_type`：`polygon`、`rectangle`、`circle`、`line`、`linestrip`、`point`。
- 若 `shapes` 缺失（`data.get("shapes", [])`），生成全 0 Mask（无目标），不报错。
- ⚠️ 仍需 `imageHeight` / `imageWidth` 字段存在，否则会 `KeyError`。

------

### 3.8 YOLO → VOC

python

```
Mtrans.yolo2voc(
    path_img='data/images/001.jpg',   # 用于读取图像尺寸
    path_txt='data/yolo/001.txt',
    path_xml='data/xml/001.xml',
    namedict=namedict                 # 传 {标签名: 类别id}
)
```



- 自动从图像读取 `W/H/depth`，生成标准 VOC XML。
- 空 txt 会生成无 `object` 的空 XML。
- 归一化坐标会 `round()` 到最近整数像素。
- `namedict` 请传 `{标签名: id}`，内部自动反转。

------

### 3.9 数据集均值与方差 `compute_mean_and_std`

python

```
# RGB: 返回 (mean_rgb, std_rgb), 均已归一化到 0~1
mean, std = Mtrans.compute_mean_and_std('data/images', format=1)
print('mean =', mean, ' std =', std)

# GRAY: 返回 (mean, std), 标量, 已归一化
mean_g, std_g = Mtrans.compute_mean_and_std('data/images', format=0)
```



- `format=1`：RGB 三通道均值/标准差，返回 `(3,)` 元组。
- `format=0`：灰度均值/标准差，返回标量。
- 自动过滤非图像扩展名（`.jpg .jpeg .png .bmp .tif .tiff`）。
- 空目录安全返回 `(0, 0)`。
- 结果已四舍五入到 3 位小数并归一化到 `[0, 1]`。

------

## 4. API 速查表

| 方法                                   | 输入                                | 输出          | 说明            |
| :------------------------------------- | :---------------------------------- | :------------ | :-------------- |
| `labels2dict(labels, idxs)`            | 两个 list                           | dict          | 生成 `{名: id}` |
| `labelsCheck(path, format)`            | 目录、`voc`/`yolo`/`dota`/`labelme` | dict          | 标签频次统计    |
| `voc2yolo(xml, txt, namedict)`         | VOC XML                             | YOLO TXT      | 水平检测        |
| `voc2dotaobb(xml, txt)`                | VOC XML                             | DOTA TXT      | 旋转框          |
| `voc2yoloobb(xml, txt, namedict)`      | VOC XML                             | YOLO OBB TXT  | 旋转框          |
| `json2yolo(json, txt, namedict, mode)` | LabelMe JSON                        | YOLO TXT      | 检测/分割       |
| `json2mask_sem(json, png, namedict)`   | LabelMe JSON                        | PNG + ndarray | 语义分割        |
| `yolo2voc(img, txt, xml, namedict)`    | YOLO TXT + 图像                     | VOC XML       | 水平检测        |
| `compute_mean_and_std(path, format)`   | 图像目录                            | 均值/方差     | 数据集统计      |

------

## 5. 批量处理示例

python

```
import os
from anchor import Mtrans

namedict = Mtrans.labels2dict(['cat', 'dog'], ['0', '1'])

src_dir = 'data/xml'
dst_dir = 'data/yolo_labels'
os.makedirs(dst_dir, exist_ok=True)

for fname in os.listdir(src_dir):
    if not fname.endswith('.xml'):
        continue
    xml_path = os.path.join(src_dir, fname)
    txt_path = os.path.join(dst_dir, fname.replace('.xml', '.txt'))
    ret = Mtrans.voc2yolo(xml_path, txt_path, namedict)
    print(fname, '->', 'OK' if ret else 'EMPTY')
```



------

## 6. 注意事项

1. **标签字典方向统一**
   全类公共方法都使用 `{标签名: 类别id}`。`yolo2voc` 内部反转为 `{id: 名}` 使用，调用方保持一致即可。
2. **文件编码**
   所有文本读写统一使用 `utf-8`，避免中文标签乱码。
3. **Mask 只能保存为 PNG**
   `json2mask_sem` 会断言扩展名为 `.png`。
4. **图像尺寸依赖**
   `yolo2voc` 需要真实图像文件读取 `H/W`，请确保 `path_img` 存在且未损坏。
5. **坐标精度**
   `yolo2voc` 反归一化使用 `round()` 四舍五入，往返转换误差 ≤ 1 像素。
6. **旋转角度约定**
   `voc2dotaobb` / `voc2yoloobb` 中 `angle` 符号依赖标注工具（如 roLabelImg / DOTA 官方工具）。建议先用 0° / 90° / 180° / -45° 四个角度做一次往返验证。
7. **空标注处理**
   若标注文件无目标，转换方法仍会生成空文件（不报错），返回值 `0` 表示无目标、`1` 表示有目标。
8. **非 LabelMe JSON 的处理差异** <!-- 更新: 新增此条, 说明不同方法的行为 -->
   - `labelsCheck(format='labelme'/'json')`：**安全跳过**，不报错（只读取 `shapes`）。
   - `json2yolo` / `json2mask_sem`：若缺少 `imageHeight` / `imageWidth` 会 `KeyError`（即只接受 LabelMe JSON，不接受 COCO JSON）。

------

## 7. 常见问题 (FAQ)

**Q1: `yolo2voc` 生成的 XML 里没有 object？**
A: 检查 `namedict` 是否按 `{标签名: id}` 传入。若你传了 `{0: 'cat'}`，内部反转后 key 变成 `'cat'`，与 TXT 里的 `'0'` 对不上，会被全部跳过。

**Q2: `compute_mean_and_std` 返回全 0？**
A: 检查目录中是否有图像文件（扩展名白名单：`.jpg .jpeg .png .bmp .tif .tiff`），或图像是否损坏。

**Q3: 旋转框转换后框的位置偏移？**
A: 核对标注工具的 `angle` 定义（顺时针/逆时针、0° 方向）是否与代码一致。当前实现遵循 roLabelImg 习惯（图像坐标系、顺时针为正）。

**Q4: 能否一次处理整个文件夹？**
A: 当前每个方法处理单个文件，请参考第 5 节用 `os.listdir` 批量调用。

**Q5: `labelsCheck` 统计 LabelMe JSON 时返回空字典 / `json2yolo` 报 `KeyError`？** <!-- 更新: 区分两个方法的行为 -->
A: 两者行为不同：

- `labelsCheck` 会**安全跳过**非 LabelMe 结构（如 COCO JSON，无 `shapes` 字段），返回的字典为空是正常的。
- `json2yolo` / `json2mask_sem` 需要 `imageHeight` / `imageWidth` 字段，COCO JSON 会直接 `KeyError`。若需支持 COCO，请扩展对应方法。

**Q6: YOLO 训练框架报"空标签文件"错误？**
A: `voc2yolo` / `json2yolo` 在无目标时仍会生成空 txt（返回 `0`）。YOLO 系列训练框架通常不允许存在空标签文件，调用侧可在 `ret == 0` 时手动删除：

python

```
ret = Mtrans.voc2yolo(xml_path, txt_path, namedict)
if ret == 0:
    os.remove(txt_path)
```



------

## 8. 版本与致谢

- 统一 `namedict` 方向
- 修复 `__init` 拼写、灰度方差通道、YOLO→VOC 字典方向、归一化截断误差
- 全面引入 `with` 上下文与判空健壮性
- 移除未使用的私有方法
- `labelsCheck` 新增 LabelMe JSON（`labelme` / `json`）统计支持
- `json2yolo` / `json2mask_sem` 的 `shapes` 改为 `data.get("shapes", [])`，缺失时安全处理

有任何问题或建议，欢迎联系：**PIPIPINoBrain@163.com**
