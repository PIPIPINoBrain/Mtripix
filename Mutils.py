# Auchor
# 西安燧仓科技有限公司 三重像素部门
# @PIPIPINoBrain
# 联系方式：PIPIPINoBrain@163.com
#
# 约定: 所有需要 namedict 的方法, namedict 统一为 {标签名(str): 类别id(int/str)}
#       yolo2voc 内部会自动反转, 调用方按同一约定传参即可。

import json
import os
import PIL
import imgviz
import numpy as np
import cv2
import lxml.etree as ET
import math
from lxml.etree import Element, SubElement, tostring, ElementTree


class MTRANS():
    def __init__(self):                              # ✅ 修复: 原为 __init (拼写错误)
        super().__init__()

    # ---------- 基础工具 ----------

    def __is_elements_all_str(self, lst):
        for elem in lst:
            if type(elem) not in [str]:
                return False
        return True

    def __xyxy2xywh(self, xmin, ymin, xmax, ymax):
        """xyxy -> xywh (图像坐标系)"""
        w = xmax - xmin
        h = ymax - ymin
        x = (xmin + xmax) / 2.0
        y = (ymin + ymax) / 2.0
        return (x, y, w, h)

    def __xyxy2xywhn(self, xmin, ymin, xmax, ymax, W, H):
        """xyxy -> 归一化 xywh"""
        dw = 1. / W
        dh = 1. / H
        w = (xmax - xmin) * dw
        h = (ymax - ymin) * dh
        x = (xmin + xmax) * dw / 2.0
        y = (ymin + ymax) * dh / 2.0
        return (x, y, w, h)

    def __xywhn2xyxy(self, x_center, y_center, w, h, W, H):
        """归一化 xywh -> xyxy
        ✅ 修复: 用 round() 替代 int() 截断, 避免边界框整体左移/上移 1~2 像素
        """
        x_center *= W
        y_center *= H
        w *= W
        h *= H
        xmin = int(round(x_center - w / 2.0))
        xmax = int(round(x_center + w / 2.0))
        ymin = int(round(y_center - h / 2.0))
        ymax = int(round(y_center + h / 2.0))
        return (xmin, ymin, xmax, ymax)

    def __xywhangle2xyxyxyxy(self, cx, cy, w, h, angle):
        """(cx,cy,w,h,angle) -> 4 个角点
        注: 旋转符号与角度约定依赖标注工具(如 DOTA / Robndbox),
            此处保持原有约定, 如需调整请结合工具文档核对 0/90/180/-45 度。
        """
        angle = -angle
        points = [[cx - w / 2, cy - h / 2],
                  [cx + w / 2, cy - h / 2],
                  [cx + w / 2, cy + h / 2],
                  [cx - w / 2, cy + h / 2]]
        newpoints = []
        if angle < 0:  # 逆时针
            angle = -angle
            for point in points:
                x, y = point
                newx = round((x - cx) * np.cos(angle) - (y - cy) * np.sin(angle) + cx, 1)
                newy = round((x - cx) * np.sin(angle) + (y - cy) * np.cos(angle) + cy, 1)
                newpoints.append([newx, newy])
        else:
            for point in points:
                x, y = point
                newx = round((x - cx) * np.cos(angle) + (y - cy) * np.sin(angle) + cx, 1)
                newy = round((y - cy) * np.cos(angle) - (x - cx) * np.sin(angle) + cy, 1)
                newpoints.append([newx, newy])
        return newpoints

    def __shape_to_mask(self, img_shape, points, shape_type=None,
                        line_width=10, point_size=5):
        mask = np.zeros(img_shape[:2], dtype=np.uint8)
        mask = PIL.Image.fromarray(mask)
        draw = PIL.ImageDraw.Draw(mask)
        xy = [tuple(point) for point in points]
        if shape_type == "circle":
            assert len(xy) == 2, "Shape of shape_type=circle must have 2 points"
            (cx, cy), (px, py) = xy
            d = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            draw.ellipse([cx - d, cy - d, cx + d, cy + d], outline=1, fill=1)
        elif shape_type == "rectangle":
            assert len(xy) == 2, "Shape of shape_type=rectangle must have 2 points"
            draw.rectangle(xy, outline=1, fill=1)
        elif shape_type == "line":
            assert len(xy) == 2, "Shape of shape_type=line must have 2 points"
            draw.line(xy=xy, fill=1, width=line_width)
        elif shape_type == "linestrip":
            draw.line(xy=xy, fill=1, width=line_width)
        elif shape_type == "point":
            assert len(xy) == 1, "Shape of shape_type=point must have 1 points"
            cx, cy = xy[0]
            r = point_size
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=1, fill=1)
        else:
            assert len(xy) > 2, "Polygon must have points more than 2"
            draw.polygon(xy=xy, outline=1, fill=1)
        mask = np.array(mask, dtype=bool)
        return mask

    # ---------- 标签字典工具 ----------

    def labels2dict(self, labels, idxs):
        """
        生成 {标签名: 类别id} 字典
        ✅ 修复: 增加 idxs 重复性检查
        """
        assert (type(labels) == list or type(labels) == tuple), \
            "labels(参数1)必须为数组或列表格式!!!"
        assert (type(idxs) == list or type(idxs) == tuple), \
            "idxs(参数2)必须为列表或数组格式!!!"
        assert (len(labels) == len(idxs)), \
            "labels(参数1)和idxs(参数2)个数不对应,请检查!!!"
        assert (len(set(labels)) == len(labels)), "labels(参数1)有重复,请检查!!!"
        assert (len(set(idxs)) == len(idxs)), "idxs(参数2)有重复,请检查!!!"
        assert (self.__is_elements_all_str(idxs)), \
            "idxs(参数2)中必须为数字字符串'0','1'!!!"
        assert (self.__is_elements_all_str(labels)), \
            "label(参数1)中必须为字符串"
        names = {}
        for i in range(len(labels)):
            names[labels[i]] = idxs[i]
        return names

    # ---------- JSON(LabelMe) -> Mask ----------

    def json2mask_sem(self, path_json: str, path_mask: str, namedict: dict):
        assert path_mask[-4:] == ".png", "只能保存为.PNG的msak图像"
        with open(path_json, 'r', encoding="utf-8") as f:      # ✅ with 上下文
            data = json.load(f)
        mask_shape = (data["imageHeight"], data["imageWidth"])
        cls = np.zeros(mask_shape, dtype=np.int32)
        shapes = data.get("shapes", [])
        for shape in shapes:
            label = shape["label"]
            if label in namedict.keys():
                points = shape["points"]
                shape_type = shape.get("shape_type", None)
                cls_id = int(namedict[label])
                mask = self.__shape_to_mask(mask_shape, points, shape_type)
                cls[mask] = cls_id
        lbl = PIL.Image.fromarray(cls.astype(np.uint8), mode="P")
        colormap = imgviz.label_colormap()
        lbl.putpalette(colormap.flatten())
        lbl.save(path_mask)
        return cls

    # ---------- 标签统计 ----------
    def labelsCheck(self, path: str, format='voc'):
        """
        :param path: 检测标签位置
        :param format: 统计格式, 支持:
                    'voc'      -> Pascal VOC XML
                    'yolo'     -> YOLO TXT (首列为类别 id)
                    'dota'     -> DOTA OBB TXT (第 9 列为类别名)
                    'labelme'  -> LabelMe JSON (shapes[].label)
                    'json'     -> 同 'labelme' (别名)
        :return: {类别: 出现次数}
        """
        format = format.lower()
        names = os.listdir(path)
        labelcount = {}
        print("Calculating………………")

        if format == "voc":
            for name in names:
                if name.endswith(".xml"):
                    p = os.path.join(path, name)
                    tree = ET.parse(p)
                    root = tree.getroot()
                    if root.find('object') is not None:
                        for obj in root.iter('object'):
                            cls = obj.find('name').text
                            labelcount[cls] = labelcount.get(cls, 0) + 1

        elif format == "yolo":
            for name in names:
                if name.endswith(".txt"):
                    p = os.path.join(path, name)
                    with open(p, 'r', encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            cls = line.split(' ')[0]
                            labelcount[cls] = labelcount.get(cls, 0) + 1

        elif format == "dota":
            for name in names:
                if name.endswith(".txt"):
                    p = os.path.join(path, name)
                    with open(p, 'r', encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            parts = line.split(' ')
                            if len(parts) < 9:
                                continue
                            cls = parts[8]
                            labelcount[cls] = labelcount.get(cls, 0) + 1

        elif format in ("labelme", "json"):                          # ✅ 新增
            for name in names:
                if not name.lower().endswith(".json"):
                    continue
                p = os.path.join(path, name)
                try:
                    with open(p, 'r', encoding="utf-8") as f:
                        data = json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    print(f"[warn] 跳过无法解析的文件: {p} ({e})")
                    continue
                shapes = data.get("shapes", [])
                for shape in shapes:
                    cls = shape.get("label")
                    if cls is None or cls == "":
                        continue
                    labelcount[cls] = labelcount.get(cls, 0) + 1

        else:
            raise ValueError(
                "不支持的 format: %s (可选: voc / yolo / dota / labelme / json)" % format
            )

        print("finished！！！")
        return labelcount

    # ---------- VOC -> YOLO(det) ----------

    def voc2yolo(self, path_xml: str, path_txt: str, namedict: dict):
        tree = ET.parse(path_xml)
        root = tree.getroot()
        size = root.find('size')
        W = int(size.find('width').text)
        H = int(size.find('height').text)
        assert (W > 0 and H > 0), \
            "检查xml格式，标注错误，检查xml文件中width与height大小！！！"
        with open(path_txt, 'w', encoding="utf-8") as txt:      # ✅ with
            if root.find('object') is None:
                return 0
            for obj in root.iter('object'):
                cls = obj.find('name').text
                if cls not in namedict.keys():
                    continue
                label = str(namedict[cls])
                xmlbox = obj.find('bndbox')
                # ✅ 变量顺序与常规一致, 便于阅读
                xmin = float(xmlbox.find('xmin').text)
                ymin = float(xmlbox.find('ymin').text)
                xmax = float(xmlbox.find('xmax').text)
                ymax = float(xmlbox.find('ymax').text)
                x, y, w, h = self.__xyxy2xywhn(xmin, ymin, xmax, ymax, W, H)
                txt.write(f"{label} {x} {y} {w} {h}\n")
        return 1

    # ---------- VOC -> DOTA OBB ----------

    def voc2dotaobb(self, path_xml: str, path_txt: str):
        tree = ET.parse(path_xml)
        root = tree.getroot()
        size = root.find('size')
        W = int(size.find('width').text)
        H = int(size.find('height').text)
        assert (W > 0 and H > 0), \
            "检查xml格式，标注错误，检查xml文件中width与height大小！！！"
        with open(path_txt, 'w', encoding="utf-8") as txt:      # ✅ with
            if root.find('object') is None:
                return 0
            for obj in root.iter('object'):
                # ✅ difficult 判空
                diff_node = obj.find('difficult')
                difficult = diff_node.text if diff_node is not None else '0'
                type_node = obj.find('type')
                if type_node is None:                            # 兼容无 type 的 VOC
                    cls = obj.find('name').text
                    xmlbox = obj.find('bndbox')
                    xmin = float(xmlbox.find('xmin').text)
                    ymin = float(xmlbox.find('ymin').text)
                    xmax = float(xmlbox.find('xmax').text)
                    ymax = float(xmlbox.find('ymax').text)
                    cx, cy, w, h = self.__xyxy2xywh(xmin, ymin, xmax, ymax)
                    newpoints = self.__xywhangle2xyxyxyxy(cx, cy, w, h, 0)
                elif type_node.text == 'robndbox':
                    cls = obj.find('name').text
                    xmlbox = obj.find('robndbox')
                    cx = float(xmlbox.find('cx').text)
                    cy = float(xmlbox.find('cy').text)
                    w = float(xmlbox.find('w').text)
                    h = float(xmlbox.find('h').text)
                    angle = float(xmlbox.find('angle').text)
                    newpoints = self.__xywhangle2xyxyxyxy(cx, cy, w, h, angle)
                else:  # bndbox
                    cls = obj.find('name').text
                    xmlbox = obj.find('bndbox')
                    xmin = float(xmlbox.find('xmin').text)
                    ymin = float(xmlbox.find('ymin').text)
                    xmax = float(xmlbox.find('xmax').text)
                    ymax = float(xmlbox.find('ymax').text)
                    cx, cy, w, h = self.__xyxy2xywh(xmin, ymin, xmax, ymax)
                    newpoints = self.__xywhangle2xyxyxyxy(cx, cy, w, h, 0)
                newpoints = np.array(newpoints).astype(int)
                line = ''
                for point in newpoints:
                    line += f"{point[0]} {point[1]} "
                line += f"{cls} {difficult}\n"
                txt.write(line)
        return 1

    # ---------- VOC -> YOLO OBB ----------

    def voc2yoloobb(self, path_xml: str, path_txt: str, namedict: dict):
        tree = ET.parse(path_xml)
        root = tree.getroot()
        size = root.find('size')
        W = int(size.find('width').text)
        H = int(size.find('height').text)
        assert (W > 0 and H > 0), \
            "检查xml格式，标注错误，检查xml文件中width与height大小！！！"
        with open(path_txt, 'w', encoding="utf-8") as txt:      # ✅ with
            if root.find('object') is None:
                return 0
            for obj in root.iter('object'):
                cls = obj.find('name').text
                if cls not in namedict.keys():
                    continue
                type_node = obj.find('type')
                if type_node is not None and type_node.text == 'robndbox':
                    xmlbox = obj.find('robndbox')
                    cx = float(xmlbox.find('cx').text)
                    cy = float(xmlbox.find('cy').text)
                    w = float(xmlbox.find('w').text)
                    h = float(xmlbox.find('h').text)
                    angle = float(xmlbox.find('angle').text)
                    newpoints = self.__xywhangle2xyxyxyxy(cx, cy, w, h, angle)
                else:
                    xmlbox = obj.find('bndbox')
                    xmin = float(xmlbox.find('xmin').text)
                    ymin = float(xmlbox.find('ymin').text)
                    xmax = float(xmlbox.find('xmax').text)
                    ymax = float(xmlbox.find('ymax').text)
                    cx, cy, w, h = self.__xyxy2xywh(xmin, ymin, xmax, ymax)
                    newpoints = self.__xywhangle2xyxyxyxy(cx, cy, w, h, 0)
                newpoints = np.array(newpoints).astype(int)
                line = f"{str(namedict[cls])} "
                for point in newpoints:
                    line += f"{point[0] / W} {point[1] / H} "
                line += '\n'
                txt.write(line)
        return 1

    # ---------- JSON(LabelMe) -> YOLO(det / seg) ----------

    def json2yolo(self, path_json: str, path_txt: str,
                  namedict: dict, mode="detection"):
        mode = mode.lower()
        assert mode in ("segmentation", "detection"), \
            "不存在当前的转换类型:" + str(mode)
        with open(path_json, 'r', encoding="utf-8") as f:       # ✅ with
            data = json.load(f)
        H = int(data["imageHeight"])
        W = int(data["imageWidth"])
        assert (W > 0 and H > 0), \
            "检查json格式，标注错误，检查width与height大小！！！"
        shapes = data.get("shapes", [])
        with open(path_txt, 'w', encoding="utf-8") as txt:      # ✅ with
            if mode == "segmentation":
                for shape in shapes:
                    points = shape["points"]
                    if len(points) < 3:                          # ✅ 分割至少 3 点
                        continue
                    if shape["label"] in namedict.keys():
                        label = str(namedict[shape["label"]])
                        txt.write(label)
                        for point in points:
                            x = float(point[0]) / W
                            y = float(point[1]) / H
                            txt.write(f" {x} {y}")
                        txt.write("\n")
            else:  # detection
                for shape in shapes:
                    points = shape["points"]
                    if len(points) == 0:
                        continue
                    if shape["label"] in namedict.keys():
                        label = str(namedict[shape["label"]])
                        txt.write(label)
                        x_ = [float(p[0]) for p in points]
                        y_ = [float(p[1]) for p in points]
                        x_max, x_min = max(x_), min(x_)
                        y_max, y_min = max(y_), min(y_)
                        x, y, w, h = self.__xyxy2xywhn(x_min, y_min, x_max, y_max, W, H)
                        txt.write(f" {x} {y} {w} {h}")
                        txt.write("\n")
        if len(shapes) == 0:
            return 0
        return 1

    # ---------- YOLO(det) -> VOC ----------

    def yolo2voc(self, path_img, path_txt, path_xml, namedict):
        """
        注意: namedict 现在统一为 {标签名: 类别id}。
        ✅ 修复: 内部反转为 {id(str): 标签名}, 与该类其他方法约定一致。
        """
        img = cv2.imread(path_img, 1)
        assert img is not None, "无法读取图片: " + path_img     # ✅ 判空
        H, W, C = img.shape

        # ✅ 统一方向: 调用方传 {name: id}, 这里反转为 {id(str): name}
        id2name = {str(v): k for k, v in namedict.items()}

        root = Element('annotation')
        img_n = os.path.basename(path_img)
        img_f = os.path.basename(os.path.dirname(path_img))
        SubElement(root, 'folder').text = img_f
        SubElement(root, 'filename').text = img_n
        SubElement(root, 'path').text = path_img
        source = SubElement(root, 'source')
        SubElement(source, 'database').text = "Unknown"
        size = SubElement(root, 'size')
        SubElement(size, 'width').text = str(W)
        SubElement(size, 'height').text = str(H)
        SubElement(size, 'depth').text = str(C)
        SubElement(root, 'segmented').text = '0'

        with open(path_txt, 'r', encoding="utf-8") as f:        # ✅ with
            lines = f.readlines()

        if len(lines) == 0:
            ElementTree(root).write(path_xml)
            return 0

        for line in lines:
            line = line.replace('\r', '').strip()
            if not line:                                        # ✅ 空行跳过
                continue
            linelist = line.split(' ')
            assert len(linelist) == 5, \
                "检查格式，可能不是常规的label x y w h 格式！！！"
            idx, x, y, w, h = linelist
            if idx not in id2name:
                continue
            label = id2name[idx]
            x_min, y_min, x_max, y_max = self.__xywhn2xyxy(
                float(x), float(y), float(w), float(h), W, H)
            obj = SubElement(root, 'object')
            SubElement(obj, 'name').text = label
            SubElement(obj, 'pose').text = 'Unspecified'
            SubElement(obj, 'truncated').text = '0'
            SubElement(obj, 'difficult').text = '0'
            bndbox = SubElement(obj, 'bndbox')
            SubElement(bndbox, 'xmin').text = str(x_min)
            SubElement(bndbox, 'ymin').text = str(y_min)
            SubElement(bndbox, 'xmax').text = str(x_max)
            SubElement(bndbox, 'ymax').text = str(y_max)

        xml = tostring(root, pretty_print=True)
        with open(path_xml, 'wb') as file_object:               # ✅ with
            file_object.write(xml)
        return 0

    # ---------- 均值方差 ----------

    def compute_mean_and_std(self, path: str, format=1):
        """
        :param path: 图像存放的文件夹
        :param format: 1=RGB, 0=GRAY
        :return: (mean, std) 归一化到 0~1
        """
        assert format in (0, 1), \
            "计算的图像编码只能为RGB(1)和GRAY(0), format不能等于: " + str(format)
        print("calculating......\n")

        # ✅ 过滤非图像文件
        img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        img_path = [os.path.join(path, i) for i in os.listdir(path)
                    if i.lower().endswith(img_exts)]
        if len(img_path) == 0:
            print("Finished!!! (no image found)")
            return (0, 0) if format == 0 else ((0, 0, 0), (0, 0, 0))

        num = len(img_path)

        if format == 1:
            # 第一遍: 均值
            mean_b, mean_g, mean_r = 0.0, 0.0, 0.0
            for p in img_path:
                img = cv2.imread(p, 1)
                assert img is not None, "检查图片路径，或该图片损坏：\n" + p
                mean_b += np.mean(img[:, :, 0])
                mean_g += np.mean(img[:, :, 1])
                mean_r += np.mean(img[:, :, 2])
            mean_b /= num
            mean_g /= num
            mean_r /= num

            # 第二遍: 方差
            N = 0
            diff_b = diff_g = diff_r = 0.0
            for p in img_path:
                img = cv2.imread(p, 1)
                diff_b += np.sum(np.power(img[:, :, 0] - mean_b, 2))
                diff_g += np.sum(np.power(img[:, :, 1] - mean_g, 2))
                diff_r += np.sum(np.power(img[:, :, 2] - mean_r, 2))
                N += img.shape[0] * img.shape[1]
            std_b = np.sqrt(diff_b / N)
            std_g = np.sqrt(diff_g / N)
            std_r = np.sqrt(diff_r / N)

            mean_rgb = (mean_r / 255.0, mean_g / 255.0, mean_b / 255.0)
            std_rgb = (std_r / 255.0, std_g / 255.0, std_b / 255.0)
            print("Finished!!!")
            return np.round(mean_rgb, 3), np.round(std_rgb, 3)

        else:  # format == 0, GRAY
            # ✅ 修复: 全流程使用灰度图读取, N = H*W
            mean = 0.0
            for p in img_path:
                img = cv2.imread(p, 0)
                assert img is not None, "检查图片路径，或该图片损坏：\n" + p
                mean += np.mean(img)
            mean /= num

            N = 0
            diff = 0.0
            for p in img_path:
                img = cv2.imread(p, 0)                          # ✅ 灰度图
                diff += np.sum(np.power(img - mean, 2))
                N += img.size                                   # ✅ H*W
            std = np.sqrt(diff / N)
            print("Finished!!!")
            return np.round(mean / 255.0, 3), np.round(std / 255.0, 3)


Mtrans = MTRANS()