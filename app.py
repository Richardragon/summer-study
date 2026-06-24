from __future__ import annotations

import json
import math
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import cv2
from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
from PIL import Image
from werkzeug.utils import secure_filename

try:
    import dashscope
except ImportError:  # pragma: no cover
    dashscope = None


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"
DB_PATH = DATA_DIR / "vlm_crack.sqlite3"
ENV_PATH = ROOT / ".env"
ACTIVE_PROMPT_PATH = DATA_DIR / "active_prompt.txt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_VLM_PROMPT = """你是一位专业的混凝土结构损伤评估专家。你的任务是根据输入的图像，判断图中是否存在“裂缝(crack)”或“锈蚀(corrosion)”这两种异常，并提取它们的详细特征。

请仔细分析图像，针对检测到的每一个互不相连的异常区域输出一个结构化JSON对象。bbox和polygon均使用0到1之间的归一化坐标，原点为图像左上角；polygon沿异常外边界顺时针排列，至少4个点，并由bbox完整包围。如果图像中没有发现任何异常，输出 {"defects":[]}。

请严格按照以下JSON格式输出，并且只输出JSON，不要包含任何其他解释或问候语：

{
  "defects": [
    {
      "type": "异常类型，只能是 'crack' 或 'corrosion'",
      "location": "异常在图像中的大致位置，例如：左上角、中部偏右、贯穿整个图像等",
      "bbox": {"x_min": 0.20, "y_min": 0.25, "x_max": 0.72, "y_max": 0.68},
      "polygon": [[0.22, 0.28], [0.66, 0.25], [0.72, 0.55], [0.60, 0.68], [0.25, 0.62]],
      "color": "异常的颜色描述，例如：灰黑色、暗褐色、红褐色等",
      "morphology": "异常的形态描述，例如：线状、网状、分叉、不规则斑块、点状等",
      "boundary_clarity": "异常边界的清晰度，从 '清晰'、'较清晰'、'模糊' 中选择一个",
      "background_complexity": "异常所在背景的复杂程度，从 '简单（单一均匀背景）'、'中等（有少量纹理或标记）'、'复杂（多纹理、有阴影或干扰物）' 中选择一个",
      "confidence": "你对以上判断的置信度，用0到1之间的小数表示，例如 0.95"
    }
  ]
}"""

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024


# 读取本地环境配置。
def load_env_file() -> None:
    if not ENV_PATH.exists():
        return
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


load_env_file()


@dataclass
class AnalysisResult:
    defects: list[dict[str, Any]]
    has_crack: bool
    direction: str
    branching: str
    background_strength: str
    confidence: float
    reason: str
    recommended_strategy: str


class ClosingConnection(sqlite3.Connection):
    # 退出上下文时关闭连接。
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


# 创建行字典数据库连接。
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, factory=ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("pragma foreign_keys = on")
    return conn


# 初始化业务表和目录。
def init_db() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript(
            """
            -- 图片元数据和处理状态
            create table if not exists images (
              id integer primary key autoincrement,
              original_name text not null,
              stored_name text not null unique,
              width integer not null,
              height integer not null,
              file_size integer not null,
              status text not null default 'new',
              created_at real not null
            );

            -- 用户管理的图片分组
            create table if not exists image_groups (
              id integer primary key autoincrement,
              name text not null unique,
              created_at real not null
            );

            -- VLM结构化识别结果
            create table if not exists vlm_results (
              id integer primary key autoincrement,
              image_id integer not null,
              provider text not null,
              has_crack integer not null,
              direction text not null,
              branching text not null,
              background_strength text not null,
              confidence real not null,
              reason text not null,
              recommended_strategy text not null,
              raw_json text not null,
              created_at real not null,
              foreign key(image_id) references images(id)
            );

            -- 待人工确认的异常图片
            create table if not exists review_tasks (
              id integer primary key autoincrement,
              image_id integer not null unique,
              reason text not null,
              status text not null default 'pending',
              created_at real not null,
              updated_at real not null,
              foreign key(image_id) references images(id)
            );

            -- 人工复核作为评估真值
            create table if not exists human_annotations (
              id integer primary key autoincrement,
              image_id integer not null unique,
              has_crack text not null,
              direction text not null,
              branching text not null,
              background_strength text not null,
              image_quality text not null,
              note text not null default '',
              created_at real not null,
              updated_at real not null,
              foreign key(image_id) references images(id)
            );

            -- 关键操作审计记录
            create table if not exists audit_logs (
              id integer primary key autoincrement,
              image_id integer,
              action text not null,
              detail text not null,
              created_at real not null
            );
            """
        )
        annotation_columns = {
            row["name"] for row in conn.execute("pragma table_info(human_annotations)")
        }
        # 兼容旧版数据库结构。
        if "has_corrosion" not in annotation_columns:
            conn.execute(
                "alter table human_annotations add column has_corrosion text not null default 'uncertain'"
            )
        image_columns = {row["name"] for row in conn.execute("pragma table_info(images)")}
        if "group_id" not in image_columns:
            conn.execute("alter table images add column group_id integer references image_groups(id)")
        legacy_group = conn.execute(
            "select id from image_groups where name = ?", ("历史数据",)
        ).fetchone()
        # 旧图片统一归入历史组。
        if legacy_group is None:
            conn.execute(
                "insert into image_groups(name, created_at) values (?, ?)",
                ("历史数据", time.time()),
            )
            legacy_group_id = conn.execute("select last_insert_rowid()").fetchone()[0]
        else:
            legacy_group_id = legacy_group["id"]
        conn.execute(
            "update images set group_id = ? where group_id is null", (legacy_group_id,)
        )


# 记录关键业务操作。
def log_action(conn: sqlite3.Connection, action: str, detail: str, image_id: int | None = None) -> None:
    conn.execute(
        "insert into audit_logs(image_id, action, detail, created_at) values (?, ?, ?, ?)",
        (image_id, action, detail, time.time()),
    )


# 检查上传文件类型。
def allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


# 生成最新结果查询。
def latest_result_sql() -> str:
    return """
      select vr.*
      from vlm_results vr
      join (
        select image_id, max(id) as max_id
        from vlm_results
        group by image_id
      ) latest on latest.max_id = vr.id
    """


# 提取本地初筛特征。
def image_stats(path: Path) -> dict[str, Any]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        arr = np.asarray(img).astype(np.float32)
    gray = arr.mean(axis=2)
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    magnitude = np.hypot(gx, gy)
    edge_threshold = np.percentile(magnitude, 88)
    edges = magnitude > max(edge_threshold, 8)
    dark = gray < np.percentile(gray, 22)
    # 暗色边缘更接近裂缝。
    line_like = edges & dark
    crack_score = float(line_like.mean() * 14 + (gray.std() / 255) * 0.8)

    if line_like.sum() < 30:
        orientation = "uncertain"
    else:
        # 梯度方向转换为裂缝方向。
        angles = np.arctan2(gy[line_like], gx[line_like]) + math.pi / 2
        mean_angle = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
        deg = abs(math.degrees(mean_angle)) % 180
        if deg < 22 or deg > 158:
            orientation = "horizontal"
        elif 68 < deg < 112:
            orientation = "vertical"
        elif 22 <= deg <= 68:
            orientation = "diagonal_right_up"
        elif 112 <= deg <= 158:
            orientation = "diagonal_left_up"
        else:
            orientation = "uncertain"

    density = float(line_like.mean())
    # 线密度近似反映分叉。
    if density > 0.08:
        branching = "network_like"
    elif density > 0.035:
        branching = "multiple_branches"
    elif density > 0.015:
        branching = "single_branch"
    else:
        branching = "none"

    contrast = float(gray.std())
    texture = float(edges.mean())
    # 高纹理背景更易误报。
    if texture > 0.22 or contrast > 70:
        background = "strong"
    elif texture > 0.12 or contrast > 42:
        background = "medium"
    else:
        background = "weak"

    return {
        "crack_score": crack_score,
        "orientation": orientation,
        "branching": branching,
        "background": background,
        "contrast": contrast,
        "texture": texture,
        "density": density,
    }


# 根据特征推荐策略。
def strategy_for(result: AnalysisResult) -> str:
    if not result.has_crack:
        return "archive_or_sample_review"
    if result.background_strength == "strong":
        return "frangi_or_canny_plus_connected_components"
    if result.branching in {"multiple_branches", "network_like"}:
        return "lightweight_unet_or_deepcrack_segmentation"
    if result.confidence < 0.75:
        return "clahe_plus_adaptive_threshold"
    return "otsu_threshold_plus_morphology"


# 云模型失败时本地初筛。
def local_vlm_screen(path: Path) -> AnalysisResult:
    stats = image_stats(path)
    detection_threshold = 0.055
    has_crack = stats["crack_score"] > detection_threshold or stats["density"] > 0.002
    confidence = 0.48 + min(abs(stats["crack_score"] - detection_threshold) * 1.8, 0.42)
    # 复杂或无方向时降置信度。
    if stats["background"] == "strong":
        confidence -= 0.12
    if stats["orientation"] == "uncertain":
        confidence -= 0.08
    confidence = round(max(0.35, min(0.94, confidence)), 2)
    direction = stats["orientation"] if has_crack else "uncertain"
    branching = stats["branching"] if has_crack else "none"
    background_labels = {
        "weak": "简单（单一均匀背景）",
        "medium": "中等（有少量纹理或标记）",
        "strong": "复杂（多纹理、有阴影或干扰物）",
    }
    defects = []
    if has_crack:
        morphology = {
            "none": "线状",
            "single_branch": "线状、单分叉",
            "multiple_branches": "多分叉",
            "network_like": "网状",
        }.get(branching, "线状")
        defects.append(
            {
                "type": "crack",
                "location": "图像中部",
                "bbox": None,
                "polygon": [],
                "color": "灰黑色",
                "morphology": morphology,
                "boundary_clarity": "较清晰" if confidence >= 0.7 else "模糊",
                "background_complexity": background_labels[stats["background"]],
                "confidence": confidence,
            }
        )
    reason = "本地规则初筛结果，仅在千问服务不可用时使用。"
    result = AnalysisResult(
        defects=defects,
        has_crack=has_crack,
        direction=direction,
        branching=branching,
        background_strength=stats["background"],
        confidence=confidence,
        reason=reason,
        recommended_strategy="",
    )
    result.recommended_strategy = strategy_for(result)
    return result


# 从模型响应提取JSON。
def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    # 容忍模型附带代码块。
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    if cleaned == "[]":
        return {"defects": []}
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        raise ValueError(f"VLM did not return JSON: {text[:300]}")
    return json.loads(match.group(0))


# 校验并归一化坐标。
def normalize_point(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [round(max(0.0, min(1.0, x)), 4), round(max(0.0, min(1.0, y)), 4)]


# 统一bbox和polygon。
def normalize_localization(item: dict[str, Any]) -> tuple[dict[str, float] | None, list[list[float]]]:
    raw_polygon = item.get("polygon")
    polygon = []
    if isinstance(raw_polygon, list):
        for value in raw_polygon[:24]:
            point = normalize_point(value)
            if point is not None:
                polygon.append(point)
    # 点数不足无法形成区域。
    if len(polygon) < 4:
        polygon = []

    bbox = None
    raw_bbox = item.get("bbox")
    if isinstance(raw_bbox, dict):
        try:
            x_min = max(0.0, min(1.0, float(raw_bbox["x_min"])))
            y_min = max(0.0, min(1.0, float(raw_bbox["y_min"])))
            x_max = max(0.0, min(1.0, float(raw_bbox["x_max"])))
            y_max = max(0.0, min(1.0, float(raw_bbox["y_max"])))
            if all(math.isfinite(v) for v in (x_min, y_min, x_max, y_max)) and x_min < x_max and y_min < y_max:
                bbox = {
                    "x_min": round(x_min, 4),
                    "y_min": round(y_min, 4),
                    "x_max": round(x_max, 4),
                    "y_max": round(y_max, 4),
                }
        except (KeyError, TypeError, ValueError):
            bbox = None

    if polygon:
        # bbox必须包住全部轮廓。
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        polygon_bbox = {
            "x_min": min(xs),
            "y_min": min(ys),
            "x_max": max(xs),
            "y_max": max(ys),
        }
        if polygon_bbox["x_min"] < polygon_bbox["x_max"] and polygon_bbox["y_min"] < polygon_bbox["y_max"]:
            if bbox is None:
                bbox = polygon_bbox
            else:
                bbox = {
                    "x_min": min(bbox["x_min"], polygon_bbox["x_min"]),
                    "y_min": min(bbox["y_min"], polygon_bbox["y_min"]),
                    "x_max": max(bbox["x_max"], polygon_bbox["x_max"]),
                    "y_max": max(bbox["y_max"], polygon_bbox["y_max"]),
                }

    if bbox is not None and not polygon:
        # bbox可降级为矩形轮廓。
        polygon = [
            [bbox["x_min"], bbox["y_min"]],
            [bbox["x_max"], bbox["y_min"]],
            [bbox["x_max"], bbox["y_max"]],
            [bbox["x_min"], bbox["y_max"]],
        ]
    return bbox, polygon


# 清洗模型异常列表。
def normalize_defects(data: dict[str, Any]) -> list[dict[str, Any]]:
    allowed_types = {"crack", "corrosion"}
    allowed_boundaries = {"清晰", "较清晰", "模糊"}
    allowed_backgrounds = {
        "简单（单一均匀背景）",
        "中等（有少量纹理或标记）",
        "复杂（多纹理、有阴影或干扰物）",
    }
    normalized = []
    for item in data.get("defects", []):
        if not isinstance(item, dict) or item.get("type") not in allowed_types:
            continue
        bbox, polygon = normalize_localization(item)
        normalized.append(
            {
                "type": item["type"],
                "location": str(item.get("location", "未知位置")),
                "bbox": bbox,
                "polygon": polygon,
                "color": str(item.get("color", "未知")),
                "morphology": str(item.get("morphology", "未知")),
                "boundary_clarity": normalize_enum(
                    item.get("boundary_clarity"), allowed_boundaries, "模糊"
                ),
                "background_complexity": normalize_enum(
                    item.get("background_complexity"),
                    allowed_backgrounds,
                    "中等（有少量纹理或标记）",
                ),
                "confidence": round(
                    max(0.0, min(1.0, float(item.get("confidence", 0.5)))), 3
                ),
            }
        )
    return normalized


# 生成掩膜文件名。
def mask_output_names(stored_name: str, defect_type: str = "corrosion") -> tuple[str, str]:
    stem = Path(stored_name).stem
    return f"{stem}_{defect_type}_mask.png", f"{stem}_{defect_type}_overlay.jpg"


# 将归一化轮廓转像素。
def polygon_pixels(
    polygon: list[list[float]], width: int, height: int
) -> np.ndarray | None:
    if len(polygon) < 4:
        return None
    points = np.array(
        [
            [
                min(width - 1, max(0, round(point[0] * (width - 1)))),
                min(height - 1, max(0, round(point[1] * (height - 1)))),
            ]
            for point in polygon
        ],
        dtype=np.int32,
    )
    return points if len(np.unique(points, axis=0)) >= 3 else None


# 填补封闭的小孔洞。
def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    inverse = cv2.bitwise_not(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=8)
    filled = mask.copy()
    height, width = mask.shape
    for label in range(1, count):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        region_width = stats[label, cv2.CC_STAT_WIDTH]
        region_height = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]
        touches_edge = x == 0 or y == 0 or x + region_width >= width or y + region_height >= height
        if not touches_edge and area <= max_area:
            filled[labels == label] = 255
    return filled


# 删除过小连通区域。
def filter_small_components(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    components = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cleaned[labels == label] = 255
        components.append(
            {
                "area": area,
                "bbox": [
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    int(stats[label, cv2.CC_STAT_WIDTH]),
                    int(stats[label, cv2.CC_STAT_HEIGHT]),
                ],
                "centroid": [round(float(centroids[label][0]), 2), round(float(centroids[label][1]), 2)],
            }
        )
    components.sort(key=lambda item: item["area"], reverse=True)
    return cleaned, components


# 主裂缝明显时清除纹理噪点。
def filter_crack_texture_noise(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 51:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = int(areas.max(initial=0))
    image_area = mask.shape[0] * mask.shape[1]
    if largest_area < image_area * 0.002:
        return mask
    minimum_area = max(20, round(largest_area * 0.1))
    kept = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= minimum_area:
            kept[labels == label] = 255
    return kept


# 建立指定异常候选区。
def location_mask_for(
    defects: list[dict[str, Any]], defect_type: str, width: int, height: int
) -> np.ndarray:
    location_mask = np.zeros((height, width), dtype=np.uint8)
    for defect in defects:
        if defect.get("type") != defect_type:
            continue
        bbox = defect.get("bbox")
        if defect_type == "crack" and bbox:
            cv2.rectangle(
                location_mask,
                (
                    round(bbox["x_min"] * (width - 1)),
                    round(bbox["y_min"] * (height - 1)),
                ),
                (
                    round(bbox["x_max"] * (width - 1)),
                    round(bbox["y_max"] * (height - 1)),
                ),
                255,
                -1,
            )
            continue
        points = polygon_pixels(defect.get("polygon") or [], width, height)
        if points is not None:
            cv2.fillPoly(location_mask, [points], 255)
    return location_mask


# 按异常类型细化候选区。
def refine_defect_mask(
    image: np.ndarray, location_mask: np.ndarray, defect_type: str
) -> np.ndarray:
    height, width = location_mask.shape
    if defect_type == "corrosion":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        blue, green, red = cv2.split(image)
        red_i = red.astype(np.int16)
        green_i = green.astype(np.int16)
        blue_i = blue.astype(np.int16)
        # 红褐色条件排除普通背景。
        rust_color = (
            (hue <= 25)
            & (saturation >= 55)
            & (value >= 25)
            & (value <= 245)
            & (red_i >= green_i - 8)
            & (red_i >= blue_i + 10)
        )
        dark_oxidation = (
            (hue <= 30)
            & (saturation >= 25)
            & (value >= 18)
            & (value <= 130)
            & (red_i >= green_i - 12)
            & (red_i >= blue_i - 3)
        )
        feature_mask = rust_color | dark_oxidation
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        feature_mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            51,
            11,
        )
        feature_mask = feature_mask > 0
    refined = np.where((location_mask > 0) & feature_mask, 255, 0).astype(np.uint8)
    if defect_type == "corrosion" and np.any(refined):
        x, y, region_width, region_height = cv2.boundingRect(location_mask)
        if region_width >= region_height * 1.8:
            directional_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 5))
        elif region_height >= region_width * 1.8:
            directional_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 15))
        else:
            directional_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, directional_kernel)
        refined = cv2.bitwise_and(refined, location_mask)
    return refined


# 执行共用掩膜后处理。
def postprocess_mask(
    mask: np.ndarray, defect_type: str
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    height, width = mask.shape
    image_area = height * width
    kernel_size = 3 if min(width, height) < 1200 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # 细裂缝不能被开运算抹除。
    if defect_type == "crack" and cv2.countNonZero(opened) < cv2.countNonZero(mask) * 0.35:
        opened = mask
    close_iterations = 2 if defect_type == "corrosion" else 1
    closed = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, kernel, iterations=close_iterations
    )

    max_hole_area = max(9, round(image_area * (0.005 if defect_type == "corrosion" else 0.00005)))
    filled = fill_small_holes(closed, max_hole_area)
    min_area = max(30, round(image_area * 0.00005)) if defect_type == "corrosion" else max(8, round(image_area * 0.00001))
    cleaned, components = filter_small_components(filled, min_area)
    if defect_type == "crack":
        cleaned = filter_crack_texture_noise(cleaned)
        cleaned, components = filter_small_components(cleaned, 1)
    return cleaned, components


# 生成单类掩膜和统计。
def generate_defect_mask(
    image_path: Path, image: np.ndarray, defects: list[dict[str, Any]], defect_type: str
) -> dict[str, Any] | None:
    mask_name, overlay_name = mask_output_names(image_path.name, defect_type)
    mask_path = MASK_DIR / mask_name
    overlay_path = MASK_DIR / overlay_name
    # 重识别前清除旧掩膜。
    mask_path.unlink(missing_ok=True)
    overlay_path.unlink(missing_ok=True)
    height, width = image.shape[:2]
    location_mask = location_mask_for(defects, defect_type, width, height)
    if not np.any(location_mask):
        return None
    refined = refine_defect_mask(image, location_mask, defect_type)
    location_pixels = int(cv2.countNonZero(location_mask))
    refined_pixels = int(cv2.countNonZero(refined))
    minimum_pixels = max(20, round(location_pixels * 0.005))
    # 细化为空时保留粗轮廓。
    if defect_type == "corrosion":
        initial_mask = refined
    else:
        initial_mask = refined if refined_pixels >= minimum_pixels else location_mask
    final_mask, components = postprocess_mask(initial_mask, defect_type)
    if not np.any(final_mask) and defect_type != "corrosion":
        final_mask, components = filter_small_components(location_mask, 1)

    MASK_DIR.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    overlay_color = (35, 35, 230) if defect_type == "corrosion" else (230, 90, 35)
    overlay[final_mask > 0] = overlay_color
    image_weight = 0.55 if defect_type == "crack" else 0.65
    overlay = cv2.addWeighted(image, image_weight, overlay, 1 - image_weight, 0)
    cv2.imwrite(str(mask_path), final_mask)
    cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
    pixel_area = int(cv2.countNonZero(final_mask))
    return {
        "type": defect_type,
        "mask_name": mask_name,
        "overlay_name": overlay_name,
        "region_count": len(components),
        "pixel_area": pixel_area,
        "area_ratio": round(pixel_area / max(height * width, 1), 6),
        "components": components,
    }


# 生成裂缝和锈蚀掩膜。
def generate_defect_masks(
    image_path: Path, defects: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    analyses = {}
    for defect_type in ("crack", "corrosion"):
        if image is None:
            mask_name, overlay_name = mask_output_names(image_path.name, defect_type)
            (MASK_DIR / mask_name).unlink(missing_ok=True)
            (MASK_DIR / overlay_name).unlink(missing_ok=True)
            continue
        analysis = generate_defect_mask(image_path, image, defects, defect_type)
        if analysis is not None:
            analyses[defect_type] = analysis
    return analyses


# 保留旧锈蚀接口兼容性。
def generate_corrosion_mask(image_path: Path, defects: list[dict[str, Any]]) -> tuple[str, str] | None:
    analysis = generate_defect_masks(image_path, defects).get("corrosion")
    if analysis is None:
        return None
    return analysis["mask_name"], analysis["overlay_name"]


# 约束模型枚举字段。
def normalize_enum(value: Any, allowed_values: set[str], default: str) -> str:
    text = str(value or "").strip()
    return text if text in allowed_values else default


# 获取当前生效提示词。
def current_vlm_prompt() -> str:
    if ACTIVE_PROMPT_PATH.exists():
        prompt = ACTIVE_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if prompt:
            return prompt
    return DEFAULT_VLM_PROMPT


# 调用Qwen识别图像。
def qwen_vlm_screen(path: Path, prompt: str | None = None) -> AnalysisResult:
    if dashscope is None:
        raise RuntimeError("dashscope is not installed")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set")

    dashscope.base_http_api_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/api/v1")
    model = os.getenv("DASHSCOPE_MODEL", "qwen3.6-plus")

    prompt = prompt or current_vlm_prompt()

    messages = [
        {
            "role": "user",
            "content": [
                {"image": path.resolve().as_uri()},
                {"text": prompt},
            ],
        }
    ]

    response = dashscope.MultiModalConversation.call(
        api_key=api_key,
        model=model,
        messages=messages,
        # 关闭深度思考以降低延迟。
        enable_thinking=False,
        temperature=0.1,
        max_tokens=800,
    )

    try:
        # DashScope响应结构可能异常。
        text = response.output.choices[0].message.content[0]["text"]
    except Exception as exc:
        raise RuntimeError(f"Unexpected DashScope response: {response}") from exc

    data = extract_json_object(text)
    defects = normalize_defects(data)
    crack_defects = [item for item in defects if item["type"] == "crack"]
    confidence = max((item["confidence"] for item in defects), default=1.0)
    background_map = {
        "简单（单一均匀背景）": "weak",
        "中等（有少量纹理或标记）": "medium",
        "复杂（多纹理、有阴影或干扰物）": "strong",
    }
    strongest_background = (
        # 最高置信异常代表主背景。
        max(defects, key=lambda item: item["confidence"])["background_complexity"]
        if defects
        else ""
    )
    result = AnalysisResult(
        defects=defects,
        has_crack=bool(crack_defects),
        direction="uncertain",
        branching="uncertain" if crack_defects else "none",
        background_strength=background_map.get(strongest_background, "weak"),
        confidence=confidence,
        reason=f"检测到 {len(defects)} 处异常" if defects else "未发现裂缝或锈蚀",
        recommended_strategy="",
    )
    result.recommended_strategy = strategy_for(result)
    return result


# 选择云模型或本地降级。
def screen_image(path: Path) -> tuple[AnalysisResult, str]:
    if os.getenv("DASHSCOPE_API_KEY"):
        try:
            return qwen_vlm_screen(path), "dashscope_qwen"
        except Exception as exc:
            # 云端失败仍需返回结果。
            fallback = local_vlm_screen(path)
            fallback.reason = f"千问调用失败，已使用本地初筛。失败原因：{exc}"
            return fallback, "local_rule_vlm_stub_after_qwen_error"
    return local_vlm_screen(path), "local_rule_vlm_stub"


# 判断是否需要人工复核。
def review_reason(result: AnalysisResult) -> str | None:
    reasons = []
    if any(item["confidence"] < 0.70 for item in result.defects):
        reasons.append("存在置信度低于 0.70 的异常")
    if any(item["background_complexity"].startswith("复杂") for item in result.defects):
        reasons.append("异常所在背景复杂")
    if result.defects:
        reasons.append("检测到结构异常，建议人工确认")
    return "；".join(reasons) if reasons else None


# 执行识别并保存结果。
def run_analysis(conn: sqlite3.Connection, row: sqlite3.Row) -> AnalysisResult:
    result, provider = screen_image(IMAGE_DIR / row["stored_name"])
    # 识别后同步更新掩膜。
    mask_analysis = generate_defect_masks(
        IMAGE_DIR / row["stored_name"], result.defects
    )
    raw = {"defects": result.defects, "mask_analysis": mask_analysis}
    conn.execute(
        """
        insert into vlm_results(
          image_id, provider, has_crack, direction, branching, background_strength,
          confidence, reason, recommended_strategy, raw_json, created_at
        ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["id"],
            provider,
            int(result.has_crack),
            result.direction,
            result.branching,
            result.background_strength,
            result.confidence,
            result.reason,
            result.recommended_strategy,
            json.dumps(raw, ensure_ascii=False),
            time.time(),
        ),
    )
    reason = review_reason(result)
    status = "review" if reason else "auto_pass"
    conn.execute("update images set status = ? where id = ?", (status, row["id"]))
    if reason:
        conn.execute(
            """
            insert into review_tasks(image_id, reason, status, created_at, updated_at)
            values (?, ?, 'pending', ?, ?)
            on conflict(image_id) do update set reason = excluded.reason, status = 'pending', updated_at = excluded.updated_at
            """,
            (row["id"], reason, time.time(), time.time()),
        )
    log_action(conn, "analyze", result.recommended_strategy, row["id"])
    return result


# 统计首页状态数量。
def dashboard_counts(conn: sqlite3.Connection) -> dict[str, int]:
    counts = {}
    for status in ["new", "review", "auto_pass", "annotated"]:
        counts[status] = conn.execute("select count(*) from images where status = ?", (status,)).fetchone()[0]
    counts["total"] = conn.execute("select count(*) from images").fetchone()[0]
    counts["pending_review"] = conn.execute("select count(*) from review_tasks where status = 'pending'").fetchone()[0]
    return counts


# 获取或创建图片分组。
def get_or_create_group(conn: sqlite3.Connection, name: str) -> int:
    clean_name = " ".join(name.strip().split())[:80] or "未命名分组"
    row = conn.execute("select id from image_groups where name = ?", (clean_name,)).fetchone()
    if row:
        return row["id"]
    conn.execute(
        "insert into image_groups(name, created_at) values (?, ?)",
        (clean_name, time.time()),
    )
    return conn.execute("select last_insert_rowid()").fetchone()[0]


# 查询有效图片分组。
def fetch_groups(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        select g.id, g.name, g.created_at,
               count(i.id) as image_count,
               sum(case when i.status = 'new' then 1 else 0 end) as queued_count
        from image_groups g
        left join images i on i.group_id = g.id
        group by g.id
        order by g.created_at desc, g.id desc
        """
    ).fetchall()
    return [dict(row) for row in rows if row["image_count"]]


# 查询图片及最新结果。
def fetch_images(
    conn: sqlite3.Connection,
    status: str | None = None,
    group_id: int | None = None,
) -> list[dict[str, Any]]:
    where = ""
    conditions = []
    params: list[Any] = []
    if status:
        conditions.append("i.status = ?")
        params.append(status)
    if group_id:
        conditions.append("i.group_id = ?")
        params.append(group_id)
    if conditions:
        where = "where " + " and ".join(conditions)
    rows = conn.execute(
        f"""
        select i.*, r.has_crack, r.direction, r.branching, r.background_strength,
               r.confidence, r.reason, r.recommended_strategy, r.provider, r.raw_json,
               t.reason as review_reason, t.status as review_status,
               a.has_crack as human_has_crack, a.has_corrosion as human_has_corrosion,
               g.name as group_name
        from images i
        join image_groups g on g.id = i.group_id
        left join ({latest_result_sql()}) r on r.image_id = i.id
        left join review_tasks t on t.image_id = i.id
        left join human_annotations a on a.image_id = i.id
        {where}
        order by i.id desc
        """,
        tuple(params),
    ).fetchall()
    images = []
    for row in rows:
        item = dict(row)
        payload = {}
        try:
            payload = json.loads(item["raw_json"]) if item["raw_json"] else {}
            item["defects"] = normalize_defects(payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            item["defects"] = []
        stored_analysis = payload.get("mask_analysis", {}) if isinstance(payload, dict) else {}
        item["mask_outputs"] = []
        for defect_type in ("crack", "corrosion"):
            mask_name, overlay_name = mask_output_names(item["stored_name"], defect_type)
            if not (MASK_DIR / mask_name).exists() or not (MASK_DIR / overlay_name).exists():
                continue
            analysis = stored_analysis.get(defect_type, {})
            item["mask_outputs"].append(
                {
                    "type": defect_type,
                    "mask_name": mask_name,
                    "overlay_name": overlay_name,
                    "region_count": analysis.get("region_count"),
                    "pixel_area": analysis.get("pixel_area"),
                    "area_ratio": analysis.get("area_ratio"),
                }
            )
        images.append(item)
    return images


# 按分组组织页面数据。
def build_group_sections(
    groups: list[dict[str, Any]], images: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_group: dict[int, list[dict[str, Any]]] = {}
    for image in images:
        by_group.setdefault(image["group_id"], []).append(image)
    return [
        {**group, "images": by_group[group["id"]]}
        for group in groups
        if group["id"] in by_group
    ]


# 渲染系统首页。
@app.get("/")
def index():
    selected_group = request.args.get("group", type=int)
    with db() as conn:
        counts = dashboard_counts(conn)
        groups = fetch_groups(conn)
        images = fetch_images(conn, group_id=selected_group)
        sections = build_group_sections(groups, images)
    return render_template(
        "index.html",
        counts=counts,
        images=images,
        sections=sections,
        groups=groups,
        selected_group=selected_group,
        active="dashboard",
    )


# 保存上传图片并按需识别。
@app.post("/upload")
def upload():
    files = request.files.getlist("images")
    upload_kind = request.form.get("upload_kind", "photos")
    upload_action = request.form.get("upload_action", "queue")
    now = datetime.now()
    default_group_name = now.strftime("%Y-%m-%d %H:%M")
    inserted_ids = []
    with db() as conn:
        # 文件夹导入沿用目录名。
        folder_names = [
            PurePosixPath(file.filename.replace("\\", "/")).parts[0]
            for file in files
            if file and file.filename and "/" in file.filename.replace("\\", "/")
        ]
        group_name = folder_names[0] if upload_kind == "folder" and folder_names else default_group_name
        group_id = get_or_create_group(conn, group_name)
        for file in files:
            if not file or not file.filename or not allowed(file.filename):
                continue
            original = PurePosixPath(file.filename.replace("\\", "/")).name
            suffix = Path(original).suffix.lower()
            stored = f"{int(time.time())}_{secrets.token_hex(6)}{suffix}"
            safe_original = secure_filename(original) or f"image{suffix}"
            path = IMAGE_DIR / stored
            file.save(path)
            with Image.open(path) as img:
                width, height = img.size
            conn.execute(
                """
                insert into images(
                  original_name, stored_name, width, height, file_size, status, created_at, group_id
                ) values (?, ?, ?, ?, ?, 'new', ?, ?)
                """,
                (safe_original, stored, width, height, path.stat().st_size, time.time(), group_id),
            )
            image_id = conn.execute("select last_insert_rowid()").fetchone()[0]
            inserted_ids.append(image_id)
            log_action(conn, "upload", original, image_id)
        if upload_action == "analyze":
            # 即时模式上传后直接识别。
            for image_id in inserted_ids:
                row = conn.execute("select * from images where id = ?", (image_id,)).fetchone()
                if row:
                    run_analysis(conn, row)
    return redirect(url_for("index", group=group_id))


# 重新识别单张图片。
@app.post("/analyze/<int:image_id>")
def analyze(image_id: int):
    with db() as conn:
        row = conn.execute("select * from images where id = ?", (image_id,)).fetchone()
        if row:
            run_analysis(conn, row)
    return redirect(url_for("index"))


# 批量识别全部候选图片。
@app.post("/analyze-all")
def analyze_all():
    with db() as conn:
        rows = conn.execute("select * from images where status in ('new', 'review', 'auto_pass') order by id").fetchall()
        for row in rows:
            run_analysis(conn, row)
    return redirect(url_for("index"))


# 清洗用户选择的图片ID。
def selected_image_ids() -> list[int]:
    ids = []
    for raw_id in request.form.getlist("image_ids"):
        try:
            ids.append(int(raw_id))
        except ValueError:
            continue
    return list(dict.fromkeys(ids))


# 识别用户勾选的图片。
@app.post("/analyze-selected")
def analyze_selected():
    image_ids = selected_image_ids()
    with db() as conn:
        for image_id in image_ids:
            row = conn.execute("select * from images where id = ?", (image_id,)).fetchone()
            if row:
                run_analysis(conn, row)
    return redirect(request.referrer or url_for("index"))


# 识别指定分组图片。
@app.post("/groups/<int:group_id>/analyze")
def analyze_group(group_id: int):
    with db() as conn:
        rows = conn.execute(
            "select * from images where group_id = ? order by id", (group_id,)
        ).fetchall()
        for row in rows:
            run_analysis(conn, row)
    return redirect(url_for("index", group=group_id))


# 将图片移动到目标分组。
@app.post("/images/move")
def move_images():
    image_ids = selected_image_ids()
    target_group_id = request.form.get("target_group_id", type=int)
    new_group_name = request.form.get("new_group_name", "").strip()
    if not image_ids:
        return redirect(request.referrer or url_for("index"))
    with db() as conn:
        if new_group_name:
            # 新名称可直接创建分组。
            target_group_id = get_or_create_group(conn, new_group_name)
        if target_group_id and conn.execute(
            "select 1 from image_groups where id = ?", (target_group_id,)
        ).fetchone():
            placeholders = ",".join("?" for _ in image_ids)
            conn.execute(
                f"update images set group_id = ? where id in ({placeholders})",
                (target_group_id, *image_ids),
            )
            for image_id in image_ids:
                log_action(conn, "move_group", str(target_group_id), image_id)
    return redirect(url_for("index", group=target_group_id) if target_group_id else url_for("index"))


# 修改图片分组名称。
@app.post("/groups/<int:group_id>/rename")
def rename_group(group_id: int):
    new_name = " ".join(request.form.get("name", "").strip().split())[:80]
    if new_name:
        with db() as conn:
            try:
                conn.execute("update image_groups set name = ? where id = ?", (new_name, group_id))
            except sqlite3.IntegrityError:
                pass
    return redirect(url_for("index", group=group_id))


# 删除分组及关联数据。
@app.post("/groups/<int:group_id>/delete")
def delete_group(group_id: int):
    with db() as conn:
        images = conn.execute(
            "select id, stored_name from images where group_id = ?", (group_id,)
        ).fetchall()
        image_ids = [row["id"] for row in images]
        if image_ids:
            # 先清关联表再删图片。
            placeholders = ",".join("?" for _ in image_ids)
            params = tuple(image_ids)
            conn.execute(f"delete from human_annotations where image_id in ({placeholders})", params)
            conn.execute(f"delete from review_tasks where image_id in ({placeholders})", params)
            conn.execute(f"delete from vlm_results where image_id in ({placeholders})", params)
            conn.execute(f"delete from audit_logs where image_id in ({placeholders})", params)
            conn.execute(f"delete from images where id in ({placeholders})", params)
        conn.execute("delete from image_groups where id = ?", (group_id,))
    for row in images:
        (IMAGE_DIR / Path(row["stored_name"]).name).unlink(missing_ok=True)
        for defect_type in ("crack", "corrosion"):
            mask_name, overlay_name = mask_output_names(row["stored_name"], defect_type)
            (MASK_DIR / mask_name).unlink(missing_ok=True)
            (MASK_DIR / overlay_name).unlink(missing_ok=True)
    return redirect(url_for("index"))


# 渲染人工复核队列。
@app.get("/review")
def review():
    with db() as conn:
        counts = dashboard_counts(conn)
        groups = fetch_groups(conn)
        images = fetch_images(conn, "review")
        sections = build_group_sections(groups, images)
    return render_template(
        "index.html",
        counts=counts,
        images=images,
        groups=groups,
        sections=sections,
        selected_group=None,
        active="review",
    )


# 保存人工复核结论。
@app.post("/annotate/<int:image_id>")
def annotate(image_id: int):
    payload = {
        "has_crack": request.form.get("has_crack", "uncertain"),
        "has_corrosion": request.form.get("has_corrosion", "uncertain"),
        "direction": request.form.get("direction", "uncertain"),
        "branching": request.form.get("branching", "uncertain"),
        "background_strength": request.form.get("background_strength", "medium"),
        "image_quality": request.form.get("image_quality", "normal"),
        "note": request.form.get("note", ""),
    }
    now = time.time()
    with db() as conn:
        conn.execute(
            """
            insert into human_annotations(
              image_id, has_crack, has_corrosion, direction, branching, background_strength,
              image_quality, note, created_at, updated_at
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(image_id) do update set
              has_crack = excluded.has_crack,
              has_corrosion = excluded.has_corrosion,
              direction = excluded.direction,
              branching = excluded.branching,
              background_strength = excluded.background_strength,
              image_quality = excluded.image_quality,
              note = excluded.note,
              updated_at = excluded.updated_at
            """,
            (
                image_id,
                payload["has_crack"],
                payload["has_corrosion"],
                payload["direction"],
                payload["branching"],
                payload["background_strength"],
                payload["image_quality"],
                payload["note"],
                now,
                now,
            ),
        )
        conn.execute("update images set status = 'annotated' where id = ?", (image_id,))
        conn.execute(
            "update review_tasks set status = 'done', updated_at = ? where image_id = ?",
            (now, image_id),
        )
        log_action(conn, "annotate", json.dumps(payload, ensure_ascii=False), image_id)
    return redirect(request.referrer or url_for("review"))


# 渲染识别评估指标。
@app.get("/metrics")
def metrics():
    with db() as conn:
        rows = conn.execute(
            f"""
            select i.id, r.has_crack, r.direction, r.branching, r.background_strength,
                   r.confidence, a.has_crack as human_has_crack, a.direction as human_direction,
                   a.branching as human_branching, a.background_strength as human_background
            from images i
            join ({latest_result_sql()}) r on r.image_id = i.id
            join human_annotations a on a.image_id = i.id
            """
        ).fetchall()
        counts = dashboard_counts(conn)
    stats = compute_metrics(rows)
    return render_template("metrics.html", counts=counts, stats=stats, rows=rows, active="metrics")


# 计算裂缝分类指标。
def compute_metrics(rows: list[sqlite3.Row]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"total": 0}
    tp = fp = tn = fn = 0
    direction_match = branching_match = background_match = 0
    for row in rows:
        pred = bool(row["has_crack"])
        truth = row["human_has_crack"] == "yes"
        # 对照人工标签构建矩阵。
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
        else:
            tn += 1
        direction_match += int(row["direction"] == row["human_direction"])
        branching_match += int(row["branching"] == row["human_branching"])
        background_match += int(row["background_strength"] == row["human_background"])
    return {
        "total": total,
        "accuracy": round((tp + tn) / total, 3),
        "precision": round(tp / max(tp + fp, 1), 3),
        "recall": round(tp / max(tp + fn, 1), 3),
        "false_positive_rate": round(fp / max(fp + tn, 1), 3),
        "direction_accuracy": round(direction_match / total, 3),
        "branching_accuracy": round(branching_match / total, 3),
        "background_accuracy": round(background_match / total, 3),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


# 返回原始图片文件。
@app.get("/images/<path:filename>")
def serve_image(filename: str):
    return send_from_directory(IMAGE_DIR, filename)


# 返回掩膜或叠加图。
@app.get("/masks/<path:filename>")
def serve_mask(filename: str):
    return send_from_directory(MASK_DIR, filename)


# 返回全部图片JSON。
@app.get("/api/images")
def api_images():
    with db() as conn:
        rows = fetch_images(conn)
    return jsonify([dict(row) for row in rows])


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "7860")), debug=False)
