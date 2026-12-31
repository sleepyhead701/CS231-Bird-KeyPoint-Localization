"""Demo Streamlit: định vị 15 bộ phận của chim bằng các checkpoint CNN.

Chạy từ gốc repo:  python -m streamlit run app.py
"""
import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch

from src.cnn.predict import decode, heatmap_pair, load_checkpoint, predict
from src.cnn.train import setup_device
from src.config import REPORT_CONFIGS, load_config
from src.data.dataset import FLIP_PARTS, PARTS, SIDE, SIZE, STRIDE, crop_geometry, landmarks, read_image, read_table
from src.data.transforms import normalize

ROOT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"
ZIP_NAME = "checkpoints_CNN_6_models.zip"
DEFAULT_MODEL = "plain_cnn_heatmap"
MODEL_INFO = {
    "plain_cnn_heatmap": ("CNN + Heatmap", "Ghép đặc trưng từ 4 khối CNN, dự đoán 15 heatmap 40 × 40"),
    "plain_cnn_regression": ("CNN + Tọa độ", "4 khối CNN, gộp trung bình rồi dự đoán 15 cặp (x, y)"),
    "convnext_sobel_heatmap": ("ConvNeXt-Tiny + Sobel", "Heatmap với nhánh cạnh Sobel"),
    "convnext_aug_heatmap": ("ConvNeXt-Tiny + aug", "Heatmap, biến thể thử augmentation"),
    "convnext_control_heatmap": ("ConvNeXt-Tiny đối chứng", "Heatmap, biến thể đối chứng"),
    "convnext_tiny_heatmap": ("ConvNeXt-Tiny", "Heatmap, mốc tham chiếu"),
    "efficientnet_b2_heatmap": ("EfficientNet-B2", "Heatmap, backbone nhỏ hơn"),
    "resnet18_heatmap": ("ResNet-18 heatmap", "Heatmap, backbone cơ bản"),
    "resnet18_crop_regression": ("ResNet-18 tọa độ", "Hồi quy trên vùng cắt quanh chim"),
    "resnet18_regression": ("ResNet-18 hồi quy", "Baseline: đoán thẳng tọa độ, không dùng khung và heatmap"),
}
PARTS_VI = ("lưng", "mỏ", "bụng", "ngực", "đỉnh đầu", "trán", "mắt trái", "chân trái",
            "cánh trái", "gáy", "mắt phải", "chân phải", "cánh phải", "đuôi", "họng")
PART_LABELS = [f"{i}. {name}" for i, name in enumerate(PARTS_VI, start=1)]
LEFT, RIGHT, MIDDLE = (30, 110, 255), (255, 120, 0), (225, 30, 70)
COLORS = [LEFT if p.startswith("left_") else RIGHT if p.startswith("right_") else MIDDLE for p in PARTS]
YELLOW, GREEN = (255, 200, 0), (20, 190, 70)
# Ảnh mẫu trong samples/ và khung (trái, trên, phải, dưới) đã khoanh sẵn.
SAMPLES = {
    "Sẻ nhà": ("house_finch.jpg", (86, 98, 372, 282)),
    "Bạc má": ("chickadee.jpg", (94, 60, 348, 312)),
    "Sẻ chàm": ("indigo_bunting.jpg", (124, 96, 314, 258)),
    "Bông lau": ("bulbul.jpg", (92, 114, 272, 498)),
    "Chim cổ đỏ": ("robin.jpg", (140, 55, 275, 262)),
    "Sẻ thông vàng": ("goldfinch.jpg", (55, 75, 427, 335)),
    "Chim lội suối": ("water_ouzel.jpg", (105, 70, 357, 335)),
    "Trảu": ("bee_eater.jpg", (60, 84, 240, 398)),
    "Choắt chân đỏ": ("redshank.jpg", (122, 58, 385, 215)),
    "Rẽ khoang": ("ruddy_turnstone.jpg", (188, 125, 323, 218)),
    "Jacamar": ("jacamar.jpg", (62, 20, 223, 465)),
    "Chim ruồi": ("hummingbird.jpg", (42, 78, 370, 245)),
    "Vẹt lorikeet": ("lorikeet.jpg", (22, 92, 357, 492)),
    "Giẻ cùi lam (bị cắt)": ("jay.jpg", (100, 22, 402, 371)),
    "Đại bàng bay (khó)": ("bald_eagle.jpg", (43, 156, 258, 444)),
}
# Streamlit cũ dùng use_container_width, bản mới dùng width="stretch".
FULL = ({"width": "stretch"} if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 50)
        else {"use_container_width": True})
TTA_LABELS = {"none": "Không: chạy 1 lần", "flip": "Lật: ảnh gốc + ảnh lật (2 lần)",
              "multiscale": "Lật + 3 tỉ lệ 0,9 / 1,0 / 1,1 (6 lần)"}
TTA_PASSES = {"none": 1, "flip": 2, "multiscale": 6}


def tta_modes(name):
    if name == "plain_cnn_regression":
        return ["none", "flip"]
    if name.endswith("_regression"):
        return ["none"]
    return list(TTA_LABELS)


def find_checkpoints():
    """Trả về {tên: (file, tên trong zip hoặc None)}; đọc được cả .pt rời lẫn file zip."""
    found = {}
    for path in (ROOT / "outputs/checkpoints" / ZIP_NAME, ROOT / ZIP_NAME, DOWNLOADS / ZIP_NAME):
        if path.is_file():
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if member.endswith((".pt", ".pth")) and not member.startswith("__MACOSX"):
                        found.setdefault(Path(member).stem, (str(path), member))
    folders = (ROOT / "outputs/checkpoints", DOWNLOADS / Path(ZIP_NAME).stem)
    for folder in folders:
        if folder.is_dir():
            for path in sorted(folder.rglob("*.pt")):
                if folder == ROOT / "outputs/checkpoints":
                    found[path.stem] = (str(path), None)
                else:
                    found.setdefault(path.stem, (str(path), None))
    # Prefer locally trained report checkpoints. Ignore outputs/*/smoke/ entirely.
    for filename in REPORT_CONFIGS:
        config = load_config(ROOT / "configs" / filename)
        path = config["checkpoint"]
        if path.is_file():
            found[config["model"]] = (str(path), None)
    return found


@st.cache_resource(max_entries=1, show_spinner="Đang nạp model...")
def get_model(path, member):
    device = setup_device()
    source = path
    if member:
        with zipfile.ZipFile(path) as archive:
            source = io.BytesIO(archive.read(member))
    model, saved = load_checkpoint(source, device, expected_name=Path(member or path).stem)
    return model, saved["config"]["name"], saved.get("val"), device


def make_crop(image, box, use_box=True):
    """Cắt ảnh như lúc train: vuông, cạnh 1,30 lần cạnh dài của khung, đưa về 160 x 160."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    row = SimpleNamespace(width=width, height=height, box_x=x0, box_y=y0, box_w=x1 - x0, box_h=y1 - y0)
    scale, offset = crop_geometry(row, use_box=use_box)
    matrix = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]], dtype=np.float32)
    return cv2.warpAffine(image, matrix, (SIZE, SIZE), borderValue=(128, 128, 128)), scale, offset


def locate(model, name, device, image, box, tta):
    """Tọa độ 15 điểm trên ảnh gốc, dùng đúng hàm predict của repo."""
    height, width = image.shape[:2]
    crop, scale, offset = make_crop(image, box, name != "resnet18_regression")
    xy = predict(model, name, crop[None], np.array([scale]), offset[None], device, tta=tta)[0]
    return np.clip(xy, 0, [width - 1, height - 1])


@torch.inference_mode()
def look_inside(model, device, crop, tta):
    """Các bước giữa của model heatmap; tọa độ tính trên crop 160 x 160."""
    x = normalize(crop[None], device)
    straight = model(x).float().flatten(2).softmax(-1).reshape(1, -1, SIDE, SIDE)
    mirrored = model(x.flip(-1)).float().flatten(2).softmax(-1).reshape(1, -1, SIDE, SIDE)
    if tta == "none":
        final = straight
    else:
        final = heatmap_pair(model, x, 1.0)
        if tta == "multiscale":
            final = (final + heatmap_pair(model, x, 0.9) + heatmap_pair(model, x, 1.1)) / 3
    mirror_xy = decode(mirrored)[0].cpu().numpy()
    restored = mirror_xy[list(FLIP_PARTS)].copy()
    restored[:, 0] = SIZE - 1 - restored[:, 0]
    return {"straight": decode(straight)[0].cpu().numpy(), "mirror": mirror_xy, "restored": restored,
            "heatmap": final[0].cpu().numpy()}


def draw(image, points=None, box=None, truth=None, radius=None, target=900, only=None, dot=1.0, numbers=True):
    """Vẽ khung vàng, điểm dự đoán (màu theo bên) và GT xanh lá kèm đường lệch."""
    factor = max(1.0, target / max(image.shape[:2]))
    canvas = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    unit = max(canvas.shape[:2]) / 900
    line = max(1, round(2 * unit))
    pixel = lambda p: tuple(int(round(float(v) * factor)) for v in p)
    if box is not None:
        cv2.rectangle(canvas, pixel(box[:2]), pixel(box[2:]), YELLOW, line + 1)
    if truth is not None:
        for i, point in enumerate(truth):
            if np.isfinite(point).all():
                cv2.circle(canvas, pixel(point), max(2, round(radius * factor)), GREEN, line, cv2.LINE_AA)
                cv2.drawMarker(canvas, pixel(point), GREEN, cv2.MARKER_CROSS, round(14 * unit), line)
                cv2.line(canvas, pixel(point), pixel(points[i]), (255, 255, 255), line, cv2.LINE_AA)
    for i, point in enumerate(points if points is not None else []):
        if only is not None and i not in only:
            continue
        center = pixel(point)
        cv2.circle(canvas, center, round(8 * unit * dot), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, round(6 * unit * dot), COLORS[i], -1, cv2.LINE_AA)
        if not numbers:
            continue
        place = (center[0] + round(9 * unit), center[1] - round(7 * unit))
        for color, thick in (((0, 0, 0), 5 * unit), ((255, 255, 255), 2 * unit)):
            cv2.putText(canvas, str(i + 1), place, cv2.FONT_HERSHEY_SIMPLEX, 0.75 * unit,
                        color, max(1, round(thick)), cv2.LINE_AA)
    return canvas


def overlay(crop, heat):
    """Phủ heatmap 40 x 40 lên crop; ô i của heatmap ứng với pixel 4i của crop."""
    big = cv2.warpAffine(heat.astype(np.float32), np.float32([[STRIDE, 0, 0], [0, STRIDE, 0]]), (SIZE, SIZE))
    level = np.uint8(255 * np.clip(big / max(float(big.max()), 1e-8), 0, 1))
    color = cv2.cvtColor(cv2.applyColorMap(level, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    weight = 0.65 * (level[..., None] / 255.0)
    return np.uint8(crop * (1 - weight) + color * weight)


def concentration(heatmap):
    """Phần khối lượng heatmap nằm trong vùng 5 x 5 quanh đỉnh."""
    values = []
    for heat in heatmap:
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        values.append(float(heat[max(0, y - 2):y + 3, max(0, x - 2):x + 3].sum() / max(heat.sum(), 1e-8)))
    return values


@st.cache_data(show_spinner=False)
def thumbnails(files):
    """Ảnh mẫu nguyên gốc, đệm về cùng khổ 4:3 để các ô thẳng hàng. Không chạy model ở đây."""
    return [np.array(ImageOps.pad(Image.open(ROOT / "samples" / f).convert("RGB"), (400, 300), color=(238, 240, 245)))
            for f in files]


@st.cache_resource(show_spinner="Đang nạp bộ tìm chim (lần đầu cần tải khoảng 75 MB)...")
def get_detector():
    from torchvision.models import detection
    weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    net = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval()
    return net, weights.meta["categories"].index("bird")


def find_bird(image, key):
    """Đặt khung bằng con chim có điểm cao nhất mà bộ dò vật thể COCO tìm được."""
    try:
        net, bird = get_detector()
        with torch.inference_mode():
            found = net([torch.from_numpy(image).permute(2, 0, 1).float() / 255])[0]
    except Exception as error:
        st.session_state["bird-note"] = (key, "error", f"Không chạy được bộ tìm chim: {error}")
        return
    keep = (found["labels"] == bird) & (found["scores"] >= 0.5)
    if not keep.any():
        st.session_state["bird-note"] = (key, "warning", "Không tìm thấy chim. Hãy tự kéo khung.")
        return
    height, width = image.shape[:2]
    x0, y0, x1, y1 = found["boxes"][keep][0].tolist()  # torchvision đã xếp điểm giảm dần
    st.session_state[f"x-{key}"] = (max(0, int(x0)), min(width, int(np.ceil(x1))))
    st.session_state[f"y-{key}"] = (max(0, int(y0)), min(height, int(np.ceil(y1))))
    more = f" Ảnh có {int(keep.sum())} con chim, app lấy con rõ nhất." if keep.sum() > 1 else ""
    st.session_state["bird-note"] = (key, "success", f"Đã tìm thấy chim, độ tin cậy {float(found['scores'][keep][0]):.0%}.{more}")


def find_data_dir():
    for folder in (ROOT / "data/raw", ROOT.parent, DOWNLOADS, DOWNLOADS / "mtd_cv"):
        if (folder / "train.csv").is_file() and (folder / "train").is_dir():
            return str(folder)
    return ""


@st.cache_data(show_spinner="Đang đọc train.csv...")
def load_labeled(folder):
    return read_table(Path(folder) / "train.csv")


@st.cache_data
def split_ids(name):
    return pd.read_csv(ROOT / "data/splits" / f"{name}.csv", dtype={"id": str}).id.tolist()


st.set_page_config(page_title="Định vị bộ phận chim", page_icon="🐦", layout="wide")
st.title("🐦 Định vị 15 bộ phận của chim")

checkpoints = find_checkpoints()
if not checkpoints:
    st.info("Cần trọng số để định vị điểm mốc. Nếu vừa clone repo, chạy lệnh sau từ thư mục dự án "
            "để lấy hai CNN có sẵn, rồi tải lại trang.")
    st.code("git restore --source=origin/demo-streamlit --worktree -- "
            "outputs/checkpoints/plain_cnn_regression.pt outputs/checkpoints/plain_cnn_heatmap.pt",
            language="bash")
    st.caption("Nếu dùng bản ZIP, chép các tệp .pt vào outputs/checkpoints/ hoặc huấn luyện theo README.")
    st.stop()

# ---------- Chọn model ----------
order = [n for n in MODEL_INFO if n in checkpoints] + sorted(set(checkpoints) - set(MODEL_INFO))
title_of = lambda n: MODEL_INFO.get(n, (n, ""))[0]
with st.sidebar:
    st.header("① Chọn model")
    chosen = st.radio("Model", order, index=order.index(DEFAULT_MODEL) if DEFAULT_MODEL in order else 0,
                      format_func=title_of, label_visibility="collapsed",
                      captions=[MODEL_INFO.get(n, ("", n))[1] for n in order])
    st.header("② Kiểu dự đoán (TTA)")
    modes = tta_modes(chosen)
    default_tta = "multiscale" if chosen == DEFAULT_MODEL else ("none" if chosen.endswith("_regression") else "flip")
    tta = st.radio("TTA", modes, index=modes.index(default_tta), format_func=TTA_LABELS.get,
                   label_visibility="collapsed", disabled=len(modes) == 1)

try:
    model, model_name, val_score, device = get_model(*checkpoints[chosen])
except Exception as error:
    st.error(f"Không nạp được checkpoint `{chosen}`: {error}")
    st.stop()
is_heatmap = model_name.endswith("_heatmap")
use_box = model_name != "resnet18_regression"

info = st.columns([2, 1, 1, 1])
info[0].metric("Model đang dùng", title_of(chosen))
info[1].metric("PCK validation", "không rõ" if val_score is None else f"{val_score:.2%}",
               help="Điểm lưu trong checkpoint lúc train, trên 878 ảnh validation. Không phải điểm của ảnh đang xem.")
info[2].metric("Tham số", f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} triệu")
info[3].metric("Thiết bị", device.type.upper())
if not use_box:
    st.info("Model hồi quy nhận toàn bộ ảnh và chạy 1 lần, nên khung và TTA không có tác dụng.")

# ---------- Đầu vào ----------
st.header("Đầu vào")
source = st.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên", "Bộ dữ liệu có GT"], horizontal=True)
image = box = truth = None
if source == "Ảnh mẫu":
    samples = {n: item for n, item in SAMPLES.items() if (ROOT / "samples" / item[0]).is_file()}
    if not samples:
        st.warning("Thiếu thư mục `samples/`.")
        st.stop()
    st.markdown("**Bước 1.** Chọn một ảnh:")
    picked = st.session_state.get("sample")
    items = list(zip(samples, thumbnails([item[0] for item in samples.values()])))
    for start in range(0, len(items), 5):
        for column, (name, thumb) in zip(st.columns(5), items[start:start + 5]):
            column.image(thumb, **FULL)
            column.button(("✔ " if name == picked else "") + name, key=f"pick-{name}",
                          type="primary" if name == picked else "secondary", **FULL,
                          on_click=st.session_state.__setitem__, args=("sample", name))
    if picked not in samples:
        st.stop()
    file, start_box = samples[picked]
    image_key = picked
    image = np.array(Image.open(ROOT / "samples" / file).convert("RGB"))
elif source == "Tải ảnh lên":
    upload = st.file_uploader("Chọn ảnh chim", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.stop()
    try:
        image = np.array(ImageOps.exif_transpose(Image.open(upload)).convert("RGB"))
    except OSError:
        st.error("Không đọc được ảnh này.")
        st.stop()
    image_key, start_box = upload.file_id, (0, 0, image.shape[1], image.shape[0])
else:
    folder = st.text_input("Thư mục chứa `train.csv` và `train/`", value=find_data_dir(),
                           placeholder=r"C:\duong_dan\toi\du_lieu").strip().strip('"')
    if not folder:
        st.info("Nhập đường dẫn bộ dữ liệu để lấy ảnh kèm khung và GT thật. Bộ dữ liệu không nằm trong repo GitHub.")
        st.stop()
    try:
        rows = load_labeled(folder)
        pick_split, pick_id = st.columns(2)
        split = pick_split.selectbox("Tập", ["test", "validation", "train"],
                                     help="Tập train là ảnh model đã học, điểm sẽ cao hơn thực tế.")
        known = set(rows.id)
        chosen_id = pick_id.selectbox("Mã ảnh", [i for i in split_ids(split) if i in known])
        record = rows[rows.id == chosen_id].reset_index(drop=True)
        row = next(record.itertuples(index=False))
        image = cv2.cvtColor(read_image(Path(folder) / "train", row), cv2.COLOR_BGR2RGB)
    except (OSError, ValueError, StopIteration) as error:
        st.error(f"Không đọc được bộ dữ liệu: {error}")
        st.stop()
    points, visible = landmarks(record)
    truth = np.where(visible[0][:, None], points[0], np.nan)
    box, image_key = (row.box_x, row.box_y, row.box_x + row.box_w, row.box_y + row.box_h), chosen_id

height, width = image.shape[:2]
if min(height, width) < 2:
    st.error("Ảnh quá nhỏ.")
    st.stop()
st.markdown("**Bước 2.** Xem khung, rồi bấm chạy:")
left, right = st.columns([3, 2])
if box is None:
    with right:
        for axis, limits in (("x", (start_box[0], start_box[2])), ("y", (start_box[1], start_box[3]))):
            st.session_state.setdefault(f"{axis}-{image_key}", limits)
        st.button("🔍 Tự tìm chim", on_click=find_bird, args=(image, image_key), **FULL)
        note = st.session_state.get("bird-note")
        if note and note[0] == image_key:
            getattr(st, note[1])(note[2])
        x0, x1 = st.slider("Trái – phải", 0, width, key=f"x-{image_key}")
        y0, y1 = st.slider("Trên – dưới", 0, height, key=f"y-{image_key}")
        st.caption("Khung nên ôm sát con chim, giống lúc train.")
    box = (x0, y0, x1, y1)
box_w, box_h = box[2] - box[0], box[3] - box[1]
if box_w < 2 or box_h < 2:
    st.warning("Khung quá nhỏ, hãy kéo rộng ra.")
    st.stop()
left.image(draw(image, box=box), **FULL)
left.caption(f"Đầu vào: ảnh {width} × {height} px và khung vàng.")
if right.button("▶ Chạy model", type="primary", key="run", **FULL):
    st.session_state["ran"] = image_key
if st.session_state.get("ran") != image_key:  # đổi ảnh thì phải bấm chạy lại
    st.stop()

# ---------- Tính toán ----------
crop, scale, offset = make_crop(image, box, use_box)
to_image = lambda p: np.clip((p - offset) / scale, 0, [width - 1, height - 1])
xy = locate(model, model_name, device, image, box, tta)
inside = look_inside(model, device, crop, tta) if is_heatmap else None
radius = 0.05 * max(box_w, box_h)

# ---------- Kết quả ----------
st.header("Đầu vào → Đầu ra" + (f": {picked}" if source == "Ảnh mẫu" else ""))
left, right = st.columns(2)
with left:
    st.markdown("**Đầu vào: ảnh + khung vàng (bbox)**")
    st.image(draw(image, box=box), **FULL)
    st.caption(f"Ảnh {width} × {height} px. Khung: x = {box[0]:.0f}, y = {box[1]:.0f}, "
               f"rộng = {box_w:.0f}, cao = {box_h:.0f}.")
with right:
    st.markdown("**Đầu ra: 15 điểm trên ảnh gốc**")
    st.image(draw(image, xy, box), **FULL)
    st.caption("🔵 bên trái · 🟠 bên phải · 🔴 ở giữa. Trái/phải tính theo cơ thể chim. "
               "Model luôn trả đủ 15 điểm, kể cả bộ phận bị khuất.")

st.markdown("**Chú thích số:** " + " · ".join(f"**{i}** {name}" for i, name in enumerate(PARTS_VI, start=1)))

tabs = st.tabs(["📋 Tọa độ", "🔬 Từng bước", "↔️ Lật ảnh", "🔥 Heatmap", "📏 Sai số so với GT", "🆚 So sánh model"])

with tabs[0]:
    table = pd.DataFrame({"Số": range(1, 16), "Bộ phận": PARTS_VI, "Nhãn": PARTS,
                          "x": xy[:, 0].round(1), "y": xy[:, 1].round(1)})
    if inside:
        table["Độ tập trung"] = np.round(concentration(inside["heatmap"]), 2)
    st.dataframe(table, hide_index=True, height=563, **FULL)
    if inside:
        st.caption("Độ tập trung: phần heatmap nằm sát quanh đỉnh. Thấp nghĩa là model phân vân, "
                   "hay gặp ở bộ phận bị khuất. Đây không phải xác suất đúng.")

with tabs[1]:
    a, b, c = st.columns(3)
    a.markdown("**1. Ảnh gốc và khung**")
    a.image(draw(image, box=box), **FULL)
    b.markdown(f"**2. Cắt vuông, đưa về {SIZE} × {SIZE}**")
    b.image(cv2.resize(crop, (640, 640), interpolation=cv2.INTER_NEAREST), **FULL)
    c.markdown("**3. Điểm trên ảnh cắt**")
    c.image(draw(crop, xy * scale + offset, target=640), **FULL)
    if is_heatmap:
        st.markdown(
            f"- **Cắt:** lấy vùng vuông cùng tâm khung, cạnh = 1,30 × {max(box_w, box_h):.0f} = "
            f"{1.3 * max(box_w, box_h):.0f} px. Phần tràn ra ngoài ảnh tô xám.\n"
            f"- **Vào model:** tensor `1 × 3 × {SIZE} × {SIZE}`, chuẩn hóa theo ImageNet.\n"
            f"- **Ra khỏi model:** `15 × {SIDE} × {SIDE}`, mỗi bộ phận một heatmap.\n"
            f"- **Lấy tọa độ:** trung bình có trọng số trong vùng 5 × 5 quanh đỉnh, nhân {STRIDE} ra pixel trên ảnh cắt.\n"
            f"- **Về ảnh gốc:** `x = (x_cắt − {offset[0]:.1f}) / {scale:.3f}`, `y = (y_cắt − {offset[1]:.1f}) / {scale:.3f}`.")
    elif use_box:
        channels = 512 if model_name == "resnet18_crop_regression" else 256
        st.markdown(
            f"- **Đầu vào** là vùng cắt quanh chim, cạnh bằng 1,30 lần cạnh dài của khung, đưa về {SIZE} × {SIZE} pixel.\n"
            f"- **Bộ trích đặc trưng** tạo lưới 5 × 5 × {channels}. Mạng lấy trung bình từng kênh để thu {channels} giá trị.\n"
            "- **Lớp tuyến tính** dự đoán 30 số cho 15 cặp tọa độ.\n"
            "- **Đổi về ảnh gốc** bằng cách trừ độ dịch của vùng cắt rồi chia cho tỉ lệ thu phóng."
        )
    else:
        st.markdown(f"- **Vào model:** cả ảnh, thu về `1 × 3 × {SIZE} × {SIZE}`, phần thừa tô xám.\n"
                    f"- **Ra khỏi model:** 30 số = 15 cặp (x, y).\n"
                    f"- **Về ảnh gốc:** chia cho tỉ lệ {scale:.3f}.")

with tabs[2]:
    if model_name == "plain_cnn_regression":
        if tta == "none":
            st.info("CNN đang chạy một lượt. Chọn Lật trong thanh bên để xem cách gộp hai bộ tọa độ.")
        else:
            st.markdown("Nhóm lật dự đoán thứ hai về hướng ban đầu, đổi bên mắt, chân và cánh, "
                        "rồi lấy trung bình từng cặp tọa độ.")
            pair = predict(model, model_name, np.stack([crop, crop[:, ::-1]]),
                           np.ones(2), np.zeros((2, 2)), device, tta="none")
            restored = pair[1, list(FLIP_PARTS)].copy()
            restored[:, 0] = SIZE - 1 - restored[:, 0]
            for col, title, points in zip(st.columns(3), ["Ảnh gốc", "Ảnh lật đã căn chỉnh", "Trung bình"],
                                          [pair[0], restored, xy * scale + offset]):
                col.markdown(f"**{title}**")
                col.image(draw(crop, points, target=640), **FULL)
    elif not inside:
        st.info("Model hồi quy không dùng lật ảnh.")
    else:
        st.markdown("Model chạy thêm trên ảnh lật ngang. Khi lật, mắt trái trông như mắt phải, nên phải "
                    "**lật tọa độ về** và **đổi nhãn trái ↔ phải** rồi mới gộp với kết quả ảnh gốc.")
        a, b, c = st.columns(3)
        a.markdown("**A. Đoán trên ảnh gốc**")
        a.image(draw(crop, inside["straight"], target=640), **FULL)
        b.markdown("**B. Đoán trên ảnh lật**")
        b.image(draw(crop[:, ::-1].copy(), inside["mirror"], target=640), **FULL)
        c.markdown("**C. Lật B về, đổi nhãn trái/phải**")
        c.image(draw(crop, inside["restored"], target=640), **FULL)
        first, second = to_image(inside["straight"]), to_image(inside["restored"])
        gap = np.linalg.norm(first - second, axis=1)
        st.dataframe(pd.DataFrame({
            "Bộ phận": PART_LABELS, "A: x": first[:, 0].round(1), "A: y": first[:, 1].round(1),
            "C: x": second[:, 0].round(1), "C: y": second[:, 1].round(1), "A và C lệch (px)": gap.round(1),
            "Kết quả x": xy[:, 0].round(1), "Kết quả y": xy[:, 1].round(1)}), hide_index=True, height=563, **FULL)
        st.caption({"none": "TTA đang tắt: kết quả chỉ lấy từ A.",
                    "flip": "Kết quả gộp heatmap của A và C rồi mới lấy đỉnh, nên không nhất thiết là trung bình hai tọa độ.",
                    "multiscale": "Kết quả gộp heatmap của A, C và hai tỉ lệ 0,9 / 1,1."}[tta]
                   + " A và C lệch nhiều nghĩa là model không chắc ở điểm đó.")

with tabs[3]:
    if not inside:
        st.info("Model hồi quy đoán thẳng tọa độ nên không có heatmap.")
    else:
        part = PART_LABELS.index(st.selectbox("Bộ phận", PART_LABELS, index=1))
        a, b = st.columns(2)
        a.markdown(f"**Heatmap của {PARTS_VI[part]}** (đỏ là cao nhất)")
        a.image(draw(overlay(crop, inside["heatmap"][part]), xy * scale + offset, target=640, only=[part]), **FULL)
        b.markdown("**Cả 15 heatmap**")
        tiles = []
        for i, heat in enumerate(inside["heatmap"]):
            tile = overlay(crop, heat)
            cv2.putText(tile, str(i + 1), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(tile, str(i + 1), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile)
        b.image(np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, 15, 5)]), **FULL)

with tabs[4]:
    if truth is None:
        st.markdown("Ảnh này không có GT sẵn. Bạn có thể **tự nhập** tọa độ đúng vào bảng (bỏ trống điểm bị khuất), "
                    "hoặc chọn nguồn **Bộ dữ liệu có GT** ở trên.")
        blank = pd.DataFrame({"Bộ phận": PART_LABELS, "GT x": np.full(15, np.nan), "GT y": np.full(15, np.nan)})
        edited = st.data_editor(blank, hide_index=True, disabled=["Bộ phận"], height=563,
                                key=f"gt-{image_key}", **FULL)
        truth = edited[["GT x", "GT y"]].to_numpy(dtype=float, copy=True)
        truth[~np.isfinite(truth).all(axis=1)] = np.nan
    seen = np.isfinite(truth).all(axis=1)
    if seen.any():
        error = np.linalg.norm(xy - truth, axis=1)
        good = error <= radius
        a, b, c = st.columns(3)
        a.metric("PCK@0,05 của ảnh này", f"{good[seen].mean():.1%}", help="Số điểm đúng / số điểm có GT")
        b.metric("Đúng / có GT", f"{good[seen].sum()} / {seen.sum()}")
        c.metric("Lệch trung bình", f"{error[seen].mean():.1f} px")
        a, b = st.columns(2)
        a.image(draw(image, xy, box, truth, radius, only=set(np.flatnonzero(seen))), **FULL)
        a.caption(f"Xanh lá: GT và vòng cho phép, bán kính 5% cạnh dài của khung = {radius:.1f} px. "
                  "Điểm nằm trong vòng là đúng. Đường trắng là độ lệch.")
        b.dataframe(pd.DataFrame({
            "Bộ phận": PART_LABELS, "GT x": truth[:, 0].round(1), "GT y": truth[:, 1].round(1),
            "Đoán x": xy[:, 0].round(1), "Đoán y": xy[:, 1].round(1), "Lệch (px)": error.round(1),
            "Kết luận": np.where(~seen, "không có GT", np.where(good, "✅ đúng", "❌ sai"))}),
            hide_index=True, height=563, **FULL)

with tabs[5]:
    st.markdown("Mỗi model dùng chế độ TTA đang chọn nếu có hỗ trợ. Các model còn lại chạy một lượt. "
                "Chọn một lượt để so sánh CNN tọa độ và CNN heatmap như trên slide.")
    if st.button("Chạy so sánh"):
        has_truth = np.isfinite(truth).all(axis=1)
        results, pictures = [], []
        progress = st.progress(0.0)
        for i, name in enumerate(order):
            try:
                other, other_name, other_val, _ = get_model(*checkpoints[name])
            except Exception as error:
                st.warning(f"Bỏ qua {title_of(name)}: {error}")
                continue
            other_tta = tta if tta in tta_modes(other_name) else "none"
            other_xy = locate(other, other_name, device, image, box, other_tta)
            line = {"Model": title_of(name), "Số lượt": TTA_PASSES[other_tta],
                    "PCK validation (%)": None if other_val is None else round(100 * other_val, 2),
                    "Lệch so với model đang chọn (px)": round(float(np.linalg.norm(other_xy - xy, axis=1).mean()), 1)}
            if has_truth.any():
                error = np.linalg.norm(other_xy - truth, axis=1)[has_truth]
                line["Đúng / có GT"] = f"{(error <= radius).sum()} / {has_truth.sum()}"
                line["Lệch so với GT (px)"] = round(float(error.mean()), 1)
            results.append(line)
            pictures.append((title_of(name), draw(image, other_xy, box, target=640)))
            progress.progress((i + 1) / len(order))
        progress.empty()
        st.dataframe(pd.DataFrame(results), hide_index=True, **FULL)
        columns = st.columns(3)
        for i, (name, picture) in enumerate(pictures):
            columns[i % 3].image(picture, caption=name, **FULL)
