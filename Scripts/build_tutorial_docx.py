# -*- coding: utf-8 -*-
"""生成「具身智能实验室」图文安装与操作教程 DOCX。"""
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = str(Path(__file__).resolve().parent.parent)
OUT = os.path.join(BASE, "软件", "EAI-Lab-Setup-v1.1", "教程.docx")
FIGDIR = os.path.join(BASE, ".build", "tutorial_figs")
os.makedirs(FIGDIR, exist_ok=True)

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)


def text(d, xy, s, size=22, fill="#1F2933", bold=False, anchor=None):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def round_rect(d, box, radius=14, fill="#FFFFFF", outline="#94A3B8", width=2):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


BG = "#F8FAFC"
BLUE = "#2563EB"
DARK = "#1F2933"
GREEN = "#16A34A"
AMBER = "#D97706"


def fig_folder():
    """图1 软件包文件夹结构"""
    w, h = 1320, 760
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    text(d, (40, 28), "图 1  软件包内容（解压后）", 30, DARK, True)
    round_rect(d, (40, 90, 1280, 720), 18, "#FFFFFF", "#CBD5E1", 3)
    text(d, (70, 120), "📁  EAI-Lab-Setup-v1.1", 30, BLUE, True)
    items = [
        ("setup.exe", "13.5 KB", "安装向导 · 双击运行", BLUE),
        ("payload.zip", "443 MB", "运行负载（Python + Godot + 后端）", AMBER),
        ("README.txt", "1 KB", "安装 / 运行 / 卸载说明", "#475569"),
        ("SHA256.txt", "461 B", "文件校验值", "#475569"),
    ]
    y = 190
    for name, sz, desc, c in items:
        d.line((95, y - 14, 95, y + 54), fill="#CBD5E1", width=3)
        d.line((95, y + 20, 140, y + 20), fill="#CBD5E1", width=3)
        round_rect(d, (150, y - 8, 1230, y + 50), 10, "#F1F5F9", "#E2E8F0", 1)
        text(d, (175, y + 4), name, 26, c, True)
        text(d, (520, y + 6), sz, 24, "#64748B")
        text(d, (700, y + 6), desc, 24, "#475569")
        y += 118
    path = os.path.join(FIGDIR, "fig1_folder.png")
    im.save(path)
    return path


def arrow(d, x1, y1, x2, y2, color=BLUE, width=4):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    L = 16
    for ang in (a + 2.6, a - 2.6):
        d.line((x2, y2, x2 + L * math.cos(ang), y2 + L * math.sin(ang)), fill=color, width=width)


def fig_install():
    """图2 安装向导流程"""
    w, h = 1320, 620
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    text(d, (40, 26), "图 2  安装流程", 30, DARK, True)
    steps = [
        ("1", "解压到本机磁盘", "不要直接在压缩包里运行", "#0EA5E9"),
        ("2", "双击 setup.exe", "无需管理员权限", BLUE),
        ("3", "选安装目录", "默认 %LOCALAPPDATA%\\Programs\\EAI-Lab", "#7C3AED"),
        ("4", "点「安装」", "等待约 1 GB 解压，1–8 分钟", AMBER),
        ("5", "完成", "可选择立即启动", GREEN),
    ]
    bx = [40, 292, 544, 796, 1048]
    for (num, title, sub, c), x in zip(steps, bx):
        round_rect(d, (x, 120, x + 220, 480), 16, "#FFFFFF", c, 3)
        d.ellipse((x + 78, 150, x + 142, 214), fill=c)
        text(d, (x + 110, 182), num, 32, "#FFFFFF", True, "mm")
        text(d, (x + 110, 260), title, 23, DARK, True, "ma")
        text(d, (x + 110, 320), sub, 18, "#64748B", False, "ma")
    for i in range(4):
        arrow(d, bx[i] + 224, 300, bx[i + 1] - 6, 300, "#94A3B8", 4)
    round_rect(d, (40, 520, 1268, 596), 12, "#FEF3C7", "#FCD34D", 2)
    text(d, (62, 542), "提示：首次运行如遇 SmartScreen，点「更多信息 → 仍要运行」。", 22, "#92400E")
    path = os.path.join(FIGDIR, "fig2_install.png")
    im.save(path)
    return path


def fig_start():
    """图3 启动与运行流程"""
    w, h = 1320, 560
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    text(d, (40, 26), "图 3  启动与运行", 30, DARK, True)
    nodes = [
        ("双击 start-lab.bat", "安装目录\\EAI-Lab\\ 下", BLUE),
        ("后台启动后端", "MuJoCo + FastAPI\n127.0.0.1:8765", "#7C3AED"),
        ("健康检查就绪", "最多等待 90 秒", AMBER),
        ("打开 Godot 客户端", "显示 ● 已连接 1.0", GREEN),
    ]
    bx = [40, 360, 680, 1000]
    for (title, sub, c), x in zip(nodes, bx):
        round_rect(d, (x, 120, x + 280, 420), 16, "#FFFFFF", c, 3)
        text(d, (x + 140, 190), title, 24, DARK, True, "ma")
        text(d, (x + 140, 280), sub, 19, "#64748B", False, "ma")
    for i in range(3):
        arrow(d, bx[i] + 284, 270, bx[i + 1] - 6, 270, "#94A3B8", 4)
    round_rect(d, (40, 460, 1280, 536), 12, "#DCFCE7", "#86EFAC", 2)
    text(d, (62, 482), "关闭客户端窗口时，后端会自动结束；日志见 Data\\logs\\backend.log。", 22, "#166534")
    path = os.path.join(FIGDIR, "fig3_start.png")
    im.save(path)
    return path


def fig_ui():
    """图4 客户端界面布局示意图"""
    w, h = 1320, 820
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    text(d, (40, 22), "图 4  客户端界面布局（示意）", 30, DARK, True)
    # 外框
    round_rect(d, (40, 80, 1280, 780), 14, "#FFFFFF", "#334155", 3)
    # 标题栏
    d.rounded_rectangle((40, 80, 1280, 140), radius=14, fill="#1E293B")
    d.rectangle((40, 110, 1280, 140), fill="#1E293B")
    text(d, (62, 100), "具身智能实验室  |  场景：basic  ● 已连接  FPS 60", 22, "#FFFFFF", True)
    # 工具栏
    d.rectangle((40, 140, 1280, 195), fill="#E2E8F0")
    text(d, (62, 156), "视角： 第三人称(1)  俯视(2)  自由(3)  腕部(4)   |   引导   演示动作", 20, "#334155")
    # 左侧 3D 视图
    round_rect(d, (60, 215, 700, 690), 10, "#0F172A", "#64748B", 2)
    text(d, (380, 430), "左侧：3D 实验室视图", 28, "#94A3B8", True, "mm")
    text(d, (380, 480), "机械臂 / 夹爪 / 实验台 / 物体", 20, "#64748B", False, "mm")
    text(d, (380, 530), "右键拖动旋转 · 滚轮缩放", 20, "#64748B", False, "mm")
    # 新手任务面板
    round_rect(d, (75, 230, 300, 360), 8, "#1E293B", "#475569", 2)
    text(d, (90, 245), "新手任务", 20, "#FBBF24", True)
    text(d, (90, 280), "✓ 动一次机械臂", 17, "#94A3B8")
    text(d, (90, 308), "□ 做一次 FK", 17, "#94A3B8")
    # 右侧标签页
    text(d, (720, 220), "右侧：11 个功能标签页", 22, DARK, True)
    tabs = ["机器人控制", "运动学", "轨迹规划", "RGB-D 视觉", "Python IDE", "示教", "训练", "…"]
    x, y = 720, 260
    for t in tabs:
        tw = 26 * len(t) + 34
        if x + tw > 1250:
            x, y = 720, y + 60
        round_rect(d, (x, y, x + tw, y + 44), 8, "#DBEAFE", "#93C5FD", 2)
        text(d, (x + 17, y + 10), t, 20, "#1E40AF")
        x += tw + 12
    round_rect(d, (720, 420, 1250, 660), 10, "#F8FAFC", "#CBD5E1", 2)
    text(d, (985, 540), "当前标签页内容（可滚动）", 22, "#64748B", False, "mm")
    # 状态栏
    d.rectangle((40, 700, 1280, 780), fill="#F1F5F9")
    d.line((40, 700, 1280, 700), fill="#CBD5E1", width=2)
    text(d, (62, 726), "● 已连接 1.0    仿真 12.3s    FPS 60    后端 368 MB · 49 线程", 20, "#334155")
    text(d, (62, 756), "空格暂停 · G 夹爪 · R 重置 · 方向键点动", 18, "#64748B")
    path = os.path.join(FIGDIR, "fig4_ui.png")
    im.save(path)
    return path


figs = [fig_folder(), fig_install(), fig_start(), fig_ui()]

# ---------- 构建 DOCX ----------
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()
sec = doc.sections[0]
sec.left_margin = Inches(0.9)
sec.right_margin = Inches(0.9)
sec.top_margin = Inches(0.85)
sec.bottom_margin = Inches(0.85)

# 正文默认字体（含中文 eastAsia）
normal = doc.styles["Normal"]
normal.font.name = "Microsoft YaHei"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

def set_cjk(run, name="Microsoft YaHei", size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)

def para(s="", size=11, bold=False, color=None, align=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(s)
    set_cjk(r, size=size, bold=bold, color=color)
    p.paragraph_format.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    return p

def heading(s, level=1):
    sizes = {0: 24, 1: 16, 2: 13}
    colors = {0: "1E3A8A", 1: "1E3A8A", 2: "334155"}
    p = doc.add_paragraph()
    r = p.add_run(s)
    set_cjk(r, size=sizes[level], bold=True, color=colors[level])
    p.paragraph_format.space_before = Pt(16 if level <= 1 else 10)
    p.paragraph_format.space_after = Pt(8)
    return p

def bullet(s, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_cjk(r, bold=True)
    r = p.add_run(s)
    set_cjk(r)
    p.paragraph_format.space_after = Pt(3)
    return p

def numbered(s):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(s)
    set_cjk(r)
    p.paragraph_format.space_after = Pt(3)
    return p

def add_figure(path, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(path, width=Inches(width))
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    return p

def note(s):
    p = doc.add_paragraph()
    r = p.add_run("提示  " + s)
    set_cjk(r, size=10, color="92400E")
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "FEF3C7")
    pPr.append(shd)
    p.paragraph_format.space_after = Pt(8)
    return p

def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(h)
        set_cjk(r, size=10, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(val))
            set_cjk(r, size=10)
    if widths:
        for row in t.rows:
            for i, wd in enumerate(widths):
                row.cells[i].width = Inches(wd)
    return t

# ===== 封面标题 =====
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("具身智能实验室")
set_cjk(r, size=28, bold=True, color="1E3A8A")
p.paragraph_format.space_before = Pt(40)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("安装与操作图文教程  ·  v1.1")
set_cjk(r, size=17, color="475569")
p.paragraph_format.space_after = Pt(6)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("适用：Windows 10 / 11（64 位）　｜　无需管理员权限　｜　完全本地运行")
set_cjk(r, size=11, color="64748B")
p.paragraph_format.space_after = Pt(18)

# ===== 一、软件包内容 =====
heading("一、软件包里有什么", 1)
para("本教程对应的最小安装包位于「软件\\EAI-Lab-Setup-v1.1」文件夹，共 4 个文件：")
add_figure(figs[0])
table(
    ["文件", "大小", "作用"],
    [
        ["setup.exe", "13.5 KB", "原生安装向导，双击即可安装"],
        ["payload.zip", "443 MB", "运行负载：Python 3.12 + Godot 4.7.2 + MuJoCo/PyTorch 后端"],
        ["README.txt", "1 KB", "简要安装与卸载说明"],
        ["SHA256.txt", "461 B", "校验值，用于确认文件未被损坏"],
    ],
    widths=[1.5, 1.0, 3.9],
)
note("安装包自带全部运行环境，不需要另外安装 Python、Godot 或 MuJoCo。")

# ===== 二、安装 =====
heading("二、安装步骤", 1)
add_figure(figs[1])
numbered("把整个「EAI-Lab-Setup-v1.1」文件夹解压到本地磁盘（不要在压缩包里直接双击）。")
numbered("进入文件夹，双击 setup.exe。无需管理员权限。")
numbered("在选择目录界面，按提示选择安装位置：直接回车用默认目录 %LOCALAPPDATA%\\Programs\\EAI-Lab，也可输入其它路径（如 D:\\EAI-Lab）。")
numbered("点击「安装」，等待解压完成。约 1 GB 文件，实测 1–8 分钟，取决于磁盘速度。")
numbered("完成后可勾选「立即启动」。安装目录下会生成 EAI-Lab\\start-lab.bat 等运行文件。")
note("若安装后移动了目录，需重新运行一次 setup.exe 以修正 Python 路径。")

# ===== 三、启动 =====
heading("三、启动与运行", 1)
add_figure(figs[2])
numbered("双击安装目录里的 start-lab.bat（路径：安装目录\\EAI-Lab\\start-lab.bat）。")
numbered("脚本先在后台启动 MuJoCo + FastAPI 后端（127.0.0.1:8765），并等待健康检查就绪，最多 90 秒。")
numbered("后端就绪后自动打开 Godot 3D 客户端，状态栏显示「● 已连接 1.0」表示连通成功。")
numbered("关闭客户端窗口时，后端会自动结束。若启动失败，查看 Data\\logs\\backend.log。")
note("首次启动约 25 秒内就绪。若提示 8765 端口被占用，关闭占用程序后重试。")

# ===== 四、界面 =====
heading("四、认识界面", 1)
add_figure(figs[3])
para("客户端窗口默认 1600×900，可整体缩放，分为四个区域：", bold=False)
bullet("左侧 3D 视图：显示机械臂、夹爪、实验台与物体；TCP 用绿色小球标记并留下绿色轨迹。右键拖动旋转，滚轮缩放。", bold_prefix="3D 视图　")
bullet("左上角「新手任务」面板：6 个入门目标，完成后实时打勾并提示下一步，可点「收起」。", bold_prefix="新手任务　")
bullet("右侧 11 个功能标签页：机器人控制、运动学、轨迹规划、RGB-D 视觉、Python IDE 等，全部通过与后端通信完成。", bold_prefix="功能标签页　")
bullet("底部状态栏：连接状态、仿真时间、FPS、后端资源占用，以及快捷键提示。", bold_prefix="状态栏　")

# ===== 五、快速上手 =====
heading("五、快速上手：第一个实验", 1)
numbered("启动后点「开始实验」关闭欢迎引导。")
numbered("点工具栏「演示动作」，让机械臂做一段可见的关节运动——完成「新手任务」第一项。")
numbered("切到「运动学」标签页，点「计算当前位姿 FK」，查看末端位置与姿态。")
numbered("切到「机器人控制」标签页，尝试「张开夹爪 / 闭合夹爪」，或拖动 J1–J6 滑块实时控制机械臂。")
numbered("切到「RGB-D 视觉」标签页，点「抓取 RGB-D 图像」，查看 RGB、深度图与检测结果。")
numbered("想系统学习时，按 F1 查看全部快捷键与操作说明。")

# ===== 六、快捷键 =====
heading("六、常用快捷键", 1)
table(
    ["按键", "功能", "按键", "功能"],
    [
        ["1 / 2 / 3 / 4", "第三人称 / 俯视 / 自由 / 腕部视角", "G", "夹爪开合"],
        ["空格", "暂停 / 恢复仿真", "R", "重置仿真"],
        ["↑ ↓ ← →", "末端 ±X / ±Y 移动 10 mm", "PageUp / PageDown", "末端 ±Z 移动 10 mm"],
        ["[ / ]", "J1 关节 ±2° 点动", "F1", "快捷键与操作说明"],
    ],
    widths=[1.6, 2.4, 1.6, 2.4],
)
note("在输入框里打字时快捷键不生效。方向键点动若失败不会弹窗，原因可在「机器人控制」页查看。")

# ===== 七、卸载 =====
heading("七、卸载", 1)
numbered("运行安装目录\\EAI-Lab\\uninstall.bat。")
note("卸载会删除 Data 目录（实验记录、示教、模型、回放）。需要保留请先备份。")

# ===== 八、常见问题 =====
heading("八、常见问题", 1)
table(
    ["现象", "解决办法"],
    [
        ["setup.exe 一闪而过", "把安装包放到本地磁盘（非网络盘/只读目录）；确认磁盘空间；可右键「以管理员身份运行」。"],
        ["SmartScreen 拦截", "未做代码签名属正常现象，点「更多信息 → 仍要运行」。"],
        ["后端 90 秒内未就绪", "查看 backend.log 与 backend.err.log；常见原因是 8765 端口被占用。"],
        ["3D 视图黑屏 / Vulkan 错误", "更新显卡驱动；或用兼容模式：Godot 可执行文件后加参数 --rendering-method gl_compatibility。"],
    ],
    widths=[2.0, 5.0],
)

para("")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("— 完 —")
set_cjk(r, size=10, color="94A3B8")

doc.save(OUT)
print("已生成:", OUT)
print("大小:", os.path.getsize(OUT), "bytes")
