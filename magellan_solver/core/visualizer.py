import re
from collections import defaultdict
from datetime import datetime
import json
import os
import ast
import sys
from typing import Any, Dict, List, Optional, Tuple


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _derive_svg_path_from_html(html_path: str) -> str:
    lower = str(html_path).lower()
    if lower.endswith(".html"):
        return str(html_path)[: -len(".html")] + ".svg"
    return str(html_path) + ".svg"


def _get_row_y(
    *,
    stages: List[int],
    stage: int,
    is_comm: bool = False,
    src_stage: Optional[int] = None,
    dst_stage: Optional[int] = None,
    top_margin: float,
    row_height: float,
    comm_row_height: float,
) -> float:
    """Match the JS getRowY() layout logic used in the HTML canvas."""
    current_y = float(top_margin)
    for i in range(len(stages)):
        if (not is_comm) and stages[i] == stage:
            return current_y
        current_y += float(row_height)
        if i < len(stages) - 1:
            stage_a = stages[i]
            stage_b = stages[i + 1]

            if is_comm and (src_stage is not None) and (dst_stage is not None):
                if src_stage == stage_a and dst_stage == stage_b:
                    return current_y
                current_y += float(comm_row_height)
                if src_stage == stage_b and dst_stage == stage_a:
                    return current_y
                current_y += float(comm_row_height)
            else:
                current_y += 2.0 * float(comm_row_height)
    return float(top_margin)


def _generate_pipeline_svg(
    *,
    comp_ops: Dict[str, Dict[str, Any]],
    comm_ops: Dict[str, Dict[str, Any]],
    delay_ops: Dict[str, Dict[str, Any]],
    stages: List[int],
) -> str:
    """Generate a standalone SVG that contains ONLY the pipeline blocks.

    Intentionally excludes:
    - Stage/Comm row labels text
    - Time axis + tick labels
    - Any other annotations (tooltips, paths text)

    It keeps the same row layout as the HTML visualization.
    """

    # Keep these consistent with generate_html() so the geometry matches.
    row_height = 40.0
    comm_row_height = 30.0
    left_margin = 120.0
    top_margin = 50.0

    min_time, max_time = _safe_time_range(comp_ops, comm_ops, delay_ops)
    time_range = float(max_time) - float(min_time)
    if time_range <= 0:
        time_range = 1.0

    # Match the JS baseWidth formula (only needed for mapping time->x).
    pixels_per_second = max(400.0, time_range * 33.0)
    base_width = float(left_margin) + float(pixels_per_second) + 100.0
    inner_width = max(1.0, base_width - float(left_margin) - 50.0)

    def time_to_x(t: float) -> float:
        return ((float(t) - float(min_time)) / float(time_range)) * float(inner_width)

    rects: List[Tuple[float, float, float, float, str, Optional[float]]] = []
    # tuple: (x, y, w, h, fill, fill_opacity)

    # Row separator dashed lines (requested for paper-quality exports).
    # Include:
    # - Stage row starts
    # - Comm row starts
    # This preserves the visual isolation between compute and communication rows.
    row_sep_ys: List[float] = []
    current_y = float(top_margin)
    for i in range(len(stages)):
        # Stage row separator.
        row_sep_ys.append(current_y)
        current_y += float(row_height)

        # Two comm rows between adjacent stages.
        if i < len(stages) - 1:
            row_sep_ys.append(current_y)  # stage -> next stage
            current_y += float(comm_row_height)
            row_sep_ys.append(current_y)  # next stage -> stage
            current_y += float(comm_row_height)

    # Delay blocks (drawn under comm in canvas, but for SVG order doesn't matter much).
    for op in delay_ops.values():
        start = _safe_float(op.get("start"))
        finish = _safe_float(op.get("finish"))
        src = op.get("src_stage")
        dst = op.get("dst_stage")
        if start is None or finish is None:
            continue
        try:
            src_i = int(src) if src is not None else None
            dst_i = int(dst) if dst is not None else None
        except Exception:
            src_i, dst_i = None, None
        if src_i is None or dst_i is None:
            continue
        x1 = time_to_x(start)
        x2 = time_to_x(finish)
        if x2 <= x1:
            continue
        y = _get_row_y(
            stages=stages,
            stage=src_i,
            is_comm=True,
            src_stage=src_i,
            dst_stage=dst_i,
            top_margin=top_margin,
            row_height=row_height,
            comm_row_height=comm_row_height,
        )
        rects.append((x1, y + 2.0, x2 - x1, comm_row_height - 5.0, "rgb(180,180,180)", 0.35))

    # Compute blocks.
    for op in comp_ops.values():
        start = _safe_float(op.get("start"))
        finish = _safe_float(op.get("finish"))
        stage = op.get("stage")
        if start is None or finish is None or stage is None:
            continue
        try:
            stage_i = int(stage)
        except Exception:
            continue
        x1 = time_to_x(start)
        x2 = time_to_x(finish)
        if x2 <= x1:
            continue
        y = _get_row_y(
            stages=stages,
            stage=stage_i,
            is_comm=False,
            top_margin=top_margin,
            row_height=row_height,
            comm_row_height=comm_row_height,
        )
        op_type = str(op.get("type", ""))
        fill = "#4285F4" if op_type == "F" else "#34A853"
        rects.append((x1, y + 2.0, x2 - x1, row_height - 5.0, fill, None))

    # Comm blocks.
    for op in comm_ops.values():
        start = _safe_float(op.get("start"))
        finish = _safe_float(op.get("finish"))
        src = op.get("src_stage")
        dst = op.get("dst_stage")
        if start is None or finish is None or src is None or dst is None:
            continue
        try:
            src_i = int(src)
            dst_i = int(dst)
        except Exception:
            continue
        x1 = time_to_x(start)
        x2 = time_to_x(finish)
        if x2 <= x1:
            continue
        y = _get_row_y(
            stages=stages,
            stage=src_i,
            is_comm=True,
            src_stage=src_i,
            dst_stage=dst_i,
            top_margin=top_margin,
            row_height=row_height,
            comm_row_height=comm_row_height,
        )
        op_type = str(op.get("type", ""))
        fill = "#A8D5FF" if op_type == "F" else "#A8E6CF"
        rects.append((x1, y + 2.0, x2 - x1, comm_row_height - 5.0, fill, None))

    if not rects:
        # Return a minimal valid SVG.
        return (
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1\" height=\"1\" viewBox=\"0 0 1 1\"/>\n"
        )

    # Crop to just the blocks (no left margin / labels / time axis area).
    min_x = min(x for x, _, w, _, _, _ in rects)
    max_x = max(x + w for x, _, w, _, _, _ in rects)
    min_y = min(y for _, y, _, h, _, _ in rects)
    max_y = max(y + h for _, y, _, h, _, _ in rects)

    # Ensure stage separator lines are included in the cropped view.
    if row_sep_ys:
        min_y = min(min_y, min(row_sep_ys))
        max_y = max(max_y, max(row_sep_ys))

    pad = 2.0
    view_x = max(0.0, min_x - pad)
    view_y = max(0.0, min_y - pad)
    view_w = max(1.0, (max_x - min_x) + 2.0 * pad)
    view_h = max(1.0, (max_y - min_y) + 2.0 * pad)

    # Shift so the cropped area starts at (0,0) in the output.
    shift_x = -view_x
    shift_y = -view_y

    parts: List[str] = []
    parts.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    parts.append(
        f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{view_w:.3f}\" height=\"{view_h:.3f}\" viewBox=\"0 0 {view_w:.3f} {view_h:.3f}\">"
    )

    # White background (keeps it readable on non-white pages).
    parts.append(f"<rect x=\"0\" y=\"0\" width=\"{view_w:.3f}\" height=\"{view_h:.3f}\" fill=\"#ffffff\"/>")

    # Row separators (dashed). Draw before blocks so blocks appear on top.
    dash = "4,4"
    stroke = "#d0d0d0"
    for y in row_sep_ys:
        yy = y + shift_y
        parts.append(
            f"<line x1=\"0\" y1=\"{yy:.3f}\" x2=\"{view_w:.3f}\" y2=\"{yy:.3f}\" "
            f"stroke=\"{stroke}\" stroke-width=\"1\" stroke-dasharray=\"{dash}\"/>"
        )

    for x, y, w, h, fill, fill_opacity in rects:
        xx = x + shift_x
        yy = y + shift_y
        if fill_opacity is None:
            parts.append(
                f"<rect x=\"{xx:.3f}\" y=\"{yy:.3f}\" width=\"{w:.3f}\" height=\"{h:.3f}\" fill=\"{fill}\" stroke=\"#ffffff\" stroke-width=\"1\"/>"
            )
        else:
            parts.append(
                f"<rect x=\"{xx:.3f}\" y=\"{yy:.3f}\" width=\"{w:.3f}\" height=\"{h:.3f}\" fill=\"{fill}\" fill-opacity=\"{fill_opacity:.3f}\" stroke=\"#ffffff\" stroke-width=\"1\"/>"
            )

    parts.append("</svg>")
    parts.append("")
    return "\n".join(parts)


def _safe_time_range(comp_ops, comm_ops, delay_ops):
    all_times = []
    for op in comp_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish'])
    for op in comm_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish'])
    for op in delay_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish'])
    min_time = min(all_times) if all_times else 0.0
    max_time = max(all_times) if all_times else 1.0
    if max_time <= min_time:
        max_time = min_time + 1.0
    return float(min_time), float(max_time)

def parse_log_file(log_content):
    """解析日志文件内容"""
    lines = log_content.strip().split('\n')
    
    # 存储所有操作
    comp_ops = defaultdict(dict)  # {name: {'start': time, 'finish': time}}
    comm_ops = defaultdict(dict)  # {name: {'start': time, 'finish': time, 'rates': [(time, rate)]}}
    delay_ops = defaultdict(dict)  # {name: {'start': time, 'finish': time}}
    
    # 记录所有stage
    stages = set()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 3:
            continue
            
        event_type = parts[0]
        op_name = parts[1]
        # 有些日志行时间在不同位置，尽量安全解析
        try:
            timestamp = float(parts[2])
        except Exception:
            # 跳过无法解析的行
            continue
        
        # 解析COMP操作
        if event_type == 'COMP_START':
            match = re.match(r'([FB])_(\d+)_(\d+)', op_name)
            if match:
                stage = int(match.group(3))
                stages.add(stage)
                comp_ops[op_name]['start'] = timestamp
                comp_ops[op_name]['type'] = match.group(1)
                comp_ops[op_name]['microbatch'] = int(match.group(2))
                comp_ops[op_name]['stage'] = stage
                
        elif event_type == 'COMP_FINISH':
            if op_name in comp_ops:
                comp_ops[op_name]['finish'] = timestamp
        
        # 解析COMM操作
        elif event_type == 'COMM_START':
            match = re.match(r'Comm_([FB])_(\d+)_(\d+)_(\d+)', op_name)
            if match:
                src_stage = int(match.group(3))
                dst_stage = int(match.group(4))
                stages.add(src_stage)
                stages.add(dst_stage)
                comm_ops[op_name]['start'] = timestamp
                comm_ops[op_name]['type'] = match.group(1)
                comm_ops[op_name]['microbatch'] = int(match.group(2))
                comm_ops[op_name]['src_stage'] = src_stage
                comm_ops[op_name]['dst_stage'] = dst_stage
                comm_ops[op_name]['rates'] = []
                
        elif event_type == 'COMM_FINISH':
            if op_name in comm_ops:
                comm_ops[op_name]['finish'] = timestamp
                
        elif event_type == 'COMM_RATE_CHANGE':
            if len(parts) >= 5:
                try:
                    rate = float(parts[4])
                    if op_name in comm_ops:
                        comm_ops[op_name]['rates'].append((timestamp, rate))
                except Exception:
                    pass
                
        # 解析DELAY操作（支持 Delay_* 以及 Notify_* 等自定义延迟）
        elif event_type == 'DELAY_START':
            # 无条件记录 start，保证任何 delay op 都能被统计/合并元信息。
            delay_ops[op_name]['start'] = timestamp

            match = re.match(r'Delay_([FB])_(\d+)_(\d+)_(\d+)', op_name)
            if match:
                src_stage = int(match.group(3))
                dst_stage = int(match.group(4))
                stages.add(src_stage)
                stages.add(dst_stage)
                delay_ops[op_name]['type'] = match.group(1)
                delay_ops[op_name]['microbatch'] = int(match.group(2))
                delay_ops[op_name]['src_stage'] = src_stage
                delay_ops[op_name]['dst_stage'] = dst_stage

        elif event_type == 'DELAY_FINISH':
            # 若缺少 START，也尽量保留 finish
            delay_ops[op_name]['finish'] = timestamp
        
        
        
        
    
    return comp_ops, comm_ops, delay_ops, sorted(stages)

def load_operations_file(ops_path):
    """
    从 operations.txt 读取 comm 的 path 信息。
    operations.txt 每行是一个 Python 字典的字符串（如 model_2_operation.py 生成的）。
    返回 dict: { op_name: entry_dict }
    """
    mapping = {}
    if not os.path.exists(ops_path):
        return mapping
    try:
        with open(ops_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 每行类似 "{'type': 'comm', 'name': 'Comm_F_0_1_2', ...}"
                try:
                    entry = ast.literal_eval(line)
                    if isinstance(entry, dict) and entry.get('type') in ('comm', 'delay'):
                        name = entry.get('name')
                        if name:
                            mapping[name] = entry
                except Exception:
                    # 忽略无法解析的行
                    continue
    except Exception:
        pass
    return mapping

def generate_html(comp_ops, comm_ops, delay_ops, stages):
    """生成HTML可视化页面"""
    
    # 找到时间范围
    all_times = []
    for op in comp_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish'])
    for op in comm_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish']) 
    for op in delay_ops.values():
        if 'start' in op:
            all_times.append(op['start'])
        if 'finish' in op:
            all_times.append(op['finish'])
    
    min_time = min(all_times) if all_times else 0
    max_time = max(all_times) if all_times else 1
    
    # 计算布局参数
    row_height = 40
    comm_row_height = 30
    # 修改：每对相邻 stage 之间有两行通信（双向）
    total_rows = len(stages) + 2 * (len(stages) - 1)  # stages + 2 * communication rows
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Pipeline Training Visualization</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        #container {{
            background: white;
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 20px;
            overflow: auto;
        }}
        #canvas {{
            border: 1px solid #ccc;
            cursor: move;
        }}
        #tooltip {{
            position: absolute;
            background: rgba(0, 0, 0, 0.8);
            color: white;
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 12px;
            pointer-events: none;
            display: none;
            white-space: pre-line;
            z-index: 1000;
            max-width: 300px;
        }}
        #controls {{
            margin-bottom: 15px;
        }}
        button {{
            margin-right: 10px;
            padding: 8px 15px;
            cursor: pointer;
            background: #4CAF50;
            color: white;
            border: none;
            border-radius: 4px;
        }}
        button:hover {{
            background: #45a049;
        }}
        #info {{
            margin-top: 10px;
            color: #666;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <h1>Pipeline Training Log Visualization</h1>
    <div id="controls">
        <button onclick="zoomIn()">放大 (+)</button>
        <button onclick="zoomOut()">缩小 (-)</button>
        <button onclick="resetView()">重置视图</button>
        <span id="info">使用鼠标滚轮缩放，拖动平移</span>
    </div>
    <div id="container">
        <canvas id="canvas"></canvas>
    </div>
    <div id="tooltip"></div>

    <script>
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const tooltip = document.getElementById('tooltip');
        
        // 数据
        const compOps = {json.dumps(dict(comp_ops))};
        const commOps = {json.dumps(dict(comm_ops))};
        const delayOps = {json.dumps(dict(delay_ops))}; // 新增
        const stages = {json.dumps(stages)};
        const minTime = {min_time};
        const maxTime = {max_time};
        
        // 视图参数
        const leftMargin = 120;
        const topMargin = 50;
        const rowHeight = {row_height};
        const commRowHeight = {comm_row_height};
        const timeRange = maxTime - minTime;
        // Horizontal scale (time -> pixels). The old factor (330) made blocks too wide
        // for longer pipelines; shrink by ~10x to make the full schedule easier to view.
        const pixelsPerSecond = Math.max(400, timeRange * 33);
        const baseWidth = leftMargin + pixelsPerSecond + 100;
        const baseHeight = {total_rows * (row_height + comm_row_height)};
        const minDisplayThreshold = 0.05;
        
        let scale = 1;
        let offsetX = 0;
        let offsetY = 0;
        
        // 拖动状态
        let isDragging = false;
        let lastX, lastY;
        
        function resizeCanvas() {{
            canvas.width = window.innerWidth - 80;
            canvas.height = window.innerHeight - 200;
            draw();
        }}
        
        function timeToX(time) {{
            const timeRange = maxTime - minTime;
            return leftMargin + ((time - minTime) / timeRange) * (baseWidth - leftMargin - 50);
        }}
        
        function getRowY(stage, isComm = false, srcStage = null, dstStage = null) {{
            let currentY = topMargin;
            
            for (let i = 0; i < stages.length; i++) {{
                // Stage 计算行
                if (!isComm && stages[i] === stage) {{
                    return currentY;
                }}
                currentY += rowHeight;
                
                // 通信行（两行：正向和反向）
                if (i < stages.length - 1) {{
                    const stageA = stages[i];
                    const stageB = stages[i + 1];
                    
                    if (isComm && srcStage !== null && dstStage !== null) {{
                        // 第一行: stageA -> stageB
                        if (srcStage === stageA && dstStage === stageB) {{
                            return currentY;
                        }}
                        currentY += commRowHeight;
                        
                        // 第二行: stageB -> stageA
                        if (srcStage === stageB && dstStage === stageA) {{
                            return currentY;
                        }}
                        currentY += commRowHeight;
                    }} else {{
                        // 如果不是查询通信行，跳过两行
                        currentY += 2 * commRowHeight;
                    }}
                }}
            }}
            
            return topMargin;
        }}
        
        function draw() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.save();
            ctx.translate(offsetX, offsetY);
            ctx.scale(scale, scale);
            
            // 绘制背景
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, baseWidth, baseHeight);
            
            // 绘制stage标签和分隔线
            ctx.font = '14px Arial';
            ctx.fillStyle = '#333';
            let currentY = topMargin;
            
            for (let i = 0; i < stages.length; i++) {{
                // 绘制 Stage 标签
                ctx.fillText('Stage ' + stages[i], 10, currentY + rowHeight / 2 + 5);
                ctx.strokeStyle = '#ddd';
                ctx.beginPath();
                ctx.moveTo(leftMargin, currentY);
                ctx.lineTo(baseWidth, currentY);
                ctx.stroke();
                currentY += rowHeight;
                
                // 绘制通信行（两行）
                if (i < stages.length - 1) {{
                    const stageA = stages[i];
                    const stageB = stages[i + 1];
                    
                    // 第一行：stageA -> stageB
                    ctx.fillStyle = '#999';
                    ctx.font = '11px Arial';
                    ctx.fillText('Comm ' + stageA + '→' + stageB, 10, currentY + commRowHeight / 2 + 3);
                    ctx.strokeStyle = '#f0f0f0';
                    ctx.beginPath();
                    ctx.moveTo(leftMargin, currentY);
                    ctx.lineTo(baseWidth, currentY);
                    ctx.stroke();
                    currentY += commRowHeight;
                    
                    // 第二行：stageB -> stageA
                    ctx.fillText('Comm ' + stageB + '→' + stageA, 10, currentY + commRowHeight / 2 + 3);
                    ctx.strokeStyle = '#f0f0f0';
                    ctx.beginPath();
                    ctx.moveTo(leftMargin, currentY);
                    ctx.lineTo(baseWidth, currentY);
                    ctx.stroke();
                    currentY += commRowHeight;
                }}
                
                ctx.fillStyle = '#333';
                ctx.font = '14px Arial';
            }}
            
            // 绘制时间轴
            ctx.strokeStyle = '#666';
            ctx.beginPath();
            ctx.moveTo(leftMargin, topMargin - 20);
            ctx.lineTo(baseWidth - 20, topMargin - 20);
            ctx.stroke();
            
            // 时间刻度
            const timeRange = maxTime - minTime;
            const numTicks = 10;
            ctx.font = '10px Arial';
            ctx.fillStyle = '#666';
            for (let i = 0; i <= numTicks; i++) {{
                const t = minTime + (timeRange * i / numTicks);
                const x = timeToX(t);
                ctx.beginPath();
                ctx.moveTo(x, topMargin - 20);
                ctx.lineTo(x, topMargin - 15);
                ctx.stroke();
                ctx.fillText(t.toFixed(3), x - 15, topMargin - 25);
            }}
            
            // 绘制DELAY操作（先绘制，置于底层）
            for (const [name, op] of Object.entries(delayOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y = getRowY(op.src_stage, true, op.src_stage, op.dst_stage);
                const height = commRowHeight - 5;
                // 颜色: 灰色且半透明，置底
                ctx.fillStyle = 'rgba(180,180,180,0.35)';
                ctx.fillRect(x1, y + 2, x2 - x1, height);
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1;
                ctx.strokeRect(x1, y + 2, x2 - x1, height);
            }}
            
            // 绘制COMP操作
            for (const [name, op] of Object.entries(compOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y = getRowY(op.stage);
                const height = rowHeight - 5;
                
                // 颜色: F=蓝色, B=绿色
                ctx.fillStyle = op.type === 'F' ? '#4285F4' : '#34A853';
                ctx.fillRect(x1, y + 2, x2 - x1, height);
                
                // 边框
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1;
                ctx.strokeRect(x1, y + 2, x2 - x1, height);
            }}
            
            // 绘制COMM操作（并尝试显示 path）
            for (const [name, op] of Object.entries(commOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y = getRowY(op.src_stage, true, op.src_stage, op.dst_stage);
                const height = commRowHeight - 5;
                
                // 颜色: F=浅蓝, B=浅绿
                ctx.fillStyle = op.type === 'F' ? '#A8D5FF' : '#A8E6CF';
                ctx.fillRect(x1, y + 2, x2 - x1, height);
                
                // 边框
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1;
                ctx.strokeRect(x1, y + 2, x2 - x1, height);
                
                // 若存在 path 信息，尝试在矩形内以简短文本展示
                if (op.path) {{
                    ctx.fillStyle = '#000';
                    ctx.font = '10px Arial';
                    const text = 'path: ' + op.path.join('→');
                    // 仅当宽度足够时绘制文字
                    const textWidth = ctx.measureText(text).width;
                    if ((x2 - x1) > textWidth + 8) {{
                        ctx.fillText(text, x1 + 4, y + 2 + 12);
                    }}
                }}
            }}
            
            ctx.restore();
        }}
        
        function screenToCanvas(screenX, screenY) {{
            const rect = canvas.getBoundingClientRect();
            const x = (screenX - rect.left - offsetX) / scale;
            const y = (screenY - rect.top - offsetY) / scale;
            return {{ x, y }};
        }}
        
        function findOperation(x, y) {{
            // 检查COMP操作
            for (const [name, op] of Object.entries(compOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y1 = getRowY(op.stage) + 2;
                const y2 = y1 + rowHeight - 5;
                
                if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {{
                    let info = `名称: ${{name}}\\n`;
                    info += `开始时间: ${{op.start.toFixed(6)}}\\n`;
                    info += `结束时间: ${{op.finish.toFixed(6)}}\\n`;
                    info += `持续时间: ${{(op.finish - op.start).toFixed(6)}}`;
                    return info;
                }}
            }}
            
            // 检查COMM操作
            for (const [name, op] of Object.entries(commOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y1 = getRowY(op.src_stage, true, op.src_stage, op.dst_stage) + 2;
                const y2 = y1 + commRowHeight - 5;
                
                if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {{
                    let info = `名称: ${{name}}\\n`;
                    info += `方向: Stage ${{op.src_stage}} → Stage ${{op.dst_stage}}\\n`;
                    info += `开始时间: ${{op.start.toFixed(6)}}\\n`;
                    info += `结束时间: ${{op.finish.toFixed(6)}}\\n`;
                    info += `持续时间: ${{(op.finish - op.start).toFixed(6)}}`;
                    if (op.rates && op.rates.length > 0) {{
                        info += '\\n速率变化:';
                        for (const [time, rate] of op.rates) {{
                            info += `\\n  时间 ${{time.toFixed(6)}}: ${{rate.toExponential(2)}}`;
                        }}
                    }}
                    if (op.path) {{
                        info += '\\n路径: ' + op.path.join(' → ');
                    }}
                    return info;
                }}
            }}
            // 检查DELAY操作（次要，位于 comm 下层，悬停无 comp/comm 时显示）
            for (const [name, op] of Object.entries(delayOps)) {{
                if (op.start === undefined || op.finish === undefined) continue;
                const x1 = timeToX(op.start);
                const x2 = timeToX(op.finish);
                const y1 = getRowY(op.src_stage, true, op.src_stage, op.dst_stage) + 2;
                const y2 = y1 + commRowHeight - 5;
                if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {{
                    let info = `名称: ${{name}}\\n`;
                    info += `方向: Stage ${{op.src_stage}} → Stage ${{op.dst_stage}}\\n`;
                    info += `开始时间: ${{op.start.toFixed(6)}}\\n`;
                    info += `结束时间: ${{op.finish.toFixed(6)}}\\n`;
                    info += `持续时间: ${{(op.finish - op.start).toFixed(6)}}`;
                    if (op.path) {{
                        info += '\\n路径: ' + op.path.join(' → ');
                    }}
                    return info;
                }}
            }}
            
            return null;
        }}
        
        canvas.addEventListener('mousemove', (e) => {{
            if (isDragging) {{
                offsetX += e.clientX - lastX;
                offsetY += e.clientY - lastY;
                lastX = e.clientX;
                lastY = e.clientY;
                draw();
                return;
            }}
            
            const pos = screenToCanvas(e.clientX, e.clientY);
            const info = findOperation(pos.x, pos.y);
            
            if (info) {{
                tooltip.style.display = 'block';
                tooltip.style.left = (e.clientX + 15) + 'px';
                tooltip.style.top = (e.clientY + 15) + 'px';
                tooltip.textContent = info;
            }} else {{
                tooltip.style.display = 'none';
            }}
        }});
        
        canvas.addEventListener('mousedown', (e) => {{
            isDragging = true;
            lastX = e.clientX;
            lastY = e.clientY;
            canvas.style.cursor = 'grabbing';
        }});
        
        canvas.addEventListener('mouseup', () => {{
            isDragging = false;
            canvas.style.cursor = 'move';
        }});
        
        canvas.addEventListener('mouseleave', () => {{
            isDragging = false;
            canvas.style.cursor = 'move';
            tooltip.style.display = 'none';
        }});
        
        canvas.addEventListener('wheel', (e) => {{
            e.preventDefault();
            const delta = e.deltaY > 0 ? 0.9 : 1.1;
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;
            
            const oldScale = scale;
            scale *= delta;
            scale = Math.max(0.1, Math.min(scale, 10));
            
            offsetX = mouseX - (mouseX - offsetX) * (scale / oldScale);
            offsetY = mouseY - (mouseY - offsetY) * (scale / oldScale);
            
            draw();
        }});
        
        function zoomIn() {{
            scale *= 1.2;
            scale = Math.min(scale, 10);
            draw();
        }}
        
        function zoomOut() {{
            scale *= 0.8;
            scale = Math.max(scale, 0.1);
            draw();
        }}
        
        function resetView() {{
            scale = 1;
            offsetX = 0;
            offsetY = 0;
            draw();
        }}
        
        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();
    </script>
</body>
</html>"""
    
    return html


def visualize_log_png(log_file_path, output_png_path='pipeline_visualization.png'):
    """读取日志文件并生成 PNG 可视化（类似 HTML，但不显示每个块上的文字标注）。

    依赖 matplotlib；若环境缺少 matplotlib，会抛异常。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection

    with open(log_file_path, 'r') as f:
        log_content = f.read()

    comp_ops, comm_ops, delay_ops, stages = parse_log_file(log_content)
    if not stages:
        raise ValueError('no stages found in visual.log')

    # merge operations.txt path info (same as visualize_log for HTML)
    ops_dir = os.path.dirname(log_file_path)
    ops_path = os.path.join(ops_dir, 'operations.txt')
    ops_map = load_operations_file(ops_path)
    for cname, entry in ops_map.items():
        path = entry.get('path') if isinstance(entry, dict) else None
        if cname in comm_ops:
            if path is not None:
                comm_ops[cname]['path'] = path
        elif cname in delay_ops:
            if path is not None:
                delay_ops[cname]['path'] = path
            if isinstance(entry, dict):
                for k in ('type', 'microbatch', 'src_stage', 'dst_stage', 'src', 'dst'):
                    if k in entry and k not in delay_ops[cname]:
                        delay_ops[cname][k] = entry[k]
        else:
            # ignore entries that don't appear in visual.log
            pass

    min_time, max_time = _safe_time_range(comp_ops, comm_ops, delay_ops)
    time_range = max_time - min_time

    # 行布局：stage0, comm0->1, comm1->0, stage1, ..., stageN-1
    n = len(stages)
    total_rows = n + 2 * (n - 1)
    row_h = 1.0
    gap = 0.25
    height = total_rows * (row_h + gap) + 1.0

    # 画布大小：宽随时间范围略放大，高随行数放大
    fig_w = max(12.0, min(28.0, 8.0 + time_range * 0.4))
    fig_h = max(4.5, min(22.0, 0.55 * total_rows))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)

    stage_to_idx = {int(s): i for i, s in enumerate(stages)}

    def _row_y(row_idx: int) -> float:
        # top-down
        return float(total_rows - 1 - row_idx) * (row_h + gap)

    patches = []
    colors = []

    # 配色（按你的要求）：
    # - 前向通信：深蓝；后向通信：深绿
    # - 前向计算：浅蓝；后向计算：浅绿
    # - delay：灰色（保持）
    color_comp_f = '#A6CEE3'   # light blue
    color_comp_b = '#B2DF8A'   # light green
    color_comm_f = '#1F78B4'   # deep blue
    color_comm_b = '#33A02C'   # deep green
    color_delay = '#B0B0B0'

    # COMP bars
    for op in comp_ops.values():
        if 'start' not in op or 'finish' not in op:
            continue
        st = float(op['start'])
        ft = float(op['finish'])
        if ft <= st:
            continue
        stage = int(op.get('stage', -1))
        if stage not in stage_to_idx:
            continue
        i = stage_to_idx[stage]
        row_idx = i * 3
        y = _row_y(row_idx)
        patches.append(Rectangle((st, y), ft - st, row_h))
        colors.append(color_comp_f if op.get('type') == 'F' else color_comp_b)

    # COMM/DELAY bars: only handle adjacent stage pairs to match the layout
    def _comm_row_idx(src: int, dst: int) -> int:
        src = int(src)
        dst = int(dst)
        if src + 1 == dst:
            # forward i->i+1 occupies row i*3+1
            i = stage_to_idx.get(src)
            return i * 3 + 1 if i is not None else -1
        if src - 1 == dst:
            # backward i+1->i occupies row i*3+2 where i=dst
            i = stage_to_idx.get(dst)
            return i * 3 + 2 if i is not None else -1
        return -1

    # collect one path label per comm row (avoid per-block labels)
    row_to_path_str = {}

    def _path_to_str(path_obj) -> str:
        if path_obj is None:
            return ''
        # common forms: list of nodes/links/tuples
        if isinstance(path_obj, (list, tuple)):
            items = []
            for x in path_obj:
                if isinstance(x, (list, tuple)):
                    items.append("(" + ",".join(str(i) for i in x) + ")")
                else:
                    items.append(str(x))
            if len(items) <= 8:
                return " -> ".join(items)
            return " -> ".join(items[:4] + ["..."] + items[-3:])
        return str(path_obj)

    for op in comm_ops.values():
        if 'start' not in op or 'finish' not in op:
            continue
        st = float(op['start'])
        ft = float(op['finish'])
        if ft <= st:
            continue
        row_idx = _comm_row_idx(int(op.get('src_stage', -1)), int(op.get('dst_stage', -1)))
        if row_idx < 0:
            continue
        y = _row_y(row_idx)
        patches.append(Rectangle((st, y), ft - st, row_h))
        colors.append(color_comm_f if op.get('type') == 'F' else color_comm_b)

        if row_idx not in row_to_path_str:
            p = _path_to_str(op.get('path'))
            if p:
                row_to_path_str[row_idx] = p

    for op in delay_ops.values():
        if 'start' not in op or 'finish' not in op:
            continue
        st = float(op['start'])
        ft = float(op['finish'])
        if ft <= st:
            continue
        row_idx = _comm_row_idx(int(op.get('src_stage', -1)), int(op.get('dst_stage', -1)))
        if row_idx < 0:
            continue
        y = _row_y(row_idx) + row_h * 0.15
        patches.append(Rectangle((st, y), ft - st, row_h * 0.7))
        colors.append(color_delay)

        if row_idx not in row_to_path_str:
            p = _path_to_str(op.get('path'))
            if p:
                row_to_path_str[row_idx] = p

    coll = PatchCollection(patches, facecolor=colors, edgecolor='none', alpha=0.95)
    ax.add_collection(coll)

    # y labels
    yticks = []
    ylabels = []
    for i, stage in enumerate(stages):
        row_idx = i * 3
        yticks.append(_row_y(row_idx) + row_h / 2)
        ylabels.append(f"Stage {int(stage)}")
        if i < len(stages) - 1:
            yticks.append(_row_y(row_idx + 1) + row_h / 2)
            ylabels.append(f"Comm {int(stage)}→{int(stages[i+1])}")
            yticks.append(_row_y(row_idx + 2) + row_h / 2)
            ylabels.append(f"Comm {int(stages[i+1])}→{int(stage)}")

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)

    ax.set_xlim(min_time, max_time)
    ax.set_ylim(-0.5, height)
    ax.set_xlabel('Time (s)')
    ax.grid(True, axis='x', linestyle='--', linewidth=0.5, alpha=0.35)
    ax.set_title('Pipeline Training Visualization (PNG)')

    # path labels at middle of each comm row
    x_center = min_time + 0.5 * (max_time - min_time)
    for row_idx, pstr in row_to_path_str.items():
        y = _row_y(int(row_idx)) + row_h / 2
        ax.text(
            x_center,
            y,
            pstr,
            ha='center',
            va='center',
            fontsize=15,
            color='#222222',
            alpha=0.9,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.6),
            clip_on=True,
        )

    plt.tight_layout()
    fig.savefig(output_png_path, bbox_inches='tight')
    plt.close(fig)

    print(f"PNG 可视化已生成: {output_png_path}")
    return output_png_path

# 主函数
def visualize_log(log_file_path, output_html_path='pipeline_visualization.html'):
    """
    读取日志文件并生成HTML可视化
    
    参数:
        log_file_path: 日志文件路径
        output_html_path: 输出HTML文件路径
    """
    # 读取日志文件
    with open(log_file_path, 'r') as f:
        log_content = f.read()
    
    # 解析日志
    comp_ops, comm_ops, delay_ops, stages = parse_log_file(log_content)
    
    # 尝试从同一目录读取 operations.txt，以补充 comm path 信息
    ops_dir = os.path.dirname(log_file_path)
    ops_path = os.path.join(ops_dir, 'operations.txt')
    ops_map = load_operations_file(ops_path)
    # 将 path 信息合并到 comm_ops
    for cname, entry in ops_map.items():
        path = entry.get('path') if isinstance(entry, dict) else None
        if cname in comm_ops:
            if path is not None:
                comm_ops[cname]['path'] = path
        elif cname in delay_ops:
            if path is not None:
                delay_ops[cname]['path'] = path
            # 尝试补齐 delay 的元信息（对 Notify_* 之类的延迟很重要）
            if isinstance(entry, dict):
                for k in ('type', 'microbatch', 'src_stage', 'dst_stage', 'src', 'dst'):
                    if k in entry and k not in delay_ops[cname]:
                        delay_ops[cname][k] = entry[k]
        else:
            # 如果 visual.log 中没有该 comm 的时间信息，也可以把 path 暂存（方便后续扩展）
            if path is not None:
                comm_ops[cname]['path'] = path
    
    # 生成HTML
    html_content = generate_html(comp_ops, comm_ops, delay_ops, stages)
    
    # 保存HTML文件
    with open(output_html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    # Also export a label-free pipeline SVG (blocks only) alongside the HTML.
    # This is useful for papers/slides where texts/annotations are unwanted.
    try:
        svg_path = _derive_svg_path_from_html(str(output_html_path))
        svg_content = _generate_pipeline_svg(
            comp_ops=dict(comp_ops),
            comm_ops=dict(comm_ops),
            delay_ops=dict(delay_ops),
            stages=list(stages),
        )
        with open(svg_path, 'w', encoding='utf-8') as f:
            f.write(svg_content)
        print(f"SVG 已生成(仅流水线块): {svg_path}")
    except Exception as e:
        print(f"[warn] failed to export pipeline SVG ({e})", file=sys.stderr)
    
    print(f"可视化已生成: {output_html_path}")
    print(f"共找到 {len(comp_ops)} 个计算操作和 {len(comm_ops)} 个通信操作和 {len(delay_ops)} 个延迟操作")
    print(f"Stage 数量: {len(stages)}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Render a MAGELLAN visual.log file to HTML or PNG.")
    ap.add_argument("log_file", help="Path to input visual.log file.")
    ap.add_argument(
        "--out",
        default="pipeline_visualization.html",
        help="Output path (.html or .png; default: pipeline_visualization.html).",
    )
    cli_args = ap.parse_args()
    if str(cli_args.out).lower().endswith(".png"):
        visualize_log_png(cli_args.log_file, cli_args.out)
    else:
        visualize_log(cli_args.log_file, cli_args.out)
