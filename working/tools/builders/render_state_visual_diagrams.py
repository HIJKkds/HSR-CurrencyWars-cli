# -*- coding: utf-8 -*-
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[2]
out_dir = str(ROOT_DIR / "docs" / "state_diagrams")

def _load_font(size: int):
    for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", "arial.ttf"):
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None

font_title = _load_font(26)
font_label = _load_font(19)
font_small = _load_font(14)
font_huge = _load_font(34)

def render_state_ui(state_id, state_name, subtitle, elements, key_features):
    w, h = 1280, 720
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        v = int(22 + (y / h) * 18)
        img[y, :] = [v + 8, v + 2, v]

    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)

    # 顶部标题栏
    draw.rectangle([0, 0, w, 64], fill=(20, 26, 38))
    draw.line([0, 64, w, 64], fill=(70, 95, 130), width=2)
    draw.text((25, 16), f"【状态画面特征】State ID: {state_id} - {state_name}", font=font_title, fill=(240, 210, 110))
    draw.text((w - 480, 22), f"多模态拓扑模式: {subtitle}", font=font_small, fill=(160, 190, 220))

    # 关键特征浮动标签
    draw.rectangle([25, 75, w - 25, 115], fill=(30, 38, 52))
    feat_text = " | ".join(key_features)
    draw.text((35, 83), f"💡 识别核心指纹: {feat_text}", font=font_small, fill=(120, 220, 180))

    # 绘制各 UI 元素框
    for el in elements:
        box = el["box"]
        color = el.get("color", (70, 150, 230))
        bg_color = el.get("bg_color", (32, 42, 60))
        label = el.get("label", "")
        sub_text = el.get("sub_text", "")
        cls_name = el.get("cls_name", "")

        draw.rectangle(box, fill=bg_color, outline=color, width=2)
        if cls_name:
            draw.rectangle([box[0], box[1], box[0] + len(cls_name)*11 + 14, box[1] + 20], fill=color)
            draw.text((box[0] + 4, box[1] + 2), cls_name, font=font_small, fill=(255, 255, 255))

        if label:
            draw.text((box[0] + 12, box[1] + 30), label, font=font_label, fill=(255, 240, 200))
        if sub_text:
            lines = sub_text.split("\n")
            cur_y = box[1] + 62
            for line in lines:
                draw.text((box[0] + 12, cur_y), line, font=font_small, fill=(190, 205, 225))
                cur_y += 20

    out_file = os.path.join(out_dir, f"state_ui_{state_id}.png")
    pil_img.save(out_file)
    print(f"Generated: {out_file}")



def generate_all_diagrams():
    os.makedirs(out_dir, exist_ok=True)
    # 1. lobby
    render_state_ui(
        "lobby", "活动大厅入场", "大厅独立场景 (绝对排他)",
        [
            {"box": [860, 580, 1200, 660], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "开始「货币战争」/ 开始对局", "sub_text": "YOLO: btn_battle (1~2个) | OCR 明确大厅关键词"},
            {"box": [860, 490, 1200, 560], "color": (100, 160, 240), "bg_color": (30, 45, 65), "cls_name": "btn_battle", "label": "选择难度 / 进入标准博弈", "sub_text": "二级模式选择确认"},
            {"box": [60, 150, 500, 450], "color": (80, 100, 130), "bg_color": (25, 30, 40), "label": "活动海报 / 晋升等级 / 创业指南", "sub_text": "OCR 出现海报文本，且绝对无任何棋盘格子"}
        ],
        ["必需检测: btn_battle (1~2个)", "排他一票否决: 严禁出现 slot_front, slot_bench, num_gold, num_pop", "OCR 命中: 开始「货币战争」/ 开始挑战"]
    )
    
    # 2. env_select
    render_state_ui(
        "env_select", "开局投资环境三选一", "triple_cards (3选1大卡牌)",
        [
            {"box": [100, 180, 420, 550], "color": (140, 100, 230), "bg_color": (40, 30, 60), "cls_name": "slot_shop", "label": "投资环境 A (T0/T1/T2)", "sub_text": "如: 星徽邀请·开拓银轨 / 贵族时代"},
            {"box": [480, 180, 800, 550], "color": (140, 100, 230), "bg_color": (40, 30, 60), "cls_name": "slot_shop", "label": "投资环境 B (T0/T1/T2)", "sub_text": "如: 扑满狂欢 / 概念股 / 减负利好"},
            {"box": [860, 180, 1180, 550], "color": (140, 100, 230), "bg_color": (40, 30, 60), "cls_name": "slot_shop", "label": "投资环境 C (T0/T1/T2)", "sub_text": "环境知识库打分最高者优先选定"},
            {"box": [570, 580, 710, 635], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "刷新环境 (1个)", "sub_text": "全低评级时按1次"},
            {"box": [1040, 620, 1220, 680], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "确认按钮", "sub_text": "选中卡牌后再确认"}
        ],
        ["布局: 3 张大卡牌居中水平排列", "核心特征(准则7): 严格只有 1 个 btn_refresh 按钮 (有>=2个则排除归为策略)", "排他: 无备战席 slot_bench, 无人口 num_pop"]
    )
    
    # 3. strategy_select
    render_state_ui(
        "strategy_select", "投资策略三选一 (1-3, 2-2, 3-2)", "triple_cards (3选1大卡牌)",
        [
            {"box": [100, 180, 420, 550], "color": (240, 180, 60), "bg_color": (55, 45, 25), "cls_name": "slot_shop", "label": "投资策略 A", "sub_text": "核心羁绊联动加成 (+30分)"},
            {"box": [480, 180, 800, 550], "color": (240, 180, 60), "bg_color": (55, 45, 25), "cls_name": "slot_shop", "label": "投资策略 B", "sub_text": "在场主C角色加成 (+25分)"},
            {"box": [860, 180, 1180, 550], "color": (240, 180, 60), "bg_color": (55, 45, 25), "cls_name": "slot_shop", "label": "投资策略 C", "sub_text": "经济利息滚雪球加成 (+10分)"},
            {"box": [200, 580, 320, 635], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "刷新 1", "sub_text": "独立刷新"},
            {"box": [580, 580, 700, 635], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "刷新 2", "sub_text": "独立刷新"},
            {"box": [960, 580, 1080, 635], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "刷新 3", "sub_text": "独立刷新"},
            {"box": [1040, 640, 1220, 695], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "确认出战", "sub_text": "推进至战斗节点"}
        ],
        ["布局: 3 张大卡牌水平排列", "核心特征(准则7): 检出 3 个刷新按钮 btn_refresh (第一轮不满意全部按一遍)", "排他: 无棋盘格子与备战席"]
    )
    
    # 4. supply
    render_state_ui(
        "supply", "补给节点(5选1)", "quintuple_cards (5选1角色/装备)",
        [
            {"box": [50, 180, 250, 520], "color": (90, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_shop", "label": "卡牌 1 (角色/装)", "sub_text": "主羁绊角色优先"},
            {"box": [290, 180, 490, 520], "color": (90, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_shop", "label": "卡牌 2 (前排角色)", "sub_text": "前排承伤角色权重提高"},
            {"box": [530, 180, 730, 520], "color": (90, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_shop", "label": "卡牌 3 (装备散件)", "sub_text": "直合进阶装优先"},
            {"box": [770, 180, 970, 520], "color": (90, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_shop", "label": "卡牌 4 (次羁绊)", "sub_text": "次级羁绊优选"},
            {"box": [1010, 180, 1210, 520], "color": (90, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_shop", "label": "卡牌 5 (成品装备)", "sub_text": "成品装备优选"},
            {"box": [560, 560, 700, 615], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "补给刷新按钮", "sub_text": "无主羁绊角色时刷新1次"},
            {"box": [1040, 630, 1220, 690], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "确定按钮", "sub_text": "绝对严禁提前盲点导致死锁！"}
        ],
        ["布局: 5 张高耸竖向候选卡牌", "行为闭环(准则1): 主羁绊 -> 无则刷1次(绝不点确定等待下帧) -> 仍无选次羁绊/装备 -> 选定后再确认", "排他: 无局内 slot_front 战场格子"]
    )
    
    # 5. encounter
    render_state_ui(
        "encounter", "遭遇节点(2选1)", "dual_cards (双选不同难度敌人)",
        [
            {"box": [140, 180, 560, 550], "color": (80, 220, 140), "bg_color": (25, 60, 40), "cls_name": "slot_shop", "label": "【左侧遭遇】(安全必选)", "sub_text": "准则 2 明确要求：遭遇节点只选左侧遭遇！"},
            {"box": [720, 180, 1140, 550], "color": (220, 80, 80), "bg_color": (60, 25, 25), "cls_name": "slot_shop", "label": "【右侧遭遇】(高难避让)", "sub_text": "右侧敌人难度高/风险大，绝不随机选"},
            {"box": [1040, 630, 1220, 690], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "确认出战", "sub_text": "点击左侧卡牌后微等 0.6s 再点击确认"}
        ],
        ["布局: 左右对齐的 2 张敌人遭遇大卡牌 (dual_cards)", "行为规范(准则2): 严格按 X 坐标取第 0 个 (最左侧) 点击，选中后再点出战", "排他: 绝对无 slot_front 战场格子"]
    )
    
    # 6. armament_box
    render_state_ui(
        "armament_box", "四选一武装箱 / 装备自选模态弹窗", "quadruple_cards (4选1装备)",
        [
            {"box": [80, 210, 330, 520], "color": (210, 150, 60), "bg_color": (50, 38, 25), "cls_name": "slot_item", "label": "装备卡 1 (散件)", "sub_text": "生命之花 / 轮滑鞋"},
            {"box": [370, 210, 620, 520], "color": (240, 90, 90), "bg_color": (60, 30, 30), "cls_name": "slot_item", "label": "装备卡 2 (成品进阶装)", "sub_text": "神装优先级最高 (+60分)"},
            {"box": [660, 210, 910, 520], "color": (70, 180, 240), "bg_color": (25, 45, 65), "cls_name": "slot_item", "label": "装备卡 3 (直合散件)", "sub_text": "能与已有散件直合 (+45分)"},
            {"box": [950, 210, 1200, 520], "color": (180, 100, 230), "bg_color": (45, 30, 60), "cls_name": "slot_item", "label": "装备卡 4 (转职宝钻)", "sub_text": "红钻/蓝钻/财富宝钻"},
            {"box": [1040, 630, 1220, 690], "color": (235, 140, 40), "bg_color": (50, 35, 25), "cls_name": "btn_battle", "label": "确认装备", "sub_text": "点击装备卡牌后确认推进"}
        ],
        ["布局: 4 张装备卡牌水平居中排布", "检测特征: card_class_name='slot_item' (2~5个)", "排他: 弹窗模态，无局内战场格子 slot_front"]
    )
    
    # 7. combat
    render_state_ui(
        "combat", "战斗主控节点 (常规战场视野)", "局内完整全要素视野 (星型中枢流水线调度)",
        [
            {"box": [60, 140, 1220, 420], "color": (70, 160, 240), "bg_color": (25, 40, 60), "cls_name": "slot_front", "label": "【前台战场格子群】 (slot_front 10~14个)", "sub_text": "前排承伤与后排输出位 | 角色身躯直接合成装备 (免弹窗) | 无关凑数角色拖至左右下角卖出"},
            {"box": [180, 460, 1100, 570], "color": (140, 100, 220), "bg_color": (40, 30, 55), "cls_name": "slot_bench", "label": "【备战席格子群】 (slot_bench 8个)", "sub_text": "合适羁绊角色待命上阵 | 满员后无关冗余卡主动卖出腾位回笼金币"},
            {"box": [60, 600, 180, 660], "color": (240, 200, 60), "bg_color": (55, 48, 20), "cls_name": "btn_buy_exp", "label": "升级经验", "sub_text": ">=54金币购买"},
            {"box": [200, 600, 320, 660], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "刷新商店", "sub_text": ">=54金币搜卡"},
            {"box": [340, 600, 460, 660], "color": (240, 190, 50), "bg_color": (50, 42, 22), "cls_name": "num_gold", "label": "金币与展开", "sub_text": "点击可展开商店"},
            {"box": [500, 600, 640, 660], "color": (100, 180, 240), "bg_color": (30, 45, 65), "cls_name": "num_pop", "label": "人口: 3/3", "sub_text": "严格依赖识别上限"},
            {"box": [1020, 590, 1220, 665], "color": (240, 130, 40), "bg_color": (55, 32, 20), "cls_name": "btn_battle", "label": "【出战按钮】", "sub_text": "防死锁门禁：持装完全放行！晶矿动画冷却放行！"},
            {"box": [1140, 150, 1260, 440], "color": (200, 150, 60), "bg_color": (48, 38, 24), "cls_name": "slot_item", "label": "装备栏", "sub_text": "散件/进阶装/冶金炉"}
        ],
        ["核心特征: 必需检出 slot_front(8~14), slot_bench(7~10), num_gold(1个)", "流水线调度: 拾晶矿 -> 角色上阵与替换 -> 装备穿戴 -> 商店决策 -> 安全出战门禁", "排他: 严禁出现大厅海报、投资环境/策略等三选一大卡牌"]
    )
    
    # 8. shop_decision
    render_state_ui(
        "shop_decision", "商店多选决策 (底部商店面板展开)", "quintuple_cards (底部5张卡槽)",
        [
            {"box": [180, 420, 1100, 680], "color": (240, 170, 50), "bg_color": (50, 38, 24), "cls_name": "slot_shop", "label": "【底部展开商店面板】 (slot_shop 5张角色卡)", "sub_text": "准则 5 互斥隔离：商店展开期绝不出战、绝不捡晶矿！\n卡牌OCR全量识别：升星必买 -> 主羁绊必买储备 -> 次级羁绊储备 -> 满员无需求后主动点击金币折叠收起"},
            {"box": [50, 590, 170, 660], "color": (240, 190, 50), "bg_color": (55, 45, 20), "cls_name": "num_gold", "label": "金币/折叠按钮", "sub_text": "决策完主动点击收起"},
            {"box": [50, 500, 170, 570], "color": (70, 200, 150), "bg_color": (25, 55, 45), "cls_name": "btn_refresh", "label": "商店刷新", "sub_text": "利息超额自主搜卡"},
            {"box": [60, 140, 1220, 390], "color": (70, 100, 140), "bg_color": (22, 28, 40), "label": "战场上方被遮挡区域", "sub_text": "处于商店界面时移交 ShopSubTask 闭环，买卡或搜卡完毕收起后方可进入战场流水线"}
        ],
        ["核心特征: 底部检出多张 slot_shop 角色卡，且卡牌垂直 Y > 0.55", "严格互斥: 绝不在商店界面开战，全部选购完后必须点击折叠收起交还主控", "经济原则: 50金币前主动买核心卡提战力，50金币后保留利息底线"]
    )
    
    # 9. settlement
    render_state_ui(
        "settlement", "战斗结算与过场推进", "结算通关转场",
        [
            {"box": [340, 180, 940, 380], "color": (240, 200, 60), "bg_color": (50, 42, 20), "label": "【战斗胜利 / 通关大标】", "sub_text": "OCR 强命中: \"战斗胜利\" / \"战斗失败\" / \"挑战成功\" / \"通关\""},
            {"box": [400, 440, 880, 560], "color": (100, 150, 220), "bg_color": (30, 40, 55), "label": "奖励列表 / 统计数据 / 积分结算", "sub_text": "通关奖励展示"},
            {"box": [960, 600, 1220, 675], "color": (235, 140, 40), "bg_color": (55, 35, 22), "cls_name": "btn_battle", "label": "确定 / 下一步 / 重新挑战", "sub_text": "点击推进，无按钮则点击屏幕中间兜底跳过动画"}
        ],
        ["核心特征: OCR 出现 \"战斗胜利\" / \"战斗失败\" / \"通关\" / \"结束并结算\"", "动作执行: 优先点击右下角 btn_battle，无按钮则点击画面中央 (0.50, 0.85) 跳过结算", "排他: 绝无 slot_shop 商店卡槽"]
    )
    
    print("All 9 state UI cards rendered successfully!")


if __name__ == "__main__":
    generate_all_diagrams()
