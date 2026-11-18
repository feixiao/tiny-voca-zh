"""Build Chinese training text corpus for tiny-voca-zh.

Generates a balanced, phonetically complete set of Mandarin Chinese sentences covering:
- All 23 Mandarin initials and all reachable finals (including uai, iong, van, vn, ve, er, ir, iz, uang, iang)
- Daily conversations, greetings, and workplace communication
- Numbers, dates, clock times, money, and percentages (spoken-normalized compatible)
- Tone sandhi cases ('一', '不', 3-3 sandhi, neutral tone reduplication) and polyphones
- Science, technology, smart home, medical health, travel, finance, culture, and nature
- Round-robin template sampling + deterministic shuffle to prevent single-template concentration
"""

import argparse
import hashlib
import json
from pathlib import Path
import random

NAMES = [
    "张伟", "王芳", "李娜", "刘洋", "陈杰", "杨光", "赵强", "黄丽", "周敏", "吴磊",
    "徐浩", "孙静", "胡明", "朱婷", "高鹏", "林峰", "何丽", "郭涛", "马超", "罗阳",
    "苏晴", "韩雪", "唐帅", "许怀远", "宋炯", "方雄", "秦川", "崔云", "邓群", "江楠"
]

CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉", "西安", "重庆",
    "苏州", "天津", "长沙", "郑州", "厦门", "青岛", "大连", "昆明", "合肥", "福州",
    "无锡", "宁波", "珠海", "海口", "贵阳", "太原", "沈阳", "哈尔滨", "兰州", "桂林"
]

LOCATIONS = [
    "图书馆", "火车站", "候机楼", "咖啡馆", "森林公园", "生鲜超市", "历史博物馆", "人民银行",
    "中心医院", "体育馆", "电影院", "新华书店", "海鲜餐厅", "研发中心", "地铁站", "美术馆",
    "展览馆", "植物园", "科技园", "音乐厅", "大剧院", "文化广场", "市民中心", "实验室"
]

ITEMS = [
    "红富士苹果", "精装书本", "笔记本电脑", "折叠雨伞", "手冲咖啡", "保暖羽绒服", "矿泉水",
    "百合鲜花", "纪念明信片", "龙井茶叶", "智能手表", "降噪耳机", "机械键盘", "运动跑鞋",
    "保温水杯", "护眼台灯", "熊猫玩偶", "陶瓷茶杯", "真丝围巾", "竹编果篮"
]

DAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
PERIODS = ["清晨", "上午", "中午", "下午", "傍晚", "晚上"]
WEATHERS = [
    "阳光明媚，微风习习", "万里无云，秋高气爽", "细雨蒙蒙，空气清新", "晴空万里，气候宜人",
    "凉风习习，非常舒爽", "春暖花开，景色迷人", "清风拂面，格外舒适", "碧空如洗，视野开阔"
]
ADJECTIVES = [
    "非常愉快", "格外充实", "十分难忘", "轻松惬意", "收获满满", "印象深刻", "精神饱满", "心情舒畅"
]
TECH_TOPICS = [
    "人工智能", "大语言模型", "量子计算", "超轻量级语音合成", "自动驾驶系统", "分布式云计算",
    "边缘端神经网络", "智能家居物联网", "数字孪生平台", "绿色可再生能源", "高精度机器视觉", "脑机接口技术"
]
TECH_ACTIONS = [
    "取得了突破性进展", "实现了低延迟流畅运行", "显著提升了生产效率", "降低了硬件能耗与部署成本",
    "通过了严苛的安全测试", "正在深刻改变人们的生活方式", "赢得了行业专家的高度评价", "完成了全面升级改造"
]
SPORTS = [
    "慢跑", "打羽毛球", "游泳", "骑自行车", "练习太极拳", "打篮球", "徒步登山", "做瑜伽", "打乒乓球", "快走健身"
]
FOODS = [
    "四川火锅", "北京烤鸭", "广式早茶", "杭州小笼包", "兰州拉面", "苏州糕点", "云南米线", "潮汕牛肉丸",
    "武汉热干面", "西安肉夹馍", "重庆小面", "桂林米粉", "粤式煲仔饭", "海鲜砂锅粥"
]
PHONETIC_PHRASES = [
    "怀揣着愉快的梦想，帅气的小伙子大步流星地走过宽阔的广场",
    "憨态可掬的大熊猫在翠绿的竹林里悠闲地晒着太阳",
    "穷则独善其身，达则兼济天下，胸怀宽广才能行稳致远",
    "兄长渊博的学识与炯炯有神的目光令人由衷敬佩",
    "窗外秋风吹拂，金黄的落叶在空中轻轻旋舞",
    "这块做工精细的怀表依然保持着清脆准确的滴答声",
    "全院师生齐聚一堂，共同欣赏这首波澜壮阔的交响乐曲",
    "怪不得大家都很喜欢来这座幽静秀丽的山谷露营",
    "运动员在赛场上反应敏捷，展现出了顽强拼搏的英雄气概",
    "冰雪融化之后，涓涓细流汇聚成奔腾不息的江河",
    "无论是酷暑还是严寒，科研人员始终坚守在实验一线",
    "清脆婉转的鸟鸣声回荡在群山环抱的翠绿峡谷之中"
]


def generate_chinese_sentences(count: int, seed: int = 20261116) -> list[dict]:
    rng = random.Random(seed)

    def rand_name(): return rng.choice(NAMES)
    def rand_city_pair():
        c1 = rng.choice(CITIES)
        c2 = rng.choice([c for c in CITIES if c != c1])
        return c1, c2
    def rand_city(): return rng.choice(CITIES)
    def rand_loc(): return rng.choice(LOCATIONS)
    def rand_item(): return rng.choice(ITEMS)
    def rand_day(): return rng.choice(DAYS)
    def rand_period(): return rng.choice(PERIODS)

    templates = [
        # 1. Daily Office & Greetings
        lambda: f"你好{rand_name()}，欢迎来到{rand_city()}{rand_loc()}，今天一路上还顺利吗？",
        lambda: f"{rand_period()}好！请问{rand_day()}在{rand_loc()}举行的部门例会是{rng.randint(8, 17)}点开始吗？",
        lambda: f"{rand_name()}，你{rand_day()}{rand_period()}要不要和我们一块儿去{rand_loc()}看看最新展览？",
        lambda: f"今天{rand_city()}的天气{rng.choice(WEATHERS)}，非常适合和家人去{rand_loc()}散步。",
        lambda: f"非常感谢{rand_name()}老师耐心细致的解答，对我们团队推进{rng.choice(TECH_TOPICS)}帮助很大！",
        lambda: f"{rand_period()}好{rand_name()}，这份关于{rng.choice(TECH_TOPICS)}的汇报材料请您在{rand_day()}下班前审阅。",
        lambda: f"请{rand_city()}分部的同事在{rng.randint(5, 30)}分钟后到{rng.randint(2, 9)}号会议室集合，讨论新版本的发布计划。",
        lambda: f"今天{rand_period()}的团队聚餐定在{rand_city()}{rand_loc()}附近的餐厅，请{rand_name()}记得准时到达。",

        # 2. Phoneme-rich (uai, iong, van, vn, ve, uang, iang) & Tone Sandhi
        lambda: f"在{rand_city()}的{rand_loc()}里，{rng.choice(PHONETIC_PHRASES)}，让{rand_name()}感到{rng.choice(ADJECTIVES)}。",
        lambda: f"{rand_name()}怀着愉快的心情，花{rng.randint(15, 95)}块钱在{rand_loc()}买了一份精美的{rand_item()}。",
        lambda: f"那位帅气的青年兄长{rand_name()}在{rand_city()}的{rand_loc()}附近拍到了憨态可掬的大熊猫。",
        lambda: f"面对{rng.choice(TECH_TOPICS)}的行业挑战，{rand_name()}在{rand_loc()}胸怀全局，迅速拿出了切实可行的解决方案。",
        lambda: f"不是所有关于{rng.choice(TECH_TOPICS)}的难题都能在一个{rand_period()}内解决，{rand_name()}建议大家一步一步稳扎稳打。",
        lambda: f"你好{rand_name()}，{rand_city()}{rand_loc()}这里有一份最新编写的{rng.choice(TECH_TOPICS)}指南，你可以仔细看一看。",
        lambda: f"{rand_name()}在{rand_city()}{rand_loc()}分享经验时说，我们一定要保持乐观向上的心态，勇敢迎接每一次挑战。",
        lambda: f"请{rand_name()}把随身携带的{rand_item()}放在行李架上，开往{rand_city()}的列车在{rng.randint(3, 15)}分钟后就要出发了。",

        # 3. Travel, Transport & Navigation (strictly city1 != city2)
        lambda: (lambda c1, c2: f"从{c1}到{c2}的复兴号高铁大约需要{rng.randint(2, 8)}个小时，沿途风景让{rand_name()}感到{rng.choice(ADJECTIVES)}。")(*rand_city_pair()),
        lambda: (lambda c1, c2: f"{rand_name()}计划在{rand_day()}{rand_period()}从{c1}乘飞机前往{c2}参加学术交流。")(*rand_city_pair()),
        lambda: f"前方大约{rng.randint(2, 9)}百米处左转进入{rand_city()}大道，目的地{rand_loc()}就在您的右侧。",
        lambda: (lambda c1, c2: f"由{c1}飞往{c2}的航班预计将在{rng.randint(10, 55)}分钟后在{rng.randint(1, 28)}号登机口开始登机。")(*rand_city_pair()),
        lambda: f"在{rand_city()}乘坐地铁{rng.randint(1, 12)}号线在{rand_loc()}站下车，从{rng.randint(1, 6)}号出口步行五分钟即可到达。",

        # 4. Science, AI & Smart Home
        lambda: f"近年来，{rng.choice(TECH_TOPICS)}在{rand_city()}的{rand_loc()}中{rng.choice(TECH_ACTIONS)}。",
        lambda: f"{rand_name()}在{rand_city()}{rand_loc()}演示了基于{rng.choice(TECH_TOPICS)}的系统，{rng.choice(TECH_ACTIONS)}。",
        lambda: f"{rand_name()}家的智能语音助手已经将{rand_loc()}空调温度调节至{rng.randint(20, 27)}度，并播放舒缓的轻音乐。",
        lambda: f"{rand_day()}{rand_period()}{rand_city()}{rand_loc()}室内空气湿度为百分之{rng.randint(35, 68)}，非常适合阅读与思考。",
        # 5. Numbers, Dates, Finance & Shopping (Moderated & Balanced)
        lambda: f"今年是{rng.randint(2020, 2030)}年，{rand_city()}分公司的年度业务规模增长了百分之{rng.randint(12, 85)}。",
        lambda: f"我们约定在{rand_day()}{rand_period()}{rng.randint(1, 11)}点半在{rand_city()}的{rand_loc()}门口见面。",
        lambda: f"这款高品质的{rand_item()}原价{rng.randint(120, 680)}元，今日活动优惠价只需{rng.randint(35, 99)}元。",
        lambda: f"这个{rng.choice(TECH_TOPICS)}项目已完成百分之{rng.randint(55, 98)}，预计再过{rng.randint(3, 18)}天即可正式上线。",
        lambda: f"{rand_day()}{rand_city()}室外的最高气温达到了{rng.randint(20, 36)}点{rng.randint(1, 9)}度，外出请注意防晒补水。",
        lambda: f"您在{rand_loc()}选购的{rng.randint(2, 8)}件{rand_item()}总计{rng.randint(60, 450)}元，请核对账单信息。",
        lambda: f"本次专业技能测评的平均成绩为{rng.randint(80, 96)}点{rng.randint(1, 9)}分，优秀率达到了百分之{rng.randint(75, 98)}。",
        lambda: f"{rand_loc()}的值班服务热线是零{rng.randint(10, 29)}八{rng.randint(100, 999)}{rng.randint(100, 999)}，欢迎随时垂询。",

        # 6. Culture, Food, Health & Lifestyle
        lambda: f"{rand_name()}在{rand_city()}的{rand_loc()}购买了{rng.randint(2, 9)}份{rand_item()}送给远道而来的朋友。",
        lambda: f"地道的{rng.choice(FOODS)}色香味俱全，吸引了来自{rand_city()}和全国各地的游客驻足品尝。",
        lambda: f"每天坚持在{rand_loc()}{rng.choice(SPORTS)}{rng.randint(30, 60)}分钟，能够有效增强心肺功能与身体免疫力。",
        lambda: f"这本关于{rand_city()}历史文化的畅销书共有{rng.randint(12, 36)}个章节，叙事生动且引人入胜。",
        lambda: f"清晨的阳光透过窗户洒进{rand_loc()}，{rand_name()}端起一杯温热的{rand_item()}开始新一天的工作。",
        lambda: f"根据{rand_city()}{rand_loc()}在{rand_day()}发布的管理规定，请{rand_name()}提前在线上完成实名预约。",
        lambda: f"在{rand_city()}{rand_loc()}的舞台上，朗朗上口的古诗词与优美旋律给{rand_name()}留下了{rng.choice(ADJECTIVES)}的回忆。"
    ]

    sentences_list = []
    seen = set()

    # Round-robin sampling across templates so no single template dominates
    max_per_template = (count // len(templates)) + 25
    template_counts = [0] * len(templates)
    attempts = 0
    max_attempts = count * 50

    while len(sentences_list) < count and attempts < max_attempts:
        t_idx = attempts % len(templates)
        attempts += 1
        if template_counts[t_idx] >= max_per_template and attempts < count * 20:
            continue
        text = templates[t_idx]()
        if text not in seen:
            seen.add(text)
            sentences_list.append(text)
            template_counts[t_idx] += 1

    # Shuffle deterministically so identical templates are never clustered together
    rng.shuffle(sentences_list)

    rows = []
    for idx, text in enumerate(sentences_list):
        uid = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        # 90% train, 5% val, 5% test
        split = "train" if idx % 20 < 18 else ("validation" if idx % 20 == 18 else "test")
        rows.append({
            "id": f"zh_{uid}",
            "text": text,
            "character_count": len(text),
            "split": split,
            "category": "conversational",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate Chinese text corpus for tiny-voca-zh")
    parser.add_argument("--output", type=Path, default=Path("data/chinese_sentences.jsonl"))
    parser.add_argument("--count", type=int, default=2000, help="Number of sentences to generate")
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_chinese_sentences(args.count, args.seed)

    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(rows)} sentences -> {args.output}")


if __name__ == "__main__":
    main()
