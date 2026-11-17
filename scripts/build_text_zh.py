"""Build Chinese training text corpus for tiny-voca-zh.

Generates a balanced set of Mandarin Chinese sentences covering:
- Daily conversations, greetings, and queries
- Numbers, dates, clock times, money, and percentages (testing text normalization)
- Tone sandhi cases ('一', '不', 3-3 sandhi) and polyphones
- Chinese poetry, prose, and idiomatic expressions
"""

import argparse
import hashlib
import json
from pathlib import Path
import random

NAMES = [
    "张伟", "王芳", "李娜", "刘洋", "陈杰", "杨洋", "赵强", "黄丽", "周敏", "吴磊",
    "徐浩", "孙静", "胡明", "朱婷", "高鹏", "林峰", "何丽", "郭涛", "马丽", "罗阳"
]

CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉", "西安", "重庆",
    "苏州", "天津", "长沙", "郑州", "厦门", "青岛", "大连", "昆明", "合肥", "福州"
]

LOCATIONS = [
    "图书馆", "火车站", "机场", "咖啡馆", "公园", "超市", "博物馆", "银行", "医院", "健身房",
    "电影院", "书店", "餐厅", "办公室", "地铁站"
]

ITEMS = [
    "苹果", "书本", "笔记本电脑", "雨伞", "咖啡", "羽绒服", "矿泉水", "鲜花", "明信片", "茶叶"
]

DAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def generate_chinese_sentences(count: int, seed: int = 20261116) -> list[dict]:
    rng = random.Random(seed)
    sentences = set()

    def rand_name(): return rng.choice(NAMES)
    def rand_city(): return rng.choice(CITIES)
    def rand_loc(): return rng.choice(LOCATIONS)
    def rand_item(): return rng.choice(ITEMS)
    def rand_day(): return rng.choice(DAYS)

    templates = [
        # 1. Greetings & Daily Office Work
        lambda: f"你好{rand_name()}，欢迎回来！今天工作辛苦了。",
        lambda: f"早上好！请问今天{rand_day()}的会议几点开始？",
        lambda: f"{rand_name()}，你明天要不要和我们一起去{rand_loc()}看看？",
        lambda: f"今天天气真好，万里无云，非常适合出门散步。",
        lambda: f"非常感谢你的耐心解答，对我帮助很大！",
        lambda: f"下午好，这份项目汇报材料请您在下班前审阅一下。",
        lambda: f"请大家在会议室集合，我们将在十分钟后开始讨论新产品的发布方案。",
        lambda: f"辛苦大家这周的加班付出，我们的系统已经顺利上线运行了。",
        lambda: f"今天晚上的团建活动定在{rand_loc()}旁边的餐厅，记得准时到达。",

        # 2. Numbers, Dates, Times, Percentages, Currency (Stress Normalization)
        lambda: f"今年是{rng.randint(2020, 2030)}年，公司的业务增长了百分之{rng.randint(10, 80)}。",
        lambda: f"我们约定在{rand_day()}下午{rng.randint(1, 12)}点半在{rand_loc()}见面。",
        lambda: f"这件商品原价{rng.randint(100, 999)}元，现在打折只需要{rng.randint(20, 99)}元。",
        lambda: f"这个项目已经完成了百分之{rng.randint(50, 99)}，预计还有{rng.randint(3, 15)}天即可上线。",
        lambda: f"从{rand_city()}到{rand_city()}的高铁大约需要{rng.randint(2, 6)}个小时。",
        lambda: f"今天室外的最高气温达到了{rng.randint(20, 38)}点{rng.randint(1, 9)}度，注意防暑降温。",
        lambda: f"订单总金额是一百二十五元三角，请确认付款信息。",
        lambda: f"紧急联系电话是一三八{rng.randint(1000, 9999)}{rng.randint(1000, 9999)}，随时可以拨打。",
        lambda: f"该设备工作电压为二百二十伏，功率约为一千五百瓦。",
        lambda: f"本次考试全班平均分是八十七点五分，及格率达到了百分之九十五。",

        # 3. Tone Sandhi, Polyphones & Pinyin Minimal Pairs (zh/ch/sh/r vs z/c/s, l/n, in/ing)
        lambda: f"不是所有的问题都能在一个晚上解决，一步一步来。",
        lambda: f"你好，这里有一份最新的行业报告，可以仔细看一看。",
        lambda: f"我们一定要保持良好的心态，积极面对生活中的每一次挑战。",
        lambda: f"这是一家在当地非常有声誉的银行，门前有一条宽阔的大道。",
        lambda: f"音乐可以给人带来无尽的快乐，让心情变得轻松愉悦。",
        lambda: f"请把你的背包放在行李架上，我们马上就要出发了。",
        lambda: f"老师正在认真批改同学们的课外作业，神情非常专注。",
        lambda: f"山上一片郁郁葱葱的松树林，在微风中轻轻摇曳。",
        lambda: f"春天来了，公园里百花齐放，吸引了许多游客前来拍照留念。",
        lambda: f"清晨的阳光透过窗帘洒进房间，整个屋子都显得格外明亮温暖。",
        lambda: f"他说话声音清脆洪亮，表达逻辑清晰，很有说服力。",

        # 4. Modern Science, Technology & AI
        lambda: f"人工智能正在深刻改变人类的生产和生活方式。",
        lambda: f"大语言模型在自然语言理解和机器翻译方面取得了突破性进展。",
        lambda: f"量子计算和可控核聚变被视为未来科技竞争的关键制高点。",
        lambda: f"超轻量级语音合成系统可以在网页浏览器端实现低延迟流畅运行。",
        lambda: f"分布式云计算架构为海量数据处理提供了强有力的算力支撑。",
        lambda: f"自动驾驶汽车依赖高精度传感器和复杂的神经网络算法进行道路感知。",
        lambda: f"这款智能手机配备了强大的芯片和高清晰度的屏幕，深受年轻用户喜爱。",

        # 5. Travel, Geography, Culture & Food
        lambda: f"{rand_name()}正在从{rand_city()}乘飞机赶往{rand_city()}参加商务洽谈。",
        lambda: f"我们在{rand_loc()}购买了{rng.randint(2, 10)}个{rand_item()}，质量都非常好。",
        lambda: f"根据最新规定，所有进入{rand_loc()}的访客都需要提前登记。",
        lambda: f"这本小说一共有{rng.randint(20, 50)}个章节，情节跌宕起伏非常引人入胜。",
        lambda: f"春江潮水连海平，海上明月共潮生。滟滟随波千万里，何处春江无月明！",
        lambda: f"海纳百川，有容乃大；壁立千仞，无欲则刚。",
        lambda: f"千里之行，始于足下；九层之台，起于累土。",
        lambda: f"四川火锅以麻辣鲜香著称，吸引了全国各地的美食爱好者前去品尝。",
        lambda: f"西湖是杭州的著名风景名胜，无论春夏秋冬都风景如画。",
        lambda: f"早安！新的一天开始了，祝你拥有美好充实而充满活力的一天。"
    ]

    while len(sentences) < count:
        pattern = rng.choice(templates)
        sentences.add(pattern())

    rows = []
    for idx, text in enumerate(sorted(sentences)):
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
