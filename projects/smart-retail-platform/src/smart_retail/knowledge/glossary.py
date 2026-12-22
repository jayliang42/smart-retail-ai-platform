"""Bilingual store-operations glossary for retrieval over the English knowledge base.

The offline hashing embedder only matches words, so a Chinese question shares no tokens
with the English procedures and retrieves nothing useful. ``expand_query`` appends the
English terms for every glossary entry found in the text. Text without Chinese characters
is returned unchanged, so English documents and queries embed exactly as before.

This is a deterministic stopgap for local and offline use; a multilingual embedding model
removes the need for it.
"""

import re

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# Longer terms first is not required: every matching entry contributes its English terms.
GLOSSARY: dict[str, str] = {
    "牛奶": "milk dairy",
    "乳制品": "dairy",
    "奶制品": "dairy",
    "冷柜": "dairy case refrigeration",
    "冰柜": "case refrigeration",
    "冷藏": "refrigeration case",
    "制冷": "refrigeration cooling",
    "温度": "temperature",
    "高温": "high-temperature alarm above",
    "过高": "high above",
    "超温": "high-temperature alarm above",
    "太热": "high temperature above",
    "报警": "alarm",
    "告警": "alarm",
    "警报": "alarm",
    "传感器": "sensor",
    "探头": "sensor",
    "读数": "reading",
    "故障": "fault failure",
    "坏了": "fault damaged",
    "温度计": "thermometer handheld",
    "压缩机": "compressor",
    "控制器": "controller",
    "重启": "power-cycle controller",
    "商品": "product item",
    "转移": "move product safe case",
    "库存": "inventory",
    "盘点": "recount inventory",
    "差异": "discrepancy",
    "对不上": "discrepancy differs",
    "调整": "adjustment",
    "缺货": "stockout",
    "断货": "stockout",
    "卖完": "stockout",
    "补货": "replenishment delivery",
    "到货": "delivery",
    "送货": "delivery",
    "后仓": "backroom",
    "仓库": "backroom receiving",
    "收货": "receiving",
    "价格": "price",
    "改价": "price change",
    "调价": "price change",
    "降价": "price decrease",
    "促销": "promotion",
    "审批": "approval",
    "批准": "approval approve",
    "工单": "work order",
    "维修": "work order maintenance",
    "门店": "store",
    "店长": "store manager",
    "通知": "notify",
    "升级": "escalate escalation",
    "上报": "escalate escalation",
    "事故": "incident",
    "排查": "triage",
    "重试": "retry",
    "超时": "timeout retry",
    "食品安全": "food safety",
    "盗窃": "theft",
    "分钟": "minutes",
}


def contains_cjk(text: str) -> bool:
    return _CJK.search(text) is not None


def expand_query(text: str) -> str:
    """Append English glossary terms for the Chinese terms found in ``text``."""

    if not contains_cjk(text):
        return text
    terms: list[str] = []
    for chinese, english in GLOSSARY.items():
        if chinese in text:
            terms.extend(english.split())
    if not terms:
        return text
    unique = list(dict.fromkeys(terms))
    return f"{text} {' '.join(unique)}"
