#!/usr/bin/env python3
"""Standardized ZH/EN code-switching ASR & nearfield benchmark scorer (Evaluator v2).

Computes dual-track metrics aligned with 2024-2026 industry standards (HF Open ASR Leaderboard,
Whisper normalizers, SpeechColab, WeNet, FunASR, Qwen3-ASR, Distil-Whisper):
- Dual-track Mixed Error Rate (MER):
    * `overall` (raw NFKC+lower, 100% backward compatible with historical logs)
    * `overall_norm` (industry-standard bilingual normalization: t2s, CN/EN number unification,
      EN contraction expansion, UK->US spelling, spaced acronym collapsing, filler & [UNK] strip)
- Both Micro-Average (`mer`) and equal-weight dataset Macro-Average (`macro_mer`)
- Chinese-only CER (`zh_cer`), English-only WER (`en_wer`), Insertion Error Rate (`ier`),
  and 5-gram repetition hallucination rate (`rep_5gram_rate`)
- Technical term recall (`term_recall`) & silence/noise hallucination rate
- Corpus-level `rtfx` (sum(audio_sec) / sum(infer_sec), higher is faster), per-clip `rtf_p50/p95`,
  latency `infer_ms_p50/p95`, and optional streaming `ttft_ms_p50/p95`
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

# Optional OpenCC / zhconv for complete Traditional->Simplified Chinese conversion
_OPENCC_T2S = None
try:
    import opencc  # type: ignore[import-not-found]

    _OPENCC_T2S = opencc.OpenCC("t2s")
except Exception:
    _OPENCC_T2S = None

_ZHCONV = None
if _OPENCC_T2S is None:
    try:
        import zhconv  # type: ignore[import-not-found]

        _ZHCONV = zhconv
    except Exception:
        _ZHCONV = None

# Match either a single CJK ideograph OR a contiguous Latin/digit/tech token (e.g. git, v0.2.1, c++)
_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf]|"
    r"[A-Za-z0-9]+(?:[._+\-/:#@'][A-Za-z0-9]+)*"
)
_CJK_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]$")
_ASCII_WORD_RE = re.compile(r"^[a-z0-9]")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

# Lightweight built-in Traditional->Simplified fallback (covers high-frequency ASR characters)
_T2S_PAIRS: list[tuple[str, str]] = [
    ("萬", "万"), ("與", "与"), ("專", "专"), ("業", "业"), ("東", "东"), ("絲", "丝"),
    ("兩", "两"), ("嚴", "严"), ("個", "个"), ("豐", "丰"), ("臨", "临"), ("為", "为"),
    ("麗", "丽"), ("舉", "举"), ("麼", "么"), ("義", "义"), ("樂", "乐"), ("習", "习"),
    ("鄉", "乡"), ("書", "书"), ("買", "买"), ("亂", "乱"), ("爭", "争"), ("於", "于"),
    ("雲", "云"), ("亞", "亚"), ("產", "产"), ("親", "亲"), ("億", "亿"), ("僅", "仅"),
    ("從", "从"), ("儀", "仪"), ("們", "们"), ("價", "价"), ("眾", "众"), ("優", "优"),
    ("會", "会"), ("偉", "伟"), ("傳", "传"), ("傷", "伤"), ("倫", "伦"), ("體", "体"),
    ("餘", "余"), ("來", "来"), ("偵", "侦"), ("側", "侧"), ("償", "偿"), ("儲", "储"),
    ("兒", "儿"), ("黨", "党"), ("蘭", "兰"), ("關", "关"), ("興", "兴"), ("養", "养"),
    ("內", "内"), ("冊", "册"), ("寫", "写"), ("軍", "军"), ("農", "农"), ("決", "决"),
    ("況", "况"), ("准", "准"), ("減", "减"), ("幾", "几"), ("憑", "凭"), ("擊", "击"),
    ("劃", "划"), ("劉", "刘"), ("則", "则"), ("剛", "刚"), ("創", "创"), ("刪", "删"),
    ("別", "别"), ("劑", "剂"), ("勸", "劝"), ("辦", "办"), ("務", "务"), ("動", "动"),
    ("勞", "劳"), ("勝", "胜"), ("勢", "势"), ("勵", "励"), ("區", "区"), ("醫", "医"),
    ("華", "华"), ("協", "协"), ("單", "单"), ("賣", "卖"), ("衛", "卫"), ("卻", "却"),
    ("廠", "厂"), ("廳", "厅"), ("歷", "历"), ("厲", "厉"), ("壓", "压"), ("厭", "厌"),
    ("縣", "县"), ("參", "参"), ("雙", "双"), ("發", "发"), ("變", "变"), ("葉", "叶"),
    ("號", "号"), ("嘆", "叹"), ("後", "后"), ("嚇", "吓"), ("嗎", "吗"), ("聽", "听"),
    ("啟", "启"), ("吳", "吴"), ("員", "员"), ("響", "响"), ("問", "问"), ("喚", "唤"),
    ("團", "团"), ("園", "园"), ("圍", "围"), ("國", "国"), ("圖", "图"), ("圓", "圆"),
    ("聖", "圣"), ("場", "场"), ("壞", "坏"), ("塊", "块"), ("堅", "坚"), ("壇", "坛"),
    ("聲", "声"), ("處", "处"), ("備", "备"), ("複", "复"), ("夠", "够"), ("夢", "梦"),
    ("頭", "头"), ("奪", "夺"), ("奮", "奋"), ("獎", "奖"), ("奧", "奥"), ("婦", "妇"),
    ("媽", "妈"), ("娛", "娱"), ("嬰", "婴"), ("學", "学"), ("寶", "宝"), ("實", "实"),
    ("寬", "宽"), ("賓", "宾"), ("寧", "宁"), ("審", "审"), ("寵", "宠"), ("對", "对"),
    ("導", "导"), ("尋", "寻"), ("壽", "寿"), ("將", "将"), ("爾", "尔"), ("塵", "尘"),
    ("嘗", "尝"), ("盡", "尽"), ("層", "层"), ("屆", "届"), ("屬", "属"), ("歲", "岁"),
    ("島", "岛"), ("嶺", "岭"), ("嶽", "岳"), ("幣", "币"), ("帥", "帅"), ("師", "师"),
    ("帳", "帐"), ("帶", "带"), ("幫", "帮"), ("幹", "干"), ("並", "并"), ("廣", "广"),
    ("莊", "庄"), ("慶", "庆"), ("廢", "废"), ("庫", "库"), ("廟", "庙"), ("開", "开"),
    ("異", "异"), ("棄", "弃"), ("張", "张"), ("彌", "弥"), ("彎", "弯"), ("彈", "弹"),
    ("強", "强"), ("歸", "归"), ("當", "当"), ("錄", "录"), ("彙", "汇"), ("徑", "径"),
    ("復", "复"), ("徵", "征"), ("徹", "彻"), ("憶", "忆"), ("態", "态"), ("總", "总"),
    ("惡", "恶"), ("惱", "恼"), ("驚", "惊"), ("愛", "爱"), ("慣", "惯"), ("慮", "虑"),
    ("憂", "忧"), ("憲", "宪"), ("懇", "恳"), ("應", "应"), ("懷", "怀"), ("懸", "悬"),
    ("懼", "惧"), ("戀", "恋"), ("戲", "戏"), ("戰", "战"), ("撲", "扑"), ("執", "执"),
    ("擴", "扩"), ("掃", "扫"), ("揚", "扬"), ("擾", "扰"), ("撫", "抚"), ("搶", "抢"),
    ("護", "护"), ("報", "报"), ("擔", "担"), ("擬", "拟"), ("揀", "拣"), ("擁", "拥"),
    ("攔", "拦"), ("撥", "拨"), ("擇", "择"), ("掛", "挂"), ("摯", "挚"), ("撈", "捞"),
    ("損", "损"), ("換", "换"), ("據", "据"), ("揮", "挥"), ("搖", "摇"), ("攜", "携"),
    ("攝", "摄"), ("擺", "摆"), ("攤", "摊"), ("撐", "撑"), ("敵", "敌"), ("數", "数"),
    ("斷", "断"), ("無", "无"), ("舊", "旧"), ("時", "时"), ("曬", "晒"), ("曉", "晓"),
    ("晝", "昼"), ("暫", "暂"), ("曆", "历"), ("術", "术"), ("機", "机"), ("雜", "杂"),
    ("權", "权"), ("條", "条"), ("楊", "杨"), ("傑", "杰"), ("極", "极"), ("構", "构"),
    ("樞", "枢"), ("槍", "枪"), ("楓", "枫"), ("櫃", "柜"), ("標", "标"), ("棟", "栋"),
    ("欄", "栏"), ("樹", "树"), ("棲", "栖"), ("樣", "样"), ("檔", "档"), ("橋", "桥"),
    ("檢", "检"), ("業", "业"), ("樓", "楼"), ("榮", "荣"), ("橫", "横"), ("櫻", "樱"),
    ("歡", "欢"), ("歐", "欧"), ("氣", "气"), ("氫", "氢"), ("匯", "汇"), ("漢", "汉"),
    ("汙", "污"), ("湯", "汤"), ("洶", "汹"), ("溝", "沟"), ("滄", "沧"), ("淚", "泪"),
    ("瀉", "泻"), ("潑", "泼"), ("澤", "泽"), ("潔", "洁"), ("灑", "洒"), ("洩", "泄"),
    ("淺", "浅"), ("漿", "浆"), ("澆", "浇"), ("濁", "浊"), ("測", "测"), ("濟", "济"),
    ("瀏", "浏"), ("渾", "浑"), ("濃", "浓"), ("湧", "涌"), ("濤", "涛"), ("漣", "涟"),
    ("潤", "润"), ("漲", "涨"), ("澀", "涩"), ("澱", "淀"), ("淵", "渊"), ("漸", "渐"),
    ("漁", "渔"), ("滲", "渗"), ("溫", "温"), ("濕", "湿"), ("滅", "灭"), ("滯", "滞"),
    ("滿", "满"), ("漢", "汉"), ("潛", "潜"), ("瀕", "濒"), ("灣", "湾"), ("燈", "灯"),
    ("靈", "灵"), ("災", "灾"), ("燦", "灿"), ("爐", "炉"), ("點", "点"), ("煉", "炼"),
    ("爛", "烂"), ("煩", "烦"), ("燒", "烧"), ("燙", "烫"), ("熱", "热"), ("煙", "烟"),
    ("營", "营"), ("燭", "烛"), ("爺", "爷"), ("牆", "墙"), ("牽", "牵"), ("犧", "牺"),
    ("狀", "状"), ("猶", "犹"), ("獨", "独"), ("獅", "狮"), ("獄", "狱"), ("豬", "猪"),
    ("貓", "猫"), ("獻", "献"), ("獲", "获"), ("獵", "猎"), ("獸", "兽"), ("環", "环"),
    ("現", "现"), ("電", "电"), ("畫", "画"), ("暢", "畅"), ("畢", "毕"), ("異", "异"),
    ("療", "疗"), ("瘋", "疯"), ("癢", "痒"), ("癡", "痴"), ("癥", "症"), ("癱", "瘫"),
    ("鹽", "盐"), ("監", "监"), ("蓋", "盖"), ("盜", "盗"), ("盤", "盘"), ("盡", "尽"),
    ("眾", "众"), ("睜", "睁"), ("瞞", "瞒"), ("礦", "矿"), ("碼", "码"), ("磚", "砖"),
    ("礫", "砾"), ("礎", "础"), ("碩", "硕"), ("確", "确"), ("禮", "礼"), ("禱", "祷"),
    ("禍", "祸"), ("禪", "禅"), ("離", "离"), ("種", "种"), ("稱", "称"), ("稅", "税"),
    ("穀", "谷"), ("積", "积"), ("穩", "稳"), ("穫", "获"), ("窮", "穷"), ("竊", "窃"),
    ("窯", "窑"), ("窺", "窥"), ("竄", "窜"), ("竅", "窍"), ("豎", "竖"), ("競", "竞"),
    ("篤", "笃"), ("筆", "笔"), ("籠", "笼"), ("築", "筑"), ("篩", "筛"), ("籌", "筹"),
    ("簽", "签"), ("簡", "简"), ("範", "范"), ("籃", "篮"), ("類", "类"), ("粵", "粤"),
    ("糞", "粪"), ("糧", "粮"), ("糰", "团"), ("糾", "纠"), ("紅", "红"), ("纖", "纤"),
    ("約", "约"), ("級", "级"), ("紀", "纪"), ("緯", "纬"), ("純", "纯"), ("紗", "纱"),
    ("綱", "纲"), ("納", "纳"), ("縱", "纵"), ("綸", "纶"), ("紛", "纷"), ("紙", "纸"),
    ("紋", "纹"), ("紡", "纺"), ("線", "线"), ("練", "练"), ("組", "组"), ("紳", "绅"),
    ("細", "细"), ("織", "织"), ("終", "终"), ("紹", "绍"), ("繹", "绎"), ("經", "经"),
    ("綁", "绑"), ("結", "结"), ("繞", "绕"), ("繪", "绘"), ("給", "给"), ("絡", "络"),
    ("絕", "绝"), ("絞", "绞"), ("統", "统"), ("繡", "绣"), ("繼", "继"), ("績", "绩"),
    ("緒", "绪"), ("續", "续"), ("繩", "绳"), ("維", "维"), ("綿", "绵"), ("綜", "综"),
    ("綠", "绿"), ("綴", "缀"), ("緬", "缅"), ("纜", "缆"), ("緝", "缉"), ("縛", "缚"),
    ("縣", "县"), ("縫", "缝"), ("縮", "缩"), ("總", "总"), ("繁", "繁"), ("網", "网"),
    ("羅", "罗"), ("罰", "罚"), ("罷", "罢"), ("罵", "骂"), ("職", "职"), ("聖", "圣"),
    ("聞", "闻"), ("聯", "联"), ("聰", "聪"), ("肅", "肃"), ("腸", "肠"), ("膚", "肤"),
    ("腎", "肾"), ("腫", "肿"), ("脹", "胀"), ("脅", "胁"), ("膽", "胆"), ("脈", "脉"),
    ("腦", "脑"), ("脫", "脱"), ("腳", "脚"), ("膩", "腻"), ("騰", "腾"), ("膠", "胶"),
    ("臉", "脸"), ("臟", "脏"), ("艦", "舰"), ("艙", "舱"), ("艱", "艰"), ("艷", "艳"),
    ("藝", "艺"), ("節", "节"), ("蘆", "芦"), ("蘋", "苹"), ("范", "范"), ("莖", "茎"),
    ("繭", "茧"), ("茲", "兹"), ("荊", "荆"), ("薦", "荐"), ("榮", "荣"), ("藥", "药"),
    ("莊", "庄"), ("華", "华"), ("菸", "烟"), ("萊", "莱"), ("螢", "萤"), ("營", "营"),
    ("蕭", "萧"), ("薩", "萨"), ("萬", "万"), ("葉", "叶"), ("著", "着"), ("蓋", "盖"),
    ("蓮", "莲"), ("蔥", "葱"), ("蔣", "蒋"), ("藍", "蓝"), ("蘇", "苏"), ("蘭", "兰"),
    ("虛", "虚"), ("號", "号"), ("虧", "亏"), ("蟲", "虫"), ("雖", "虽"), ("蝦", "虾"),
    ("蟻", "蚁"), ("蠶", "蚕"), ("蠻", "蛮"), ("蠟", "蜡"), ("衛", "卫"), ("衝", "冲"),
    ("補", "补"), ("襯", "衬"), ("襖", "袄"), ("襪", "袜"), ("襲", "袭"), ("裝", "装"),
    ("裡", "里"), ("褲", "裤"), ("見", "见"), ("規", "规"), ("覓", "觅"), ("視", "视"),
    ("覽", "览"), ("覺", "觉"), ("觀", "观"), ("觸", "触"), ("訂", "订"), ("計", "计"),
    ("訊", "讯"), ("討", "讨"), ("訓", "训"), ("託", "托"), ("記", "记"), ("訝", "讶"),
    ("訟", "讼"), ("設", "设"), ("訪", "访"), ("許", "许"), ("訴", "诉"), ("診", "诊"),
    ("註", "注"), ("證", "证"), ("評", "评"), ("詛", "诅"), ("識", "识"), ("詐", "诈"),
    ("詞", "词"), ("譯", "译"), ("試", "试"), ("詩", "诗"), ("誠", "诚"), ("話", "话"),
    ("誕", "诞"), ("詢", "询"), ("該", "该"), ("詳", "详"), ("誇", "夸"), ("誌", "志"),
    ("認", "认"), ("誓", "誓"), ("誘", "诱"), ("語", "语"), ("誤", "误"), ("誦", "诵"),
    ("說", "说"), ("誰", "谁"), ("課", "课"), ("誼", "谊"), ("調", "调"), ("談", "谈"),
    ("請", "请"), ("諒", "谅"), ("論", "论"), ("諜", "谍"), ("諧", "谐"), ("諫", "谏"),
    ("諭", "谕"), ("諮", "咨"), ("諱", "讳"), ("諷", "讽"), ("諸", "诸"), ("諺", "谚"),
    ("諾", "诺"), ("謀", "谋"), ("謂", "谓"), ("謊", "谎"), ("謎", "谜"), ("謙", "谦"),
    ("講", "讲"), ("謝", "谢"), ("謠", "谣"), ("謬", "谬"), ("謹", "谨"), ("譏", "讥"),
    ("譚", "谭"), ("譜", "谱"), ("警", "警"), ("議", "议"), ("譴", "谴"), ("護", "护"),
    ("譽", "誉"), ("讀", "读"), ("變", "变"), ("讓", "让"), ("讚", "赞"), ("豈", "岂"),
    ("貝", "贝"), ("貞", "贞"), ("負", "负"), ("財", "财"), ("貢", "贡"), ("貧", "贫"),
    ("貨", "货"), ("販", "贩"), ("貪", "贪"), ("貫", "贯"), ("責", "责"), ("貯", "贮"),
    ("貴", "贵"), ("貶", "贬"), ("買", "买"), ("貸", "贷"), ("費", "费"), ("貼", "贴"),
    ("貿", "贸"), ("賀", "贺"), ("賃", "賃"), ("賄", "贿"), ("資", "资"), ("賈", "贾"),
    ("賊", "贼"), ("賑", "赈"), ("賓", "宾"), ("賜", "赐"), ("賞", "赏"), ("賠", "赔"),
    ("賢", "贤"), ("賣", "卖"), ("賤", "贱"), ("賦", "赋"), ("質", "质"), ("賬", "账"),
    ("賭", "赌"), ("賴", "赖"), ("賺", "赚"), ("購", "购"), ("賽", "赛"), ("贈", "赠"),
    ("贊", "赞"), ("贏", "赢"), ("趙", "赵"), ("趕", "赶"), ("趨", "趋"), ("躍", "跃"),
    ("跡", "迹"), ("踐", "践"), ("蹤", "踪"), ("軀", "躯"), ("車", "车"), ("軌", "轨"),
    ("軒", "轩"), ("轉", "转"), ("輪", "轮"), ("軟", "软"), ("轟", "轰"), ("輕", "轻"),
    ("載", "载"), ("較", "较"), ("輔", "辅"), ("輛", "辆"), ("輩", "辈"), ("輝", "辉"),
    ("輯", "辑"), ("輸", "输"), ("輻", "幅"), ("輿", "舆"), ("轄", "辖"), ("辭", "辞"),
    ("辯", "辩"), ("邊", "边"), ("遼", "辽"), ("達", "达"), ("遷", "迁"), ("過", "过"),
    ("邁", "迈"), ("運", "运"), ("還", "还"), ("這", "这"), ("進", "进"), ("遠", "远"),
    ("違", "违"), ("連", "连"), ("遲", "迟"), ("跡", "迹"), ("適", "适"), ("選", "选"),
    ("遞", "递"), ("逕", "径"), ("遺", "遗"), ("遙", "遥"), ("鄧", "邓"), ("鄭", "郑"),
    ("鄰", "邻"), ("針", "针"), ("釣", "钓"), ("鈔", "钞"), ("鈕", "钮"), ("鈣", "钙"),
    ("鈴", "铃"), ("錢", "钱"), ("鑽", "钻"), ("鐵", "铁"), ("鉛", "铅"), ("銀", "银"),
    ("銅", "铜"), ("銘", "铭"), ("鏟", "铲"), ("鑄", "铸"), ("鋪", "铺"), ("鏈", "链"),
    ("銷", "销"), ("鎖", "锁"), ("鋰", "锂"), ("鍋", "锅"), ("銹", "锈"), ("鋁", "铝"),
    ("鋅", "锌"), ("鋒", "锋"), ("銳", "锐"), ("鋼", "钢"), ("錄", "录"), ("錯", "错"),
    ("錶", "表"), ("鍛", "锻"), ("鍵", "键"), ("鍾", "钟"), ("鎮", "镇"), ("鏡", "镜"),
    ("長", "长"), ("門", "门"), ("閃", "闪"), ("閉", "闭"), ("問", "问"), ("闖", "闯"),
    ("閏", "闰"), ("閑", "闲"), ("間", "间"), ("閘", "闸"), ("鬧", "闹"), ("聞", "闻"),
    ("閥", "阀"), ("閣", "阁"), ("閱", "阅"), ("闡", "阐"), ("闊", "阔"), ("關", "关"),
    ("隊", "队"), ("階", "阶"), ("隕", "陨"), ("際", "际"), ("陸", "陆"), ("陳", "陈"),
    ("墜", "坠"), ("陝", "陕"), ("陣", "阵"), ("陰", "阴"), ("陽", "阳"), ("隔", "隔"),
    ("隨", "随"), ("險", "险"), ("隱", "隐"), ("隻", "只"), ("難", "难"), ("雖", "虽"),
    ("雙", "双"), ("雜", "杂"), ("雞", "鸡"), ("離", "离"), ("雲", "云"), ("霧", "雾"),
    ("靈", "灵"), ("靜", "静"), ("鞏", "巩"), ("韋", "韦"), ("韓", "韩"), ("韻", "韵"),
    ("頁", "页"), ("頂", "顶"), ("頃", "顷"), ("項", "项"), ("順", "顺"), ("須", "须"),
    ("頌", "颂"), ("預", "预"), ("頑", "顽"), ("頒", "颁"), ("頓", "顿"), ("頗", "颇"),
    ("領", "领"), ("頭", "头"), ("頰", "颊"), ("頸", "颈"), ("頹", "颓"), ("頻", "频"),
    ("顆", "颗"), ("題", "题"), ("額", "额"), ("顏", "颜"), ("願", "愿"), ("顛", "颠"),
    ("類", "类"), ("顧", "顾"), ("顫", "颤"), ("顯", "显"), ("風", "风"), ("颳", "刮"),
    ("飄", "飘"), ("飛", "飞"), ("飢", "饥"), ("飯", "饭"), ("飲", "饮"), ("飽", "饱"),
    ("飾", "饰"), ("餃", "饺"), ("餅", "饼"), ("養", "养"), ("餓", "饿"), ("餘", "余"),
    ("館", "馆"), ("馬", "马"), ("馳", "驰"), ("馴", "驯"), ("驅", "驱"), ("駁", "驳"),
    ("驢", "驴"), ("駛", "驶"), ("駐", "驻"), ("駝", "驼"), ("駕", "驾"), ("驛", "驿"),
    ("罵", "骂"), ("驕", "骄"), ("駱", "骆"), ("駭", "骇"), ("駿", "骏"), ("騎", "骑"),
    ("騙", "骗"), ("騰", "腾"), ("騷", "骚"), ("驗", "验"), ("驚", "惊"), ("驟", "骤"),
    ("體", "体"), ("髮", "发"), ("鬆", "松"), ("鬍", "胡"), ("鬥", "斗"), ("鬱", "郁"),
    ("魚", "鱼"), ("魯", "鲁"), ("鮮", "鲜"), ("鯉", "鲤"), ("鯊", "鲨"), ("鯨", "鲸"),
    ("鳥", "鸟"), ("雞", "鸡"), ("鳴", "鸣"), ("鷗", "鸥"), ("鴉", "鸦"), ("鴨", "鸭"),
    ("鴿", "鸽"), ("鴻", "鸿"), ("鵝", "鹅"), ("鵬", "鹏"), ("鶴", "鹤"), ("鷹", "鹰"),
    ("鹽", "盐"), ("麗", "丽"), ("麥", "麦"), ("麵", "面"), ("麼", "么"), ("黃", "黄"),
    ("點", "点"), ("黨", "党"), ("齊", "齐"), ("齋", "斋"), ("齒", "齿"), ("齡", "龄"),
    ("龍", "龙"), ("龐", "庞"), ("龜", "龟"),
    ("臺", "台"), ("裏", "里"), ("製", "制"), ("準", "准"), ("乾", "干"), ("鐘", "钟"),
    ("係", "系"), ("繫", "系"), ("佔", "占"), ("迴", "回"), ("夥", "伙"), ("遊", "游"),
    ("捨", "舍"), ("彆", "别"), ("捲", "卷"), ("佈", "布"), ("採", "采"), ("摺", "折"),
    ("緻", "致"), ("籤", "签"), ("藉", "借"), ("醜", "丑"), ("燻", "熏"), ("瀋", "沈"),
    ("噹", "当"), ("闆", "板"), ("薑", "姜"), ("瞭", "了"), ("夠", "够"), ("祇", "只"),
    ("汙", "污"), ("牠", "它"), ("妳", "你"), ("麼", "么"), ("麽", "么"), ("衛", "卫"),
]
_T2S_TABLE = str.maketrans({t: s for t, s in _T2S_PAIRS if len(t) == 1 and len(s) == 1})

# Non-speech tags & special markers (HF Open ASR Leaderboard `_NON_SPEECH_TAGS` + Qwen3/SenseVoice tags)
_SPECIAL_TAG_RE = re.compile(
    r"<\|[^|>]*\|>|"
    r"\[(?:unk|unknown|noise|laughter|laugh|applause|music|inaudible|silence|crosstalk|cough|sigh|breath|gasp|music playing)\]|"
    r"<(?:unk|noise|v-noise|unl|spk:\d+)>",
    re.IGNORECASE,
)

# English contractions (Whisper `EnglishTextNormalizer` standard)
_EN_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"\bcan['’]t\b"), "cannot"),
    (re.compile(r"\bshan['’]t\b"), "shall not"),
    (re.compile(r"\blet['’]s\b"), "let us"),
    (re.compile(r"\bain['’]t\b"), "is not"),
    (re.compile(r"\by['’]all\b"), "you all"),
    (re.compile(r"\bo['’]clock\b"), "oclock"),
    (re.compile(r"\bma['’]am\b"), "madam"),
    (re.compile(r"\b([a-z]+)n['’]t\b"), r"\1 not"),
    (re.compile(r"\b([a-z]+)['’]re\b"), r"\1 are"),
    (re.compile(r"\b([a-z]+)['’]ve\b"), r"\1 have"),
    (re.compile(r"\b([a-z]+)['’]ll\b"), r"\1 will"),
    (re.compile(r"\bi['’]m\b"), "i am"),
    (re.compile(r"\b(it|that|what|who|there|here|he|she|where|when|how)['’]s\b"), r"\1 is"),
    (re.compile(r"\b([a-z]+)['’]d\b"), r"\1 would"),
    # Common UK -> US spellings
    (re.compile(r"\bcolour(s|ed|ing)?\b"), r"color\1"),
    (re.compile(r"\bfavour(s|ed|ing|ite|ites)?\b"), r"favor\1"),
    (re.compile(r"\bhonour(s|ed|ing)?\b"), r"honor\1"),
    (re.compile(r"\blabour(s|ed|ing)?\b"), r"labor\1"),
    (re.compile(r"\bneighbour(s|hood|ing)?\b"), r"neighbor\1"),
    (re.compile(r"\bsplendour(s)?\b"), r"splendor\1"),
    (re.compile(r"\bcentre(s|d)?\b"), r"center\1"),
    (re.compile(r"\bmetre(s)?\b"), r"meter\1"),
    (re.compile(r"\btheatre(s)?\b"), r"theater\1"),
    (re.compile(r"\borganis(e|ed|ing|ation|ations)\b"), r"organiz\1"),
    (re.compile(r"\brealis(e|ed|ing|ation)\b"), r"realiz\1"),
    (re.compile(r"\brecognis(e|ed|ing)\b"), r"recogniz\1"),
    (re.compile(r"\bprogramme(s)?\b"), r"program\1"),
    (re.compile(r"\btravell(ed|ing|er|ers)\b"), r"travel\1"),
    (re.compile(r"\bcancell(ed|ing)\b"), r"cancel\1"),
    (re.compile(r"\bdefenc(e|es)\b"), r"defens\1"),
    (re.compile(r"\boffenc(e|es)\b"), r"offens\1"),
    (re.compile(r"\bgrey\b"), "gray"),
]

# English & Chinese fillers (HF Leaderboard elongated regex + SpeechColab Chinese fillers)
_EN_FILLER_RE = re.compile(
    r"\b(?:u+h+m*|u+m+h*|h+m+m*|m+h+m+|e+r+m*|a+h+m*|o+h+|uh-huh|mm-hmm|unk)\b",
    re.IGNORECASE,
)
_ZH_FILLER_CHARS = {"呃", "嗯", "啊", "哦", "噢", "唔"}

# Chinese digit -> spoken Chinese numeral conversion (TN direction, matching HF & SpeechColab)
_ZH_DIGITS = "零一二三四五六七八九"
_ZH_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(?=\s*年)")
_ZH_PCT_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*%")
_ZH_ARABIC_CTX_RE = re.compile(r"(?:(?<=[\u4e00-\u9fff])|(?<=\s)|^)(\d+(?:\.\d+)?)(?=\s*[\u4e00-\u9fff])")
_ZH_ARABIC_AFTER_CJK_RE = re.compile(r"([\u4e00-\u9fff]\s*)(\d+(?:\.\d+)?)")

# English spoken number words -> Arabic digits (compact Whisper-compatible converter)
_EN_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_EN_NUM_WORDS = set(_EN_ONES) | set(_EN_TENS) | set(_EN_SCALES) | {"and"}


def _int_to_zh_spoken(n: int) -> str:
    """Convert non-negative integer to standard spoken Simplified Chinese (TN)."""
    if n == 0:
        return "零"
    if n >= 100_000_000:
        yi, rem = divmod(n, 100_000_000)
        head = _int_to_zh_spoken(yi) + "亿"
        if rem == 0:
            return head
        return head + ("零" if rem < 10_000_000 else "") + _int_to_zh_spoken(rem)
    if n >= 10_000:
        wan, rem = divmod(n, 10_000)
        head = _int_to_zh_spoken(wan) + "万"
        if rem == 0:
            return head
        return head + ("零" if rem < 1_000 else "") + _int_to_zh_spoken(rem)

    units = ["", "十", "百", "千"]
    digits = [int(c) for c in str(n)]
    L = len(digits)
    out: list[str] = []
    zero_pending = False
    for idx, d in enumerate(digits):
        pos = L - 1 - idx
        if d == 0:
            zero_pending = True
        else:
            if zero_pending and out:
                out.append("零")
            zero_pending = False
            if d == 1 and pos == 1 and L == 2:
                out.append("十")
            else:
                out.append(_ZH_DIGITS[d] + units[pos])
    return "".join(out)


def _num_str_to_zh(num_str: str) -> str:
    if "." in num_str:
        ip, fp = num_str.split(".", 1)
        left = _int_to_zh_spoken(int(ip)) if ip else "零"
        right = "".join(_ZH_DIGITS[int(c)] for c in fp if c.isdigit())
        return f"{left}点{right}"
    if len(num_str) > 1 and num_str.startswith("0"):
        return "".join(_ZH_DIGITS[int(c)] for c in num_str)
    val = int(num_str)
    if val >= 10_000_000_000:
        return "".join(_ZH_DIGITS[int(c)] for c in num_str)
    return _int_to_zh_spoken(val)


def _convert_zh_numbers(text: str) -> str:
    """Normalize Arabic digits in Chinese context to spoken Chinese TN (and 〇 -> 零)."""
    s = text.replace("〇", "零")
    # 1. 4-digit years before 年 -> digit-by-digit (2011年 -> 二零一一年)
    s = _ZH_YEAR_RE.sub(lambda m: "".join(_ZH_DIGITS[int(c)] for c in m.group(1)), s)
    # 2. Percentages in Chinese context (e.g. 15% -> 百分之十五)
    if _HAS_CJK_RE.search(s):
        s = _ZH_PCT_RE.sub(lambda m: "百分之" + _num_str_to_zh(m.group(1)), s)
        s = _ZH_ARABIC_CTX_RE.sub(lambda m: _num_str_to_zh(m.group(1)), s)
        s = _ZH_ARABIC_AFTER_CJK_RE.sub(lambda m: m.group(1) + _num_str_to_zh(m.group(2)), s)
    return s


def _convert_en_spoken_numbers(tokens: list[str]) -> list[str]:
    """Convert contiguous English spoken number phrases (e.g. 'twenty five' -> '25') to digits.

    Conservative rules so natural pronouns/articles ('one of us', 'oh no') aren't broken:
    - Converts multi-word numbers ('twenty five', 'one hundred', 'nineteen forty') and
      standalone number words >= 2 ('two'..'ninety') when in English token sequences.
    - Keeps standalone 'one' and 'oh' untouched unless part of a compound number!
    """
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok not in _EN_NUM_WORDS or tok == "and":
            out.append(tok)
            i += 1
            continue

        # Collect maximal run of English number words
        j = i
        while j < n and tokens[j] in _EN_NUM_WORDS:
            j += 1
        # Trim trailing/leading 'and'
        while j > i and tokens[j - 1] == "and":
            j -= 1
        run = tokens[i:j]

        # Guard: never convert standalone "oh" or standalone "one"
        if len(run) == 1 and run[0] in ("oh", "one"):
            out.append(run[0])
            i = j
            continue

        # Special case: spoken year like "nineteen forty" / "twenty twenty four"
        if (
            len(run) == 2
            and run[0] in _EN_ONES
            and 11 <= _EN_ONES[run[0]] <= 19
            and run[1] in _EN_TENS
        ):
            out.append(str(_EN_ONES[run[0]] * 100 + _EN_TENS[run[1]]))
            i = j
            continue
        if (
            len(run) == 3
            and run[0] in _EN_ONES
            and 11 <= _EN_ONES[run[0]] <= 19
            and run[1] in _EN_TENS
            and run[2] in _EN_ONES
            and 1 <= _EN_ONES[run[2]] <= 9
        ):
            out.append(str(_EN_ONES[run[0]] * 100 + _EN_TENS[run[1]] + _EN_ONES[run[2]]))
            i = j
            continue

        # Parse standard additive/multiplicative English number
        total = 0
        current = 0
        valid = True
        saw_digit = False
        for w in run:
            if w == "and":
                if not saw_digit:
                    valid = False
                    break
                continue
            if w in _EN_ONES:
                if w == "oh" and not saw_digit:
                    valid = False
                    break
                current += _EN_ONES[w]
                saw_digit = True
            elif w in _EN_TENS:
                current += _EN_TENS[w]
                saw_digit = True
            elif w == "hundred":
                current = (current if current > 0 else 1) * 100
                saw_digit = True
            elif w in ("thousand", "million", "billion"):
                total += (current if current > 0 else 1) * _EN_SCALES[w]
                current = 0
                saw_digit = True
            else:
                valid = False
                break

        if valid and saw_digit:
            out.append(str(total + current))
        else:
            out.extend(run)
        i = j
    return out


def _collapse_spaced_acronyms(tokens: list[str]) -> list[str]:
    """Collapse spaced single-letter sequences ('e c e' -> 'ece', 'i s m' -> 'ism').

    Follows HF Open ASR Leaderboard `EnglishAcronymNormalizer`:
    - Runs of >=2 single ASCII letters are merged into one acronym token.
    - If a length-2 run contains common standalone words 'a' or 'i', keep them split
      UNLESS it is a known tech acronym ('a i' -> 'ai', 'u i' -> 'ui', 'c i' -> 'ci').
    """
    known_2 = {"ai", "ui", "ci", "cd", "ip", "io", "id", "os", "pr", "qa", "vr", "ar", "hr", "it"}
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if len(tokens[i]) == 1 and tokens[i].isascii() and tokens[i].isalpha():
            j = i
            while j < n and len(tokens[j]) == 1 and tokens[j].isascii() and tokens[j].isalpha():
                j += 1
            run = tokens[i:j]
            if len(run) >= 3:
                out.append("".join(run))
            elif len(run) == 2:
                joined = "".join(run)
                if ("a" not in run and "i" not in run) or joined in known_2:
                    out.append(joined)
                else:
                    out.extend(run)
            else:
                out.extend(run)
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return out


def _strip_diacritics_latin(text: str) -> str:
    """Fold Latin diacritics (é->e, ü->u, ß->ss) without touching CJK."""
    s = text.replace("ß", "ss").replace("æ", "ae").replace("œ", "oe")
    out_chars: list[str] = []
    for ch in s:
        if ord(ch) < 128 or _HAS_CJK_RE.match(ch):
            out_chars.append(ch)
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            out_chars.extend(c for c in decomp if unicodedata.category(c) != "Mn")
    return "".join(out_chars)


def _to_simplified_zh(text: str) -> str:
    if not _HAS_CJK_RE.search(text):
        return text
    if _OPENCC_T2S is not None:
        return _OPENCC_T2S.convert(text)
    if _ZHCONV is not None:
        return _ZHCONV.convert(text, "zh-cn")
    return text.translate(_T2S_TABLE)


def normalize_text(text: str) -> str:
    """Raw NFKC + lowercase normalization (100% backward compatible with Evaluator v1)."""
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def normalize_standard(text: str, *, strip_fillers: bool = True) -> str:
    """Industry-standard bilingual text normalization (HF Open ASR + Whisper + SpeechColab).

    Steps:
      1. Strip non-speech / special tags (`[UNK]`, `<|...|>`, `[laughter]`, etc.)
      2. NFKC + lowercase + Traditional->Simplified Chinese (`t2s`) + Latin diacritic folding
      3. Expand English contractions & normalize UK->US spellings
      4. Strip English fillers (`uh`, `um`, `hmm`, bare `unk`) if enabled
      5. Convert Arabic numbers in Chinese context -> spoken Chinese TN (`15米 -> 十五米`)
    """
    s = unicodedata.normalize("NFKC", text or "")
    s = _SPECIAL_TAG_RE.sub(" ", s)
    s = s.strip().lower()
    if not s:
        return ""
    s = _to_simplified_zh(s)
    s = _strip_diacritics_latin(s)
    s = s.replace("’", "'").replace("‘", "'")
    for pat, repl in _EN_CONTRACTIONS:
        s = pat.sub(repl, s)
    if strip_fillers:
        s = _EN_FILLER_RE.sub(" ", s)
    s = _convert_zh_numbers(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize Chinese by character and English/numbers by word (raw Evaluator v1 mode)."""
    norm = normalize_text(text)
    if not norm:
        return []
    return _TOKEN_RE.findall(norm)


def tokenize_standard(text: str, *, strip_fillers: bool = True) -> list[str]:
    """Tokenize using industry-standard bilingual normalization (Evaluator v2)."""
    norm = normalize_standard(text, strip_fillers=strip_fillers)
    if not norm:
        return []
    raw_toks = _TOKEN_RE.findall(norm)
    # Split apostrophes/hyphens inside English tokens after contractions are expanded
    toks: list[str] = []
    for t in raw_toks:
        if _CJK_RE.match(t):
            if strip_fillers and t in _ZH_FILLER_CHARS:
                continue
            toks.append(t)
        else:
            sub = [p for p in re.split(r"['\-]+", t) if p]
            for p in sub:
                if strip_fillers and _EN_FILLER_RE.fullmatch(p):
                    continue
                toks.append(p)
    toks = _collapse_spaced_acronyms(toks)
    toks = _convert_en_spoken_numbers(toks)
    return toks


def has_repeated_ngram(tokens: list[str], n: int = 5) -> bool:
    """Return True if `tokens` contains any duplicate n-gram (Distil-Whisper 5-Dup hallucination check)."""
    if len(tokens) < n + 1:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        if ng in seen:
            return True
        seen.add(ng)
    return False


def edit_distance(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) via DP."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return (m, 0, 0, m)
    if m == 0:
        return (n, 0, n, 0)

    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                c_sub = prev[j - 1]
                c_del = prev[j]
                c_ins = curr[j - 1]
                best = min(
                    (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3]),
                    (c_del[0] + 1, c_del[1], c_del[2] + 1, c_del[3]),
                    (c_ins[0] + 1, c_ins[1], c_ins[2], c_ins[3] + 1),
                    key=lambda x: x[0],
                )
                curr[j] = best
        prev = curr
    return prev[m]


def pair_norm_mer(ref: str, hyp: str) -> float:
    """Compute single-utterance Standard Normalized MER (ideal for teacher pseudo-label filtering)."""
    r_toks = tokenize_standard(ref)
    h_toks = tokenize_standard(hyp)
    if not r_toks:
        return 0.0 if not h_toks else 1.0
    dist, *_ = edit_distance(r_toks, h_toks)
    return dist / len(r_toks)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def check_term_hit(term: str, hyp_norm: str, hyp_tokens: list[str]) -> bool:
    """Case-insensitive match supporting multi-word or symbol terms like 'git branch' or 'CI/CD'."""
    t_norm = normalize_text(term)
    if not t_norm:
        return True
    if t_norm in hyp_norm:
        return True
    t_toks = tokenize_mixed(t_norm)
    if not t_toks:
        return True
    t_compact = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", t_norm))
    h_compact = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", hyp_norm))
    if t_compact and t_compact in h_compact:
        return True
    if len(t_toks) == 1:
        return t_toks[0] in hyp_tokens
    return False


def _score_single_track(
    prompts: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    use_standard_norm: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    total_ref = 0
    total_err = 0
    total_sub = 0
    total_del = 0
    total_ins = 0

    zh_ref = 0
    zh_err = 0
    en_ref = 0
    en_err = 0

    terms_total = 0
    terms_hit = 0
    missed_terms: list[dict[str, str]] = []

    silence_total = 0
    silence_hallucinations = 0

    rep5_count = 0
    non_silence_scored = 0

    per_category: dict[str, dict[str, Any]] = {}
    worst_items: list[dict[str, Any]] = []

    tok_fn = tokenize_standard if use_standard_norm else tokenize_mixed

    for item in prompts:
        pid = item["id"]
        cat = item.get("category", "unknown")
        if pid not in predictions:
            continue

        pred = predictions[pid]
        ref_text = str(item.get("text", ""))
        hyp_text = str(pred.get("hyp", ""))

        cat_stat = per_category.setdefault(
            cat,
            {
                "count": 0,
                "ref_tokens": 0,
                "errors": 0,
                "insertions": 0,
                "rep5_hits": 0,
                "non_silence": 0,
                "terms_total": 0,
                "terms_hit": 0,
            },
        )
        cat_stat["count"] += 1

        ref_raw_toks = tokenize_mixed(ref_text)
        hyp_raw_toks = tokenize_mixed(hyp_text)

        # Silence hallucination always checks raw tokens (saying "嗯" on pure silence IS a hallucination)
        if cat == "noise_silence" or len(ref_raw_toks) == 0:
            silence_total += 1
            if len(hyp_raw_toks) > 0:
                silence_hallucinations += 1
                cat_stat["errors"] += len(hyp_raw_toks)
                worst_items.append(
                    {"id": pid, "category": cat, "mer": 1.0, "ref": ref_text, "hyp": hyp_text}
                )
            continue

        ref_toks = tok_fn(ref_text)
        hyp_toks = tok_fn(hyp_text)

        # If standard normalization empties a filler-only reference (e.g. ASCEND "呃"), skip denominator inflation
        if len(ref_toks) == 0:
            continue

        non_silence_scored += 1
        cat_stat["non_silence"] += 1
        if has_repeated_ngram(hyp_toks, 5):
            rep5_count += 1
            cat_stat["rep5_hits"] += 1

        dist, sub, dele, ins = edit_distance(ref_toks, hyp_toks)
        total_ref += len(ref_toks)
        total_err += dist
        total_sub += sub
        total_del += dele
        total_ins += ins

        cat_stat["ref_tokens"] += len(ref_toks)
        cat_stat["errors"] += dist
        cat_stat["insertions"] += ins

        ref_zh = [t for t in ref_toks if _CJK_RE.match(t)]
        hyp_zh = [t for t in hyp_toks if _CJK_RE.match(t)]
        if ref_zh:
            d_zh, *_ = edit_distance(ref_zh, hyp_zh)
            zh_ref += len(ref_zh)
            zh_err += d_zh

        ref_en = [t for t in ref_toks if _ASCII_WORD_RE.match(t)]
        hyp_en = [t for t in hyp_toks if _ASCII_WORD_RE.match(t)]
        if ref_en:
            d_en, *_ = edit_distance(ref_en, hyp_en)
            en_ref += len(ref_en)
            en_err += d_en

        hyp_norm = normalize_standard(hyp_text) if use_standard_norm else normalize_text(hyp_text)
        for term in item.get("terms", []):
            terms_total += 1
            cat_stat["terms_total"] += 1
            if check_term_hit(term, hyp_norm, hyp_toks):
                terms_hit += 1
                cat_stat["terms_hit"] += 1
            else:
                missed_terms.append({"id": pid, "term": term, "hyp": hyp_text})

        item_mer = dist / len(ref_toks)
        if dist > 0:
            worst_items.append(
                {
                    "id": pid,
                    "category": cat,
                    "mer": round(item_mer, 4),
                    "ref": ref_text,
                    "hyp": hyp_text,
                }
            )

    cat_summary: dict[str, Any] = {}
    cat_mers: list[float] = []
    for cat, st in sorted(per_category.items()):
        entry: dict[str, Any] = {"count": st["count"]}
        if st["ref_tokens"] > 0:
            c_mer = st["errors"] / st["ref_tokens"]
            cat_mers.append(c_mer)
            entry["mer"] = round(c_mer, 4)
            entry["ier"] = round(st["insertions"] / st["ref_tokens"], 4)
            entry["ref_tokens"] = st["ref_tokens"]
            entry["errors"] = st["errors"]
        if st["non_silence"] > 0:
            entry["rep_5gram_rate"] = round(st["rep5_hits"] / st["non_silence"], 4)
        if st["terms_total"] > 0:
            entry["term_recall"] = round(st["terms_hit"] / st["terms_total"], 4)
        if cat == "noise_silence" and silence_total > 0:
            entry["hallucination_rate"] = round(silence_hallucinations / silence_total, 4)
        cat_summary[cat] = entry

    macro_mer = round(sum(cat_mers) / len(cat_mers), 4) if cat_mers else None
    overall = {
        "mer": round(total_err / total_ref, 4) if total_ref else None,
        "macro_mer": macro_mer,
        "zh_cer": round(zh_err / zh_ref, 4) if zh_ref else None,
        "en_wer": round(en_err / en_ref, 4) if en_ref else None,
        "ier": round(total_ins / total_ref, 4) if total_ref else None,
        "rep_5gram_rate": round(rep5_count / non_silence_scored, 4) if non_silence_scored else None,
        "ref_tokens": total_ref,
        "errors": total_err,
        "substitutions": total_sub,
        "deletions": total_del,
        "insertions": total_ins,
        "term_recall": round(terms_hit / terms_total, 4) if terms_total else None,
        "terms_hit": terms_hit,
        "terms_total": terms_total,
        "silence_hallucination_rate": (
            round(silence_hallucinations / silence_total, 4) if silence_total else None
        ),
        "silence_hallucinations": silence_hallucinations,
        "silence_total": silence_total,
    }
    worst_items.sort(key=lambda x: x["mer"], reverse=True)
    return overall, cat_summary, worst_items, missed_terms


def score_predictions(
    prompts: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    norm_mode: str = "dual",
) -> dict[str, Any]:
    """Score predictions.

    `norm_mode`:
      - "dual" (default): returns backward-compatible raw `overall` + `per_category` AND
        industry-standard `overall_norm` + `per_category_norm`.
      - "raw": computes only raw metrics.
      - "standard": sets primary `overall` & `per_category` directly to standard-normalized metrics.
    """
    latencies_ms: list[float] = []
    ttfts_ms: list[float] = []
    rtfs: list[float] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0
    missing_ids: list[str] = []

    for item in prompts:
        pid = item["id"]
        if pid not in predictions:
            missing_ids.append(pid)
            continue
        pred = predictions[pid]
        if pred.get("infer_ms") is not None:
            infer_ms = float(pred["infer_ms"])
            latencies_ms.append(infer_ms)
            infer_sec = infer_ms / 1000.0
            if pred.get("audio_sec") is not None and float(pred["audio_sec"]) > 0:
                audio_sec = float(pred["audio_sec"])
                rtfs.append(infer_sec / audio_sec)
                total_audio_sec += audio_sec
                total_infer_sec += infer_sec
        if pred.get("ttft_ms") is not None:
            ttfts_ms.append(float(pred["ttft_ms"]))

    performance: dict[str, Any] = {
        "infer_ms_p50": round(percentile(latencies_ms, 50), 2) if latencies_ms else None,
        "infer_ms_p95": round(percentile(latencies_ms, 95), 2) if latencies_ms else None,
        "rtf_p50": round(percentile(rtfs, 50), 4) if rtfs else None,
        "rtf_p95": round(percentile(rtfs, 95), 4) if rtfs else None,
        "rtfx": round(total_audio_sec / total_infer_sec, 2) if total_infer_sec > 0 else None,
    }
    if ttfts_ms:
        performance["ttft_ms_p50"] = round(percentile(ttfts_ms, 50), 2)
        performance["ttft_ms_p95"] = round(percentile(ttfts_ms, 95), 2)

    if norm_mode == "standard":
        ov_std, cat_std, worst_std, missed_std = _score_single_track(
            prompts, predictions, use_standard_norm=True
        )
        return {
            "norm_mode": "standard",
            "scored_items": len(prompts) - len(missing_ids),
            "missing_items": len(missing_ids),
            "overall": ov_std,
            "overall_norm": ov_std,
            "performance": performance,
            "per_category": cat_std,
            "per_category_norm": cat_std,
            "top_errors": worst_std[:15],
            "missed_terms_sample": missed_std[:20],
        }

    ov_raw, cat_raw, worst_raw, missed_raw = _score_single_track(
        prompts, predictions, use_standard_norm=False
    )
    report: dict[str, Any] = {
        "norm_mode": norm_mode,
        "scored_items": len(prompts) - len(missing_ids),
        "missing_items": len(missing_ids),
        "overall": ov_raw,
        "performance": performance,
        "per_category": cat_raw,
        "top_errors": worst_raw[:15],
        "missed_terms_sample": missed_raw[:20],
    }
    if norm_mode == "dual":
        ov_std, cat_std, worst_std, _ = _score_single_track(
            prompts, predictions, use_standard_norm=True
        )
        report["overall_norm"] = ov_std
        report["per_category_norm"] = cat_std
        report["top_errors_norm"] = worst_std[:15]
    return report


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score ASR predictions on KBot nearfield bench (Evaluator v2)")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).resolve().parent / "prompts_v1.jsonl",
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--norm-mode",
        choices=("dual", "raw", "standard"),
        default="dual",
        help="dual (raw + standard norm), raw (legacy v1), or standard (industry norm only)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    prompts = load_jsonl(args.prompts)
    preds_list = load_jsonl(args.predictions)
    preds_map = {str(p["id"]): p for p in preds_list}

    report = score_predictions(prompts, preds_map, norm_mode=args.norm_mode)

    ov = report["overall"]
    perf = report["performance"]
    print(f"Scored {report['scored_items']} items (missing={report['missing_items']}, norm_mode={args.norm_mode})")
    print(
        f"  [RAW]  MER={ov['mer']}  MacroMER={ov['macro_mer']}  ZH_CER={ov['zh_cer']}  "
        f"EN_WER={ov['en_wer']}  IER={ov['ier']}  5Dup={ov['rep_5gram_rate']}  "
        f"TermRecall={ov['term_recall']} ({ov['terms_hit']}/{ov['terms_total']})  "
        f"SilenceHalluc={ov['silence_hallucination_rate']}"
    )
    if "overall_norm" in report and args.norm_mode == "dual":
        ovn = report["overall_norm"]
        print(
            f"  [NORM] MER={ovn['mer']}  MacroMER={ovn['macro_mer']}  ZH_CER={ovn['zh_cer']}  "
            f"EN_WER={ovn['en_wer']}  IER={ovn['ier']}  5Dup={ovn['rep_5gram_rate']}"
        )
    if perf["infer_ms_p50"] is not None:
        print(
            f"  Latency P50={perf['infer_ms_p50']}ms P95={perf['infer_ms_p95']}ms  "
            f"RTF P50={perf['rtf_p50']} P95={perf['rtf_p95']}  RTFx={perf['rtfx']}x"
        )
    cat_key = "per_category_norm" if ("per_category_norm" in report and args.norm_mode != "raw") else "per_category"
    for cat, st in report[cat_key].items():
        print(f"  [{cat}] {st}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed report to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
