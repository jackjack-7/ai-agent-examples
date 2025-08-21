import random
import itertools
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from agno.tools import Toolkit


@dataclass
class TemplateConfig:
    """模板配置类"""
    cultural_source: str
    style_category: str 
    phonetic_pattern: str
    description: str


@dataclass
class DiversityParams:
    """多样性参数配置"""
    temperature: float
    presence_penalty: float
    frequency_penalty: float
    top_p: float


class DiversityStrategyToolkit(Toolkit):
    """多样性策略工具包 - 实现文档中的随机组合策略"""

    def __init__(self):
        super().__init__(name="diversity_strategy")
        
        # 文化来源维度
        self.cultural_sources = {
            "经典诗词": ["唐诗", "宋词", "诗经", "楚辞", "古文观止"],
            "自然意象": ["山水", "花木", "四季", "天象", "动物"],
            "美德品质": ["仁义", "礼智", "信诚", "慧德", "温良"],
            "现代感": ["时尚音韵", "积极向上", "国际化", "简约美"],
            "地方文化": ["江南", "塞北", "巴蜀", "岭南", "中原"]
        }
        
        # 风格类别
        self.style_categories = {
            "古典雅致": ["平仄和谐", "诗文典雅", "文人气质", "书香门第"],
            "自然清新": ["山水画意", "花鸟风月", "清新脱俗", "返璞归真"],
            "品德寓意": ["品德修养", "精神品质", "道德理想", "人格魅力"],
            "阳光现代": ["简洁有力", "时代感强", "朝气蓬勃", "积极向上"],
            "独特个性": ["少见雅字", "独特韵味", "与众不同", "个性鲜明"]
        }
        
        # 音律特征
        self.phonetic_patterns = {
            "平平": ["温和柔美", "舒缓悠扬"],
            "平仄": ["起伏有致", "韵律优美"],
            "仄平": ["先抑后扬", "渐入佳境"],
            "仄仄": ["铿锵有力", "掷地有声"],
            "开口音": ["开朗明亮", "响亮悦耳"],
            "闭口音": ["含蓄内敛", "温润如玉"],
            "双声": ["音韵和谐", "朗朗上口"],
            "叠韵": ["回环往复", "余音绕梁"]
        }
        
        # 预定义模板组合
        self.template_combinations = [
            ("自然意象", "美德品质"),
            ("经典诗词", "古典雅致"),
            ("现代感", "阳光现代"),
            ("地方文化", "独特个性"),
            ("美德品质", "自然清新"),
            ("经典诗词", "品德寓意"),
            ("自然意象", "独特个性"),
            ("现代感", "品德寓意")
        ]

    def generate_random_templates(self, stage: str = "探索", preferences: str = "{}", count: int = 12) -> str:
        """
        生成随机模板矩阵
        
        Args:
            stage: 对话阶段 (探索/偏好发现/收敛/定名)
            preferences: 用户偏好权重JSON字符串
            count: 生成数量
            
        Returns:
            模板矩阵描述字符串
        """
        try:
            user_preferences = json.loads(preferences) if preferences != "{}" else {}
        except:
            user_preferences = {}
            
        templates = []
        
        if stage == "探索":
            # 探索阶段：最大多样性，均匀分布
            combinations = list(itertools.product(
                self.cultural_sources.keys(),
                self.style_categories.keys(),
                self.phonetic_patterns.keys()
            ))
            random.shuffle(combinations)
            
            for i in range(min(count, len(combinations))):
                cultural, style, phonetic = combinations[i]
                templates.append(TemplateConfig(
                    cultural_source=cultural,
                    style_category=style,
                    phonetic_pattern=phonetic,
                    description=f"融合{cultural}与{style}，音律{phonetic}"
                ))
                
        elif stage == "偏好发现":
            # 偏好发现阶段：基于初步偏好加权随机
            weighted_combinations = []
            for cultural in self.cultural_sources.keys():
                for style in self.style_categories.keys():
                    weight = user_preferences.get(f"{cultural}_{style}", 1.0)
                    for phonetic in self.phonetic_patterns.keys():
                        weighted_combinations.append((cultural, style, phonetic, weight))
            
            # 按权重采样
            selected = random.choices(
                weighted_combinations,
                weights=[w[3] for w in weighted_combinations],
                k=count
            )
            
            for cultural, style, phonetic, _ in selected:
                templates.append(TemplateConfig(
                    cultural_source=cultural,
                    style_category=style,
                    phonetic_pattern=phonetic,
                    description=f"基于偏好：{cultural}+{style}，{phonetic}音律"
                ))
                
        elif stage == "收敛":
            # 收敛阶段：聚焦用户确认的偏好
            top_preferences = sorted(
                user_preferences.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:3]
            
            for pref_key, weight in top_preferences:
                if '_' in pref_key:
                    cultural, style = pref_key.split('_', 1)
                    # 为每个偏好生成多个音律变体
                    for phonetic in random.sample(list(self.phonetic_patterns.keys()), 2):
                        templates.append(TemplateConfig(
                            cultural_source=cultural,
                            style_category=style,
                            phonetic_pattern=phonetic,
                            description=f"精选：{cultural}×{style}，{phonetic}变体"
                        ))
                        
        elif stage == "定名":
            # 定名阶段：最匹配的精品模板
            if user_preferences:
                best_match = max(user_preferences.items(), key=lambda x: x[1])
                cultural, style = best_match[0].split('_', 1)
                
                # 为最佳匹配生成多个精品变体
                for phonetic in ["平仄", "仄平", "开口音"]:  # 选择经典音律
                    templates.append(TemplateConfig(
                        cultural_source=cultural,
                        style_category=style,
                        phonetic_pattern=phonetic,
                        description=f"最佳匹配：{cultural}×{style}，{phonetic}精调"
                    ))
        
        # 格式化输出为字符串
        result = f"## 生成的{stage}阶段模板矩阵 ({len(templates)}个)\n\n"
        for i, template in enumerate(templates[:count], 1):
            result += f"**模板{i}**: {template.description}\n"
            result += f"- 文化来源: {template.cultural_source}\n"
            result += f"- 风格类别: {template.style_category}\n" 
            result += f"- 音律特征: {template.phonetic_pattern}\n\n"
            
        return result

    def generate_diversity_params(self, stage: str = "探索") -> str:
        """
        生成多样性参数配置
        
        Args:
            stage: 对话阶段 (探索/偏好发现/收敛/定名)
            
        Returns:
            参数配置描述字符串
        """
        base_params = {
            "探索": {
                "temperature_range": (0.9, 1.3),
                "presence_penalty_range": (0.6, 1.0),
                "frequency_penalty_range": (0.5, 0.8),
                "top_p_range": (0.85, 0.95)
            },
            "偏好发现": {
                "temperature_range": (0.8, 1.1),
                "presence_penalty_range": (0.5, 0.8),
                "frequency_penalty_range": (0.4, 0.7),
                "top_p_range": (0.8, 0.9)
            },
            "收敛": {
                "temperature_range": (0.7, 0.9),
                "presence_penalty_range": (0.4, 0.6),
                "frequency_penalty_range": (0.3, 0.5),
                "top_p_range": (0.75, 0.85)
            },
            "定名": {
                "temperature_range": (0.6, 0.8),
                "presence_penalty_range": (0.3, 0.5),
                "frequency_penalty_range": (0.2, 0.4),
                "top_p_range": (0.7, 0.8)
            }
        }
        
        params_config = base_params.get(stage, base_params["探索"])
        
        # 生成3组不同的参数配置
        param_sets = []
        for i in range(3):
            param_sets.append(DiversityParams(
                temperature=round(random.uniform(*params_config["temperature_range"]), 2),
                presence_penalty=round(random.uniform(*params_config["presence_penalty_range"]), 2),
                frequency_penalty=round(random.uniform(*params_config["frequency_penalty_range"]), 2),
                top_p=round(random.uniform(*params_config["top_p_range"]), 2)
            ))
            
        # 格式化输出为字符串
        result = f"## {stage}阶段多样性参数配置\n\n"
        for i, params in enumerate(param_sets, 1):
            result += f"**参数组{i}**:\n"
            result += f"- Temperature: {params.temperature}\n"
            result += f"- Presence Penalty: {params.presence_penalty}\n"
            result += f"- Frequency Penalty: {params.frequency_penalty}\n"
            result += f"- Top P: {params.top_p}\n\n"
            
        return result

    def expand_themes(self, keywords: str, count: int = 5) -> str:
        """
        主题扩展 - 根据基础关键词扩展相邻主题
        
        Args:
            keywords: 基础关键词字符串，逗号分隔
            count: 扩展数量
            
        Returns:
            扩展后的主题关键词字符串
        """
        theme_graph = {
            "温柔": ["柔美", "轻柔", "温和", "婉约", "淡雅"],
            "智慧": ["聪慧", "睿智", "明智", "博学", "通达"],
            "自然": ["清新", "纯净", "朴素", "天然", "原始"],
            "坚强": ["刚毅", "坚韧", "勇敢", "果断", "不屈"],
            "优雅": ["高雅", "典雅", "文雅", "雅致", "端庄"],
            "活泼": ["灵动", "生动", "活跃", "欢快", "明朗"],
            "安静": ["宁静", "平和", "恬静", "安详", "静谧"],
            "希望": ["憧憬", "期待", "向往", "梦想", "愿景"]
        }
        
        keyword_list = [k.strip() for k in keywords.split(',') if k.strip()]
        expanded = set(keyword_list)
        
        for keyword in keyword_list:
            if keyword in theme_graph:
                # 随机选择相邻主题
                adjacent = random.sample(
                    theme_graph[keyword], 
                    min(2, len(theme_graph[keyword]))
                )
                expanded.update(adjacent)
        
        # 如果还不够，添加一些通用的美好词汇
        if len(expanded) < count:
            universal_themes = ["美好", "幸福", "快乐", "成功", "健康", "和谐", "光明", "未来"]
            remaining = count - len(expanded)
            expanded.update(random.sample(universal_themes, min(remaining, len(universal_themes))))
            
        return f"主题扩展结果: {', '.join(list(expanded)[:count])}"

    def create_template_instruction(
        self,
        cultural_source: str,
        style_category: str, 
        phonetic_pattern: str,
        themes: str,
        temperature: float = 1.0,
        presence_penalty: float = 0.7,
        avoid_names: str = ""
    ) -> str:
        """
        创建风格模板指令
        
        Args:
            cultural_source: 文化来源
            style_category: 风格类别
            phonetic_pattern: 音律特征
            themes: 主题关键词，逗号分隔
            temperature: 创造性参数
            presence_penalty: 存在惩罚
            avoid_names: 避免的名字，逗号分隔
            
        Returns:
            详细的生成指令字符串
        """
        template = TemplateConfig(
            cultural_source=cultural_source,
            style_category=style_category,
            phonetic_pattern=phonetic_pattern,
            description=f"{cultural_source}+{style_category}+{phonetic_pattern}"
        )
        
        theme_list = [t.strip() for t in themes.split(',') if t.strip()]
        avoid_list = [n.strip() for n in avoid_names.split(',') if n.strip()]
        
        cultural_details = random.choice(self.cultural_sources[template.cultural_source])
        style_details = random.choice(self.style_categories[template.style_category])
        phonetic_details = random.choice(self.phonetic_patterns[template.phonetic_pattern])
        
        instruction = f"""
## 风格模板指令

**文化来源**: {template.cultural_source} - {cultural_details}
**风格类别**: {template.style_category} - {style_details}  
**音律特征**: {template.phonetic_pattern} - {phonetic_details}

**主题关键词**: {', '.join(theme_list)}

**生成参数**:
- Temperature: {temperature}
- Presence Penalty: {presence_penalty}
- Frequency Penalty: 0.5
- Top P: 0.9

**避免重复**: {', '.join(avoid_list) if avoid_list else '无'}

**具体要求**:
1. 严格按照{template.cultural_source}的文化特色选字
2. 体现{template.style_category}的审美风格
3. 确保{template.phonetic_pattern}的音律特征
4. 融入提供的主题关键词寓意
5. 避免使用已列出的重复名字
6. 每个名字提供准确的拼音和2行释义

按此模板生成2-3个高质量名字。
"""
        
        return instruction

