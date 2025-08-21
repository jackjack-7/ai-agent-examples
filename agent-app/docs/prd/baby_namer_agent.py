#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baby Namer Agent — Multi‑round interactive version

Extends the previous single‑shot generator with:
- Conversation state manager
- Preference profile that updates with user feedback
- Guided prompts each round to steer user actions
- Loop until convergence (user picks final name)
"""
from __future__ import annotations
import json
import random
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Iterable, Set

@dataclass
class UserBrief:
    gender: str
    keywords: List[str]
    banned_chars: List[str] = field(default_factory=list)
    special_reqs: Optional[str] = None

@dataclass
class PreferenceProfile:
    style_weights: Dict[str, float] = field(default_factory=lambda: {
        "古典雅致": 0.2,
        "自然意象": 0.2,
        "美德品质": 0.2,
        "阳光现代": 0.2,
        "独特个性": 0.2,
    })
    tone_pref: Optional[str] = None
    meaning_keywords: Set[str] = field(default_factory=set)
    liked: Set[str] = field(default_factory=set)
    disliked: Set[str] = field(default_factory=set)

@dataclass
class NameIdea:
    name: str
    style: str
    gloss: str

class ConversationManager:
    def __init__(self, llm, emb):
        self.llm = llm
        self.emb = emb
        self.history: List[NameIdea] = []
        self.profile = PreferenceProfile()

    def update_profile_with_feedback(self, liked: List[str], disliked: List[str]):
        self.profile.liked.update(liked)
        self.profile.disliked.update(disliked)
        # Adjust style weights based on liked/disliked
        for idea in self.history:
            if idea.name in liked:
                self.profile.style_weights[idea.style] += 0.05
            if idea.name in disliked:
                self.profile.style_weights[idea.style] -= 0.05
        # Normalize weights
        total = sum(self.profile.style_weights.values())
        for k in self.profile.style_weights:
            self.profile.style_weights[k] = max(0.05, self.profile.style_weights[k] / total)

    def build_prompt(self, brief: UserBrief) -> str:
        weights_str = ", ".join(f"{k}:{v:.2f}" for k, v in self.profile.style_weights.items())
        liked_str = "、".join(self.profile.liked) or "(无)"
        disliked_str = "、".join(self.profile.disliked) or "(无)"
        return f"""
你是一个专业的新生儿起名顾问，需要在多轮对话中帮助用户最终选出心仪的名字。
根据当前的偏好画像（风格权重：{weights_str}），结合用户信息生成 8~12 个名字，并附简短释义。
偏好画像：
- 喜欢的名字：{liked_str}
- 不喜欢的名字：{disliked_str}
- 偏好关键词：{'、'.join(brief.keywords)}
- 性别：{brief.gender}
- 特殊要求：{brief.special_reqs or '(无)'}
要求：
- 每个名字 2~3 个汉字，寓意积极，避免禁用字（{ '、'.join(brief.banned_chars) or '无' }）。
- 输出严格 JSON 数组，每个元素包含 name, gloss, style。
- 最后附一行引导语，引导用户收藏/拒绝/回答一个偏好问题。
"""

    def parse_output(self, raw: str) -> (List[NameIdea], str):
        try:
            lines = raw.strip().splitlines()
            guide_line = ""
            if lines and not lines[0].startswith("["):
                # guide line is last line
                guide_line = lines[-1]
                json_part = "\n".join(lines[:-1])
            else:
                json_part = raw
            data = json.loads(json_part)
        except Exception:
            return [], ""
        ideas = [NameIdea(name=i["name"], style=i["style"], gloss=i["gloss"]) for i in data]
        self.history.extend(ideas)
        return ideas, guide_line

    def next_round(self, brief: UserBrief) -> (List[NameIdea], str):
        prompt = self.build_prompt(brief)
        raw = self.llm.generate(prompt=prompt, n=1, temperature=1.1, top_p=0.9, presence_penalty=0.8, frequency_penalty=0.7)
        return self.parse_output(raw)

# Dummy LLM and Embedding providers for testing
class DummyLLM:
    def generate(self, **kwargs):
        sample = [
            {"name": "清言", "gloss": "清澈温润，言行雅正", "style": "古典雅致"},
            {"name": "岚溪", "gloss": "山岚清溪，静谧悠远", "style": "自然意象"},
            {"name": "晨曦", "gloss": "清晨初光，明朗向上", "style": "阳光现代"},
        ]
        return json.dumps(sample, ensure_ascii=False) + "\n引导语：请收藏喜欢的名字，或告诉我不喜欢的。"

class DummyEmb:
    def embed(self, texts: List[str]):
        return [[random.random() for _ in range(16)] for _ in texts]

if __name__ == "__main__":
    brief = UserBrief(gender="女", keywords=["温柔", "智慧", "自然"], banned_chars=["丽"], special_reqs="不超过2个字")
    cm = ConversationManager(DummyLLM(), DummyEmb())
    ideas, guide = cm.next_round(brief)
    print("候选名字：")
    for i in ideas:
        print(f"{i.name} - {i.gloss} ({i.style})")
    print(guide)


# ================= Multi‑turn Dialogue Manager =================
from enum import Enum, auto

class Phase(Enum):
    DIVERGE = auto()   # 发散
    DISCOVER = auto()  # 偏好发现
    CONVERGE = auto()  # 收敛
    DECIDE = auto()    # 定名

@dataclass
class PreferenceProfile:
    # 动态偏好画像（会随用户反馈更新）
    style_weights: Dict[str, float] = field(default_factory=lambda: {
        "古典雅致": 0.2, "自然意象": 0.2, "美德品质": 0.2, "阳光现代": 0.2, "独特个性": 0.2,
    })
    tone_pref: Optional[str] = None          # e.g., "平仄交替"、"柔和平平" 等
    meaning_keywords: List[str] = field(default_factory=list)
    must_have_chars: Set[str] = field(default_factory=set)
    banned_chars: Set[str] = field(default_factory=set)
    exploration_rate: float = 0.25           # ε‑greedy 的 ε，随阶段变化

    def normalize(self):
        s = sum(self.style_weights.values()) or 1.0
        for k in list(self.style_weights.keys()):
            self.style_weights[k] = max(0.0, self.style_weights[k])
        s = sum(self.style_weights.values()) or 1.0
        for k in self.style_weights:
            self.style_weights[k] /= s

class FeedbackType(Enum):
    LIKE = auto()
    DISLIKE = auto()
    SKIP = auto()

@dataclass
class Feedback:
    name: str
    style: str
    feedback: FeedbackType
    comment: Optional[str] = None

@dataclass
class DialogueTurn:
    phase: Phase
    shown: List[NameIdea]
    guidance: str

class ConversationManager:
    """Manages multi‑turn naming journey: state → generate → collect feedback → update."""

    def __init__(self, agent: BabyNamerAgent, brief: UserBrief, filters: Filters):
        self.agent = agent
        self.brief = brief
        self.filters = filters
        self.phase = Phase.DIVERGE
        self.pref = PreferenceProfile(banned_chars=set(filters.taboo_chars),
                                      must_have_chars=set())
        self.history_shown: List[str] = []
        self.likes: List[Feedback] = []
        self.dislikes: List[Feedback] = []
        self.round = 0

    # ---- Public: advance one step and get a new batch + guidance ----
    def next_turn(self) -> DialogueTurn:
        self.round += 1
        # adjust exploration by phase
        if self.phase == Phase.DIVERGE:
            self.pref.exploration_rate = 0.35
        elif self.phase == Phase.DISCOVER:
            self.pref.exploration_rate = 0.25
        elif self.phase == Phase.CONVERGE:
            self.pref.exploration_rate = 0.15
        else:
            self.pref.exploration_rate = 0.05

        # pick styles according to weights with ε exploration
        styles = self._sample_styles(self.agent.cfg.style_buckets)
        # temporarily bias agent config per turn (soft override via prompt)
        items = self.agent.run(self.brief, self.filters, history_shown=self.history_shown)
        # filter to selected styles if available
        picked = [x for x in items if x.style in styles]
        if len(picked) < 12:
            picked = items[:12]

        # record shown names to avoid repetition later
        self.history_shown.extend([x.name for x in picked])

        guidance = self._build_guidance(picked)
        return DialogueTurn(phase=self.phase, shown=picked, guidance=guidance)

    # ---- Public: apply user feedback and update state ----
    def apply_feedback(self, feedbacks: List[Feedback]):
        for fb in feedbacks:
            if fb.feedback == FeedbackType.LIKE:
                self.likes.append(fb)
                self.pref.style_weights[fb.style] = self.pref.style_weights.get(fb.style, 0.0) + 0.15
                # extract possible meaning/tone hints from comment
                if fb.comment:
                    self._mine_keywords_from_text(fb.comment)
            elif fb.feedback == FeedbackType.DISLIKE:
                self.dislikes.append(fb)
                self.pref.style_weights[fb.style] = self.pref.style_weights.get(fb.style, 0.0) - 0.12
                if fb.comment:
                    self._mine_banned_from_text(fb.comment)
        self.pref.normalize()
        self._maybe_advance_phase()

    # ---- Internal helpers ----
    def _sample_styles(self, buckets: List[str]) -> List[str]:
        # ε‑greedy: with prob ε sample uniformly; otherwise sample by weights
        eps = self.pref.exploration_rate
        if random.random() < eps:
            return random.sample(buckets, k=min(3, len(buckets)))
        # weighted sample 3 distinct styles
        weights = [self.pref.style_weights.get(b, 0.2) for b in buckets]
        out = []
        pool = list(zip(buckets, weights))
        for _ in range(min(3, len(pool))):
            total = sum(w for _, w in pool) or 1.0
            r = random.random() * total
            acc = 0.0
            for i, (b, w) in enumerate(pool):
                acc += w
                if r <= acc:
                    out.append(b)
                    pool.pop(i)
                    break
        return out or buckets

    def _build_guidance(self, shown: List[NameIdea]) -> str:
        # Summarize micro‑insights and ask one crisp question based on phase
        style_count: Dict[str, int] = {}
        for x in shown:
            style_count[x.style] = style_count.get(x.style, 0) + 1
        top_style = max(style_count, key=style_count.get)

        if self.phase == Phase.DIVERGE:
            return f"先随意挑 2~3 个喜欢的（点❤️），也可以点‘换一批’。你是更偏向{top_style}，还是想看更现代/更古典的？"
        if self.phase == Phase.DISCOVER:
            return "我会基于你收藏的风格加权生成。声音上你更喜欢平仄交替，还是更柔和的平平？回复一个就好。"
        if self.phase == Phase.CONVERGE:
            return "我可以对你收藏的名字做 1~2 个细微变体（换一个字或调声调）。告诉我：想固定哪个字，或是压缩到 2 个字？"
        return "我们进入最后选择。把最喜欢的 3 个放到对比区，我会列出寓意、出典、搭配与签名字形，帮你做最终决定。"

    def _maybe_advance_phase(self):
        # simple heuristics to move across phases
        like_cnt = len(self.likes)
        if self.phase == Phase.DIVERGE and like_cnt >= 6:
            self.phase = Phase.DISCOVER
        elif self.phase == Phase.DISCOVER and like_cnt >= 12:
            self.phase = Phase.CONVERGE
        elif self.phase == Phase.CONVERGE and like_cnt >= 18:
            self.phase = Phase.DECIDE

    def _mine_keywords_from_text(self, text: str):
        # naive extraction; in production call an LLM or keyword extractor
        for kw in ["自然", "温柔", "阳光", "学术", "典雅", "坚韧", "智慧", "星辰", "花木", "山海"]:
            if kw in text and kw not in self.pref.meaning_keywords:
                self.pref.meaning_keywords.append(kw)

    def _mine_banned_from_text(self, text: str):
        # simple pattern: “不要X字/不要X风格/太某某”
        m = re.findall(r"不要([一-鿿])字", text)
        for ch in m:
            self.pref.banned_chars.add(ch)

# ---------- Example dialogue loop (for integration) ----------

def example_conversation_loop():
    brief = UserBrief(gender="未定", keywords=["自然", "智慧"], banned_chars=[], special_reqs=None)
    agent = BabyNamerAgent(DummyLLM(), DummyEmb(), GenConfig())
    mgr = ConversationManager(agent, brief, Filters())

    # Turn 1: system shows a batch + guidance
    turn = mgr.next_turn()
    print(f"Phase: {turn.phase.name}
Guidance: {turn.guidance}")
    # Simulate feedback: like first two, dislike one
    fb = [
        Feedback(name=turn.shown[0].name, style=turn.shown[0].style, feedback=FeedbackType.LIKE),
        Feedback(name=turn.shown[1].name, style=turn.shown[1].style, feedback=FeedbackType.LIKE, comment="喜欢自然意象，柔和一点"),
        Feedback(name=turn.shown[2].name, style=turn.shown[2].style, feedback=FeedbackType.DISLIKE, comment="不要X字"),
    ]
    mgr.apply_feedback(fb)

    # Turn 2
    turn2 = mgr.next_turn()
    print(f"Phase: {turn2.phase.name}
Guidance: {turn2.guidance}")

if __name__ == "__main__":
    # Uncomment to test dialogue loop
    # example_conversation_loop()
    pass
