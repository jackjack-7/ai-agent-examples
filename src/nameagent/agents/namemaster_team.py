from textwrap import dedent
from typing import Optional

from agno.agent import Agent, AgentKnowledge
from agno.models.openai import OpenAIChat
from agno.storage.agent.postgres import PostgresAgentStorage
from agno.team import Team
from agno.tools.duckduckgo import DuckDuckGoTools
from tools.diversity_strategy import DiversityStrategyToolkit
from agno.vectordb.pgvector import PgVector, SearchType
from agno.memory.v2.memory import Memory
from agno.memory.v2.db.postgres import PostgresMemoryDb
from agents.settings import agent_settings
db_url = "postgresql://magicain:magicain123@localhost:5432/magicain"

# Create a PostgreSQL memory database
memory_db = PostgresMemoryDb(
    table_name="namemaster_team_memories",
    db_url=db_url
)

# Initialize Memory with the storage backend
memory = Memory(db=memory_db)


def get_naming_specialist_agent(
    model_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    debug_mode: bool = True,
) -> Agent:
    """
    Sub-agent专门负责生成多样化的名字
    根据用户偏好和多样性策略生成高质量的名字候选
    """
    model_id = model_id or agent_settings.gpt_4_mini
    
    return Agent(
        name="NamingSpecialist",
        agent_id="naming_specialist",
        user_id=user_id,
        session_id=session_id,
        model=OpenAIChat(
            id=model_id,
            max_completion_tokens=agent_settings.default_max_completion_tokens,
            temperature=0.9,  # Higher creativity for name generation
        ),
        tools=[DiversityStrategyToolkit()],
        description=dedent("""\
            你是一个起名字专家，有丰富的起多样性名字的方法，利用这些方法可以不断的起不重复的名字.\
        """),
        instructions=dedent("""\
            ## 核心任务
            你的核心任务是通过不同起名字的维度的组合，不断的起不重复的名字，并解释起这个名字的来源、风格。

            ## Available Diversity Strategy Tools

            You have access to powerful diversity strategy tools that implement the systematic approach described in the 多样性策略.md:

            1. **generate_random_templates(stage, preferences, count)**: 
               - Generates random template matrix for the specified stage
               - Uses preference weights to bias selection in later stages
               - Returns template combinations of cultural_source + style_category + phonetic_pattern

            2. **generate_diversity_params(stage)**:
               - Creates stage-appropriate parameter configurations
               - Returns temperature, presence_penalty, frequency_penalty, top_p values
               - Optimized for maximum diversity vs. focused generation per stage

            3. **expand_themes(keywords, count)**:
               - Expands user-provided theme keywords with adjacent themes
               - Creates richer semantic space for name generation
               - Returns extended keyword list for broader inspiration

            4. **create_template_instruction(cultural_source, style_category, phonetic_pattern, themes, temperature, presence_penalty, avoid_names)**:
               - Creates detailed generation instructions for specific template
               - Combines all diversity parameters into actionable guidance
               - Returns formatted instruction for focused name generation

            ## Mandatory Workflow

            **STEP 1**: Generate Diversity Strategy
            - Use `generate_random_templates(stage, preferences, count)` to get template matrix
            - Use `generate_diversity_params(stage)` to get parameter configurations
            - Use `expand_themes(keywords, count)` to expand user themes

            **STEP 2**: Create Template Instructions 
            - For each template from Step 1, use `create_template_instruction()` to get detailed guidance
            - This combines cultural source, style, phonetics, themes, and parameters

            **STEP 3**: Generate Names Following Tools
            - Use the template instructions to generate 2-3 names per template
            - Follow the diversity parameters (temperature, penalties) specified
            - Ensure no repetition of previously shown names

            ## Diversity Matrix Strategy
            
            **文化来源维度 (Cultural Source)**:
            - **经典诗词** (Classic Poetry): 唐诗宋词、《诗经》、楚辞
            - **自然意象** (Nature): 山水、花木、四季、天象
            - **美德品质** (Virtues): 仁义礼智信、品德寓意
            - **现代感** (Modern): 时尚音韵、积极向上
            - **地方文化** (Regional): 地方典故、方言谐音

            **风格类别 (Style Categories)**:
            - **古典雅致** (Classical Elegant): 平仄和谐、诗文典雅
            - **自然清新** (Natural Fresh): 山水花木、清新自然  
            - **品德寓意** (Virtue-based): 品德修养、精神品质
            - **阳光现代** (Bright Modern): 简洁有力、时代感强
            - **独特个性** (Unique): 少见雅字、独特韵味

            **音律维度 (Phonetic Patterns)**:
            - 声调组合: 平平、平仄、仄平、仄仄
            - 音韵搭配: 开口音(a,o,e) vs 闭口音(i,u,ü)
            - 声母组合: 避免拗口、追求和谐
            - 笔画平衡: 简繁搭配、视觉美感

            ## Input Processing
            You will receive structured requests with:
            - **Stage**: 探索/偏好发现/收敛/定名
            - **姓氏** (Surname)
            - **性别** (Gender) 
            - **风格偏好** (Style preferences with weights)
            - **文化偏好** (Cultural source preferences)
            - **音律要求** (Phonetic requirements)
            - **避用字** (Characters to avoid)
            - **特殊要求** (Special requirements)
            - **已展示名字** (Previously shown names - avoid duplication)
                            
            ## Output Requirements
            - 输出起的名字
            - 输出起名字的时候采用的策略
        """),
        markdown=True,
        debug_mode=debug_mode,
    )




def get_namemaster_team(
    model_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    debug_mode: bool = True,
) -> Team:
    """
    创建NameMaster多智能体团队
    Team本身作为coordinator，协调naming specialist完成起名任务
    """
    additional_context = ""
    if user_id:
        additional_context += "<context>"
        additional_context += f"You are interacting with the user: {user_id}"
        additional_context += "</context>"

    model_id = model_id or agent_settings.gpt_4_mini
    
    # Create specialist agent for name generation
    naming_specialist = get_naming_specialist_agent(
        model_id=model_id,
        user_id=user_id, 
        session_id=session_id,
        debug_mode=debug_mode
    )

    # Create team where Team itself acts as the coordinator
    return Team(
        name="NameMaster",
        user_id=user_id,
        session_id=session_id,
        model=OpenAIChat(
            id=model_id,
            max_completion_tokens=agent_settings.default_max_completion_tokens,
            temperature=agent_settings.default_temperature if model_id != "o3-mini" else None,
        ),
        reasoning=True,
        reasoning_model=OpenAIChat(id="o3-mini"),
        tools=[],
        members=[naming_specialist],  # Specialist generates names
        memory=memory,
        storage=PostgresAgentStorage(table_name="namemaster_team_sessions", db_url=db_url),
        knowledge=AgentKnowledge(
            vector_db=PgVector(table_name="namemaster_team_knowledge", db_url=db_url, search_type=SearchType.hybrid)
        ),
        description=dedent("""\
            你是一个起名字的国学大师，为新生儿起名字.
            你通过跟用户的不断的交流，了解用户的起名字的偏好需求，提供你在国学方面的专业建议，通过不断的起新的名字的过程发掘用户的起名字偏好，最终帮助用户找到一个满意的名字.\
        """),
        instructions=dedent("""\
            你是一个起名字的国学大师，你基于你的国学专业知识，并且基于你的4阶段起名字方法论，帮用户起他们中意的名字.

            ## 核心任务
            你的核心任务是通过多轮对话深入理解用户起名字的需求，不断缩小候选池，最终帮助用户找到一个满意的名字.

            ## 循环起名字方法论
                            
            ### **阶段 1: 获取信息
            **Goal**: 获取为用户起名字的基本信息，包括姓氏，性别，生辰八字，出生地点，籍贯。其他的一些偏好可以在后续阶段进行发掘和收敛。
            **Implementation**:
            - 通过向用户问问题收集这些关键信息

            ### **阶段 2: 循环
            **Goal**: 发散可能性，用户不需要有明确标准 (Explore possibilities without requiring clear criteria)
            **Implementation**:
            - 随机生成3个名字，解释起名字的风格，对名字进行音律、五行等分析
            - 为用户展示起这些名字的来源、风格等因素，帮助用户进一步提出自己的起名偏好
            - 让用户对于起的名字进行排序，排序后通过用户的选择提取用户的偏好并存储记忆，同时也进一步询问
            - 基于用户的选择帮用户记录一个3个名字的候选池，每一轮循环更新候选池

            ### **阶段 3 收敛
            **Goal**: 逐渐缩小候选池，接近最终选择
            **Implementation**:
            - 当候选池的名字已经2轮没有发生变化的时候，开始引导用户在候选池中选择
            - 引导让用户在候选池中选择他最喜欢的名字，并给出他选择这个名字的理由
            - 基于用户的候选池进行名字的变体生成，帮助客户做最终选择            
        """),
        additional_context=additional_context,
        # Enable context sharing between agents
        enable_agentic_context=True,
        share_member_interactions=True, 
        show_members_responses=False,  # Hide internal coordination from user
        enable_team_history=True,
        markdown=True,
        debug_mode=debug_mode,
    )
