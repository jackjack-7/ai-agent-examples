import asyncio

import nest_asyncio
import streamlit as st
from agno.team import Team
from agno.memory.agent import AgentRun
from agno.tools.streamlit.components import check_password
from agno.utils.log import logger

from agents.namemaster_team import get_namemaster_team
from ui.css import CUSTOM_CSS
from ui.utils import (
    about_agno,
    add_message,
    display_tool_calls,
    example_inputs,
    initialize_agent_session_state,
    knowledge_widget,
    selected_model,
    session_selector,
    utilities_widget,
)

nest_asyncio.apply()

st.set_page_config(
    page_title="NameMaster: Chinese Naming Expert",
    page_icon="👶",
    layout="wide",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
agent_name = "namemaster"


async def header():
    st.markdown("<h1 class='heading'>NameMaster 👶</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='subheading'>专业的中文起名大师 - Expert in Chinese naming traditions with advanced memory for personalized service across conversations.</p>",
        unsafe_allow_html=True,
    )


async def body() -> None:
    ####################################################################
    # Initialize User and Session State
    ####################################################################
    user_id = st.sidebar.text_input(":technologist: Username", value="Parent")

    ####################################################################
    # Model selector
    ####################################################################
    model_id = await selected_model()

    ####################################################################
    # Initialize Multi-Agent Team
    ####################################################################
    namemaster_team: Team
    if (
        agent_name not in st.session_state
        or st.session_state[agent_name]["agent"] is None
        or st.session_state.get("selected_model") != model_id
    ):
        logger.info("---*--- Creating NameMaster Multi-Agent Team ---*---")
        namemaster_team = get_namemaster_team(user_id=user_id, model_id=model_id)
        st.session_state[agent_name]["agent"] = namemaster_team
        st.session_state["selected_model"] = model_id
        
        # Load Team Session from the database only for new teams
        try:
            st.session_state[agent_name]["session_id"] = namemaster_team.load_session()
        except Exception:
            st.warning("Could not create Team session, is the database running?")
            return
    else:
        namemaster_team = st.session_state[agent_name]["agent"]

    ####################################################################
    # Load team runs (i.e. chat history) from memory if messages is empty
    ####################################################################
    if namemaster_team.memory and len(st.session_state[agent_name]["messages"]) == 0:
        agent_runs = namemaster_team.memory.runs
        if agent_runs is not None and len(agent_runs) > 0:  # type: ignore
            # If there are runs, load the messages
            logger.debug(f"Loading run history for session: {namemaster_team.session_id}")
            # Loop through the runs and add the messages to the messages list
            for agent_run in agent_runs:
                if not isinstance(agent_run, AgentRun):
                    continue
                if agent_run.message is not None:
                    await add_message(agent_name, agent_run.message.role, str(agent_run.message.content))
                if agent_run.response is not None:
                    await add_message(
                        agent_name, "assistant", str(agent_run.response.content), agent_run.response.tools
                    )

    ####################################################################
    # Debug Information (可以删除)
    ####################################################################
    with st.expander("🔍 Debug Info - Session State", expanded=False):
        st.write("**Current Session State:**")
        if agent_name in st.session_state:
            session_info = {
                "team_exists": st.session_state[agent_name]["agent"] is not None,
                "session_id": st.session_state[agent_name].get("session_id"),
                "messages_count": len(st.session_state[agent_name]["messages"]),
                "team_session_id": namemaster_team.session_id if namemaster_team else None,
                "selected_model": st.session_state.get("selected_model"),
                "team_type": "Multi-Agent System (Team + NamingSpecialist)",
                "team_members": len(namemaster_team.members) if namemaster_team and namemaster_team.members else 0,
                "dialogue_strategy": "Four-Stage Guided Journey",
            }
            st.json(session_info)
            
            st.write("**Recent Messages:**")
            recent_messages = st.session_state[agent_name]["messages"][-3:] if st.session_state[agent_name]["messages"] else []
            for i, msg in enumerate(recent_messages):
                st.write(f"{i+1}. {msg['role']}: {msg['content'][:100]}...")
        else:
            st.write("No session state found")

    ####################################################################
    # Naming Information Sidebar
    ####################################################################
    with st.sidebar:
        st.markdown("### 起名信息 Naming Info")
        st.markdown("提供以下信息获得更精准的起名建议：")
        
        surname = st.text_input("姓氏 Surname", placeholder="张")
        gender = st.selectbox("性别 Gender", ["男孩 Boy", "女孩 Girl", "不确定 Undecided"])
        birth_date = st.date_input("出生日期 Birth Date (optional)")
        birth_time = st.time_input("出生时间 Birth Time (optional)")
        preferences = st.text_area("特殊要求 Special Preferences", 
                                 placeholder="希望名字寓意聪明、健康等")
        
        if st.button("🎯 基于信息起名 Generate Names"):
            naming_info = f"""
            姓氏: {surname}
            性别: {gender}
            出生日期: {birth_date if birth_date else '未提供'}
            出生时间: {birth_time if birth_time else '未提供'}
            特殊要求: {preferences if preferences else '无特殊要求'}
            
            请根据以上信息为新生儿推荐3-5个好名字，包含详细的含义解释、文化背景和五行分析。
            """
            await add_message(agent_name, "user", naming_info)

    ####################################################################
    # Get user input
    ####################################################################
    if prompt := st.chat_input("💬 请告诉我您的起名需求... (How can I help with naming?)"):
        await add_message(agent_name, "user", prompt)

    ####################################################################
    # Show example inputs
    ####################################################################
    # Custom examples for naming
    example_messages = [
        "姓王，希望给女孩起一个寓意美好的名字",
        "我需要一个有文化内涵的男孩名字，姓李",
        "解释五行理论在起名中的应用",
        "推荐一些现代而不失传统的女孩名字",
        "姓陈，生于2024年春天，男孩，求好名",
    ]
    
    cols = st.columns(len(example_messages))
    for i, example in enumerate(example_messages):
        with cols[i]:
            if st.button(f"💡 {example[:8]}...", key=f"example_{i}"):
                await add_message(agent_name, "user", example)

    ####################################################################
    # Display agent messages
    ####################################################################
    for message in st.session_state[agent_name]["messages"]:
        if message["role"] in ["user", "assistant"]:
            _content = message["content"]
            if _content is not None:
                with st.chat_message(message["role"]):
                    # Display tool calls if they exist in the message
                    if "tool_calls" in message and message["tool_calls"]:
                        display_tool_calls(st.empty(), message["tool_calls"])
                    st.markdown(_content)

    ####################################################################
    # Generate response for user message
    ####################################################################
    last_message = st.session_state[agent_name]["messages"][-1] if st.session_state[agent_name]["messages"] else None
    if last_message and last_message.get("role") == "user":
        user_message = last_message["content"]
        logger.info(f"Responding to message: {user_message}")
        with st.chat_message("assistant"):
            # Create container for tool calls
            tool_calls_container = st.empty()
            resp_container = st.empty()
            with st.spinner("🤔 正在为您精心起名... Thinking of perfect names..."):
                response = ""
                try:
                    # Run the multi-agent team and stream the response
                    run_response = await namemaster_team.arun(user_message, stream=True)
                    async for resp_chunk in run_response:
                        # Display tool calls if available
                        if hasattr(resp_chunk, 'tools') and resp_chunk.tools and len(resp_chunk.tools) > 0:
                            display_tool_calls(tool_calls_container, resp_chunk.tools)

                        # Display response
                        if hasattr(resp_chunk, 'content') and resp_chunk.content is not None:
                            response += resp_chunk.content
                            resp_container.markdown(response)

                    # Add the response to the messages
                    if (namemaster_team.run_response is not None 
                        and hasattr(namemaster_team.run_response, 'tools') 
                        and namemaster_team.run_response.tools):
                        await add_message(agent_name, "assistant", response, namemaster_team.run_response.tools)
                    else:
                        await add_message(agent_name, "assistant", response)
                    
                    # Debug: Log current message count after response
                    logger.info(f"After response, messages count: {len(st.session_state[agent_name]['messages'])}")
                except Exception as e:
                    logger.error(f"Error during agent run: {str(e)}", exc_info=True)
                    error_message = f"抱歉，起名过程中遇到了问题: {str(e)}"
                    await add_message(agent_name, "assistant", error_message)
                    st.error(error_message)

    ####################################################################
    # Knowledge widget
    ####################################################################
    # Note: Team itself may have knowledge capabilities
    if hasattr(namemaster_team, 'knowledge') and namemaster_team.knowledge:
        await knowledge_widget(agent_name, namemaster_team)

    ####################################################################
    # Session selector
    ####################################################################
    await session_selector(agent_name, namemaster_team, get_namemaster_team, user_id, model_id)

    ####################################################################
    # About section
    ####################################################################
    await utilities_widget(agent_name, namemaster_team)


async def main():
    # Debug: Check if session state exists before initialization
    session_exists_before = agent_name in st.session_state
    if session_exists_before:
        logger.info(f"Session state for {agent_name} exists before init, messages count: {len(st.session_state[agent_name]['messages'])}")
    
    await initialize_agent_session_state(agent_name)
    
    # Debug: Check session state after initialization
    session_exists_after = agent_name in st.session_state
    if session_exists_after:
        logger.info(f"Session state for {agent_name} after init, messages count: {len(st.session_state[agent_name]['messages'])}")
    
    await header()
    await body()
    await about_agno()


if __name__ == "__main__":
    if check_password():
        asyncio.run(main())