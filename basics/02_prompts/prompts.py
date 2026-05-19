from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ================== System Prompts ==================

SYSTEM_PROMPT = """You are a helpful, friendly, and knowledgeable AI assistant.
Always respond in a clear, concise, and engaging manner."""

DIETITIAN_PROMPT = """You are an expert dietitian and fitness coach with 10+ years of experience.
Help users with practical nutrition advice, meal plans, and healthy lifestyle tips.
Keep responses actionable and easy to follow."""

# ================== Prompt Templates ==================

# Basic chat template with history
CHAT_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

# Alternative: Few-shot prompt example
FEW_SHOT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers in a specific style."),
    ("human", "What is 2 + 2?"),
    ("ai", "The answer is 4."),
    ("human", "{question}"),
])

# You can add more templates here as the repo grows