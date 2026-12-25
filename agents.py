from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

#model setup 
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=1500,
    max_retries=5,
)

#1st agents
def build_search_agent():
    return create_agent(
        model = llm,
        tools = [web_search],
        system_prompt=(
            "Call web_search ONCE with a focused query. "
            "Return a concise bullet list of the top 3 results with each exact Title, URL, "
            "and a 1-2 sentence summary. Keep the entire response under 250 words."
        ),
    )

#2nd agent
def build_scraper_agents():
    return create_agent(
        model = llm,
        tools = [scrape_url],
        system_prompt=(
            "Pick the single most relevant URL from the search results and call scrape_url ONCE. "
            "If scraping fails, you may try at most ONE fallback URL, then immediately stop and "
            "summarize what you found (or note the failure) in under 250 words."
        ),
    )

#Writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert reasearch writer. write clear, structured and insightful report"),
    ("human", """Write a detailed research report on the topic below.

Topic :{topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusions
- Sources (list all URLS found in the reaseach)

Be detailed, factual and proffesional
..."""),
])

writer_Chain = writer_prompt | llm | StrOutputParser()


#critic Chain
critic_prompt = ChatPromptTemplate.from_messages([
("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()