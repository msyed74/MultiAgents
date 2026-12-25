#importing important libraries

from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv
from rich import print
load_dotenv()


tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str) -> str:
    """Search the web For recent and reliable information on a topic. Returns Titles, URLS, snippets"""
    results = tavily.search(query=query, max_results=2)

    out = []

    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:220]}\n"
        )

    return "\n-----\n".join(out)
#print(web_search.invoke("give me info about Karwane hasan asakri - kha Journeys of Madhya pradesh?"))

@tool 
def scrape_url(url: str) -> str:
    """Scrape and return clean context from a given URl for deeper reading"""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text,"html.parser")
        for tag in soup(["script","style","nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator = " ", strip=True)[:1800]
    except Exception as e:
        return f"could not scrape URL: {str(e)}"


#print(scrape_url.invoke("https://durantbarta.com/international/trump-announces-russia-ukraine-christmas-ceasefire-until-december-26"))