# Multi-Agent Research System

A Streamlit app that researches a topic through a four-step LangChain pipeline: web search, page scraping, report writing, and AI critique.

## Features

- Searches for relevant sources using Tavily.
- Scrapes a selected result for additional context, with one fallback URL attempt.
- Generates a structured report with an introduction, key findings, conclusion, and sources.
- Reviews the report with a critic chain that returns a score, strengths, improvement areas, and verdict.
- Displays search results, scraped content, report, critic feedback, and per-step timings.
- Downloads the report or a bundle of the report and research inputs as Markdown.
- Keeps up to 10 results in session history.

## Tech Stack

Python, Streamlit, LangChain, Groq, Tavily, Requests, and BeautifulSoup.

## Setup

1. Clone this repository and enter the project directory.
2. Create and activate a virtual environment.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
