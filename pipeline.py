from agents import build_search_agent,build_scraper_agents, writer_Chain, critic_chain

def run_research_pipeline(topic : str) -> dict:

    state = {}

    #search agent working
    print("\n"+" ="*50)
    print("step 1 - search agent is working ... ")
    print("="*50)


    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about: {topic}")]

    })
    state["search_result"] = search_result['messages'][-1].content

    print("\n search result", state['search_result'])


     #Scrapping agent working
    print("\n"+" ="*50)
    print("step 2 - Scrapping agent is working ... ")
    print("="*50)


    reader_agent = build_scraper_agents()
    reader_result = reader_agent.invoke({
            "messages" : [("user", 
               f"based on the following search result about ' {topic}',"
               f"pick the most relevent URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_result'][:800]}")]
        })

    state["scraped_content"] = reader_result['messages'][-1].content

    print("\n scrapped content: \n", state['scraped_content'])


    #step 3 writer chain 
    print("\n"+" ="*50)
    print("step 3 - writer agent  is drafting the report ,working ... ")
    print("="*50)

    research_combined = (
        f"SEARCH RESULTS : \n {state['search_result']} \n\n"
        f"DETAILED SCRAPPED CONTENT : \n {state['scraped_content']}"
    )

    state["report"] = writer_Chain.invoke({
    "topic" : topic,
    "research" : research_combined
    })

    print("\n Final report \n",state['report'])

    #step 4 Critic report chain 
    print("\n"+" ="*50)
    print("step 3 - Critic is reviewing the report ... ")
    print("="*50)

    state["feedback"] = critic_chain.invoke({
        "report":state['report']
    })

    print("\n critic report \n", state['feedback'])

    return state


if __name__ == "__main__":
    topic = input("\n Enter a research topic - ")
    run_research_pipeline(topic)