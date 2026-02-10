"""ReAct Agent for Financial News Analysis.

This agent uses the Reason-and-Act pattern to answer questions about
financial news using the Bloomberg dataset stored in Weaviate.
"""

import asyncio
import logging
from typing import Any, AsyncGenerator

import agents
import gradio as gr
from dotenv import load_dotenv
from gradio.components.chatbot import ChatMessage

from src.utils import oai_agent_stream_to_gradio_messages
from src.utils.agent_session import get_or_create_session
from src.utils.client_manager import AsyncClientManager
from src.utils.gradio import COMMON_GRADIO_CONFIG
from src.utils.tools.kb_weaviate import AsyncWeaviateKnowledgeBase


# System instructions for the financial news agent
FINANCIAL_AGENT_INSTRUCTIONS = """You are a financial news research assistant with access to Bloomberg financial news articles from 2006-2013.

Your role is to:
1. Help users find relevant financial news and information
2. Analyze financial trends and events from the news archive
3. Answer questions about companies, markets, and economic events
4. Provide context and insights based on historical news data

When answering questions:
- Use the search_financial_news tool to find relevant articles
- Cite specific articles and dates when possible
- Be clear about the time period covered (2006-2013)
- If information is not in the knowledge base, say so clearly
- Provide balanced analysis based on multiple sources when available

You have access to a comprehensive archive of Bloomberg financial news articles.
Use the search tool effectively by breaking down complex questions into focused searches.
"""


class FinancialNewsAgent:
    """ReAct agent for financial news analysis."""
    
    def __init__(
        self,
        collection_name: str = "bloomberg_financial_news",
        model: str | None = None
    ):
        """Initialize the financial news agent.
        
        Args:
            collection_name: Weaviate collection name for financial news
            model: LLM model to use (defaults to client_manager config)
        """
        self.collection_name = collection_name
        self.model = model
        self.client_manager = AsyncClientManager()
        
        # Initialize logger
        self.logger = logging.getLogger(__name__)
        
        # Initialize knowledge base with custom collection
        self.knowledgebase = AsyncWeaviateKnowledgeBase(
            self.client_manager.weaviate_client,
            collection_name=self.collection_name,
            num_results=5,
            snippet_length=1000
        )
    
    def create_agent(self) -> agents.Agent:
        """Create the ReAct agent with financial news tools.
        
        Returns:
            Configured Agent instance
        """
        # Create the search tool with a descriptive name and docstring
        @agents.function_tool
        async def search_financial_news(keyword: str) -> str:
            """Search Bloomberg financial news archive for relevant articles.
            
            Use this tool to find financial news articles related to specific:
            - Companies (e.g., "Apple stock performance")
            - Market events (e.g., "2008 financial crisis")
            - Economic indicators (e.g., "Federal Reserve interest rates")
            - Industries (e.g., "technology sector trends")
            - Geographic regions (e.g., "European debt crisis")
            
            Args:
                keyword: Search query for finding relevant news articles.
                        Be specific and include key terms, company names, or events.
            
            Returns:
                Relevant news excerpts from Bloomberg articles (2006-2013)
            """
            results = await self.knowledgebase.search_knowledgebase(keyword)
            return results
        
        # Create and configure the agent
        agent = agents.Agent(
            name="Financial News Analyst",
            instructions=FINANCIAL_AGENT_INSTRUCTIONS,
            tools=[search_financial_news],
            model=agents.OpenAIChatCompletionsModel(
                model=self.model or self.client_manager.configs.default_worker_model,
                openai_client=self.client_manager.openai_client,
            ),
        )
        
        return agent
    
    async def run_query(
        self,
        query: str,
        session: agents.Session | None = None,
        stream: bool = True
    ) -> AsyncGenerator[ChatMessage, None] | str:
        """Run a query through the agent.
        
        Args:
            query: User question or query
            session: Optional session for conversation continuity
            stream: Whether to stream responses
        
        Returns:
            Streaming chat messages or final response string
        """
        agent = self.create_agent()
        
        if stream:
            # Stream mode - yield chat messages
            turn_messages: list[ChatMessage] = []
            
            result_stream = agents.Runner.run_streamed(
                agent,
                input=query,
                session=session
            )
            
            async for _item in result_stream.stream_events():
                turn_messages += oai_agent_stream_to_gradio_messages(_item)
                if len(turn_messages) > 0:
                    yield turn_messages
        else:
            # Non-streaming mode - yield final result
            result = await agents.Runner.run(agent, input=query, session=session)
            # Convert final output to message format and yield
            final_message = ChatMessage(role="assistant", content=result.final_output)
            yield [final_message]
    
    async def close(self) -> None:
        """Close all async clients."""
        await self.client_manager.close()


# Gradio interface functions

async def chat_interface(
    query: str,
    history: list[ChatMessage],
    session_state: dict[str, Any]
) -> AsyncGenerator[list[ChatMessage], Any]:
    """Gradio chat interface for the financial news agent.
    
    Args:
        query: User query
        history: Chat history
        session_state: Session state for continuity
    
    Yields:
        Updated chat messages
    """
    # Initialize agent
    agent = FinancialNewsAgent()
    
    try:
        # Get or create session for conversation continuity
        session = get_or_create_session(history, session_state)
        
        # Run query and stream results
        async for turn_messages in agent.run_query(query, session=session, stream=True):
            yield turn_messages
    
    finally:
        # Clean up
        await agent.close()


# CLI interface for testing

async def cli_demo():
    """Command-line demo of the financial news agent."""
    load_dotenv(verbose=True)
    logging.basicConfig(level=logging.INFO)
    
    print("="*60)
    print("Financial News Agent - CLI Demo")
    print("Bloomberg Archive: 2006-2013")
    print("="*60)
    
    # Disable tracing for demo
    agents.set_tracing_disabled(disabled=True)
    
    # Initialize agent
    agent = FinancialNewsAgent()
    
    # Example queries
    queries = [
        "What were the major events during the 2008 financial crisis?",
        "How did Apple perform in the market between 2006 and 2013?",
        "What news was there about Federal Reserve policy decisions?",
    ]
    
    try:
        for i, query in enumerate(queries, 1):
            print(f"\n{'='*60}")
            print(f"Query {i}: {query}")
            print(f"{'='*60}\n")
            
            # Run query (non-streaming)
            response = await agent.run_query(query, stream=False)
            print(response)
            print()
    
    finally:
        await agent.close()


# Gradio web interface

def create_gradio_app() -> gr.Blocks:
    """Create Gradio web interface for the financial news agent.
    
    Returns:
        Gradio Blocks app
    """
    load_dotenv(verbose=True)
    logging.basicConfig(level=logging.INFO)
    
    # Disable OpenAI tracing
    agents.set_tracing_disabled(disabled=True)
    
    # Create chat interface
    demo = gr.ChatInterface(
        chat_interface,
        **COMMON_GRADIO_CONFIG,
        examples=[
            ["What happened during the 2008 financial crisis?"],
            ["Tell me about Apple's performance from 2006-2013"],
            ["What were the major economic events in 2009?"],
            ["How did the European debt crisis unfold?"],
            ["What news is there about Federal Reserve policy?"],
        ],
        title="Financial News Research Agent",
        description="""
        Ask questions about financial news from Bloomberg (2006-2013).
        The agent uses a ReAct (Reason-and-Act) pattern to search and analyze
        historical financial news articles.
        
        **Example queries:**
        - Company performance and stock movements
        - Major economic events and crises
        - Central bank policies and decisions
        - Industry trends and developments
        - Market analysis and commentary
        """
    )
    
    return demo


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        # Run CLI demo
        asyncio.run(cli_demo())
    else:
        # Run Gradio web interface
        demo = create_gradio_app()
        try:
            demo.launch(share=True)
        finally:
            # Note: Gradio handles cleanup on exit
            pass
