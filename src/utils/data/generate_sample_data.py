"""Create sample financial news data for testing when real dataset is unavailable.

This generates synthetic but realistic financial news articles for testing the pipeline.
"""

import pandas as pd
from datetime import datetime, timedelta
import random


def generate_sample_financial_news(num_articles: int = 100) -> pd.DataFrame:
    """Generate sample financial news articles for testing.
    
    Args:
        num_articles: Number of sample articles to generate
    
    Returns:
        DataFrame with sample financial news articles
    """
    print(f"Generating {num_articles} sample financial news articles...")
    
    # Sample companies and topics
    companies = [
        "Apple", "Microsoft", "Google", "Amazon", "Meta", "Tesla",
        "Goldman Sachs", "JP Morgan", "Bank of America", "Citigroup",
        "ExxonMobil", "Chevron", "Pfizer", "Johnson & Johnson"
    ]
    
    events = [
        "announces quarterly earnings",
        "stock rises on strong results",
        "faces regulatory challenges",
        "launches new product line",
        "reports revenue growth",
        "CEO discusses market outlook",
        "completes merger deal",
        "expands into new markets",
        "cuts workforce by",
        "invests in renewable energy"
    ]
    
    financial_terms = [
        "market volatility", "interest rates", "inflation concerns",
        "economic growth", "consumer spending", "tech sector",
        "oil prices", "Federal Reserve policy", "trade agreements",
        "stock market rally", "bond yields", "currency exchange"
    ]
    
    articles = []
    start_date = datetime(2006, 1, 1)
    end_date = datetime(2013, 12, 31)
    
    for i in range(num_articles):
        # Random date between 2006-2013
        days_diff = (end_date - start_date).days
        random_days = random.randint(0, days_diff)
        article_date = start_date + timedelta(days=random_days)
        
        # Generate article content
        company = random.choice(companies)
        event = random.choice(events)
        term = random.choice(financial_terms)
        
        title = f"{company} {event.split()[0]} amid {term}"
        
        # Generate article text
        text_templates = [
            f"{company} {event} today as analysts cite {term}. "
            f"The company's shares moved in after-hours trading following the announcement. "
            f"Industry experts note that this development reflects broader trends in {term}. "
            f"Investors are watching closely as {term} continues to impact the sector. "
            f"The announcement comes at a time when {term} remains a key concern for market participants.",
            
            f"In a significant development, {company} {event}, according to sources familiar with the matter. "
            f"This move is seen as a response to changing market conditions related to {term}. "
            f"Financial analysts have been monitoring the situation closely given recent fluctuations in {term}. "
            f"The company's leadership has emphasized their commitment to navigating challenges posed by {term}. "
            f"Market watchers expect this to have implications for the broader discussion around {term}.",
            
            f"{company} made headlines today as it {event} in what analysts describe as a strategic response to {term}. "
            f"The timing of this announcement is notable given current market dynamics surrounding {term}. "
            f"Industry observers point out that {company}'s decision reflects wider concerns about {term}. "
            f"Stakeholders have expressed varying opinions on how this will affect the company's position regarding {term}. "
            f"As the situation evolves, the focus remains on how {term} will shape future developments."
        ]
        
        text = random.choice(text_templates)
        
        category = random.choice([
            "Markets", "Companies", "Economy", "Technology",
            "Finance", "Energy", "Healthcare", "Banking"
        ])
        
        article = {
            "text": text,
            "title": title,
            "date": article_date.strftime("%Y-%m-%d"),
            "category": category,
            "source": "Bloomberg (Synthetic)"
        }
        
        articles.append(article)
    
    df = pd.DataFrame(articles)
    
    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)
    
    print(f"Generated {len(df)} sample articles")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Categories: {df['category'].unique().tolist()}")
    
    return df


def save_sample_data(output_path: str = "sample_financial_news.parquet", num_articles: int = 100):
    """Generate and save sample financial news data.
    
    Args:
        output_path: Path to save the parquet file
        num_articles: Number of articles to generate
    """
    df = generate_sample_financial_news(num_articles)
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to: {output_path}")
    return df


if __name__ == "__main__":
    import sys
    
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    df = save_sample_data(num_articles=num)
    
    print("\n" + "="*70)
    print("SAMPLE DATA GENERATED")
    print("="*70)
    print(f"Articles: {len(df)}")
    print(f"\nFirst article:")
    print(df.iloc[0].to_dict())
