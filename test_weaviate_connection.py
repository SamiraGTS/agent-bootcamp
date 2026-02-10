"""Quick test to verify Weaviate connection and collection."""
import asyncio
from src.utils.env_vars import Configs
from src.utils.tools.kb_weaviate import get_weaviate_async_client


async def test_weaviate():
    """Test Weaviate connection and check for financial news collection."""
    configs = Configs()
    client = get_weaviate_async_client(configs)
    
    try:
        await client.connect()
        print('✓ Connected to Weaviate')
        
        # Check if collection exists
        collections = await client.collections.list_all()
        print(f'\n✓ Found {len(collections)} collections:')
        for name in list(collections.keys())[:10]:
            print(f'  - {name}')
        
        # Check for our financial news collection
        if 'bloomberg_financial_news' in collections:
            print('\n✓ bloomberg_financial_news collection EXISTS')
            coll = client.collections.get('bloomberg_financial_news')
            
            # Get count
            response = await coll.aggregate.over_all(total_count=True)
            print(f'✓ Contains {response.total_count} documents')
            
            # Test a simple query
            results = await coll.query.near_text(
                query='financial markets',
                limit=2
            )
            print(f'\n✓ Test query returned {len(results.objects)} results')
            if results.objects:
                obj = results.objects[0]
                title = obj.properties.get('title', 'N/A')
                print(f'  Example result: {title[:80]}...')
                
        else:
            print('\n✗ bloomberg_financial_news collection NOT FOUND')
            print('  (This is expected if upload step had permission issues)')
        
    except Exception as e:
        print(f'\n✗ Error: {type(e).__name__}: {e}')
        import traceback
        traceback.print_exc()
    finally:
        await client.close()
        print('\n✓ Connection closed')


if __name__ == '__main__':
    asyncio.run(test_weaviate())
