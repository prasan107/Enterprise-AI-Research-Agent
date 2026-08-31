import json
import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

from backend.services.search_service import get_search_provider


def main():
    provider = get_search_provider()

    print("Search provider:", type(provider).__name__)

    results = provider.search(
        "Generative AI enterprise software development productivity",
        max_results=3,
    )

    print(f"Results returned: {len(results)}")

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}:")
        print("Title:", result["title"])
        print("URL:", result["url"])
        print("Content preview:", result["content"][:200])


if __name__ == "__main__":
    main()