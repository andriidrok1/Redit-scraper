"""
Reddit Thread Summary Bot
Fetches Reddit threads and generates summaries using OpenAI API.
"""

import os
import re
import argparse
from dotenv import load_dotenv
import praw
from openai import OpenAI


def load_config():
    """Load configuration from environment variables."""
    load_dotenv()

    required_vars = [
        "REDDIT_CLIENT_ID",
        "REDDIT_CLIENT_SECRET",
        "OPENAI_API_KEY",
    ]

    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    return {
        "reddit_client_id": os.getenv("REDDIT_CLIENT_ID"),
        "reddit_client_secret": os.getenv("REDDIT_CLIENT_SECRET"),
        "reddit_user_agent": os.getenv("REDDIT_USER_AGENT", "RedditSummaryBot/1.0"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
    }


def create_reddit_client(config: dict) -> praw.Reddit:
    """Create and return a Reddit API client."""
    return praw.Reddit(
        client_id=config["reddit_client_id"],
        client_secret=config["reddit_client_secret"],
        user_agent=config["reddit_user_agent"],
    )


def extract_thread_id(url_or_id: str) -> str:
    """Extract thread ID from a Reddit URL or return the ID if already provided."""
    patterns = [
        r"reddit\.com/r/\w+/comments/(\w+)",
        r"redd\.it/(\w+)",
        r"^(\w+)$",
    ]

    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)

    raise ValueError(f"Could not extract thread ID from: {url_or_id}")


def fetch_thread(reddit: praw.Reddit, thread_id: str, comment_limit: int = 50) -> dict:
    """Fetch a Reddit thread with its comments."""
    submission = reddit.submission(id=thread_id)

    submission.comments.replace_more(limit=0)
    comments = []
    for comment in submission.comments.list()[:comment_limit]:
        if hasattr(comment, "body"):
            comments.append({
                "author": str(comment.author) if comment.author else "[deleted]",
                "body": comment.body,
                "score": comment.score,
            })

    comments.sort(key=lambda x: x["score"], reverse=True)

    return {
        "title": submission.title,
        "author": str(submission.author) if submission.author else "[deleted]",
        "selftext": submission.selftext,
        "score": submission.score,
        "num_comments": submission.num_comments,
        "subreddit": str(submission.subreddit),
        "url": submission.url,
        "comments": comments,
    }


def format_thread_for_summary(thread: dict) -> str:
    """Format thread data into a string for summarization."""
    parts = [
        f"Subreddit: r/{thread['subreddit']}",
        f"Title: {thread['title']}",
        f"Author: u/{thread['author']}",
        f"Score: {thread['score']} | Comments: {thread['num_comments']}",
        "",
    ]

    if thread["selftext"]:
        parts.append(f"Post content:\n{thread['selftext']}")
        parts.append("")

    parts.append("Top comments:")
    for i, comment in enumerate(thread["comments"][:20], 1):
        parts.append(f"\n[{i}] u/{comment['author']} (score: {comment['score']}):")
        parts.append(comment["body"][:500])

    return "\n".join(parts)


def generate_summary(client: OpenAI, thread_text: str, language: str = "Russian") -> str:
    """Generate a summary of the thread using OpenAI API."""
    prompt = f"""Analyze the following Reddit thread and provide a comprehensive summary in {language}.

Include:
1. Main topic and context of the discussion
2. Key points and arguments from the original post
3. Most important opinions and insights from the comments
4. General sentiment of the discussion
5. Any notable conclusions or takeaways

Thread content:
{thread_text}

Provide a well-structured summary:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": f"You are a helpful assistant that summarizes Reddit discussions. Provide clear, concise summaries in {language}.",
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=1500,
        temperature=0.7,
    )

    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(
        description="Reddit Thread Summary Bot - Summarize Reddit threads using AI"
    )
    parser.add_argument(
        "thread",
        help="Reddit thread URL or ID (e.g., https://reddit.com/r/python/comments/abc123 or abc123)",
    )
    parser.add_argument(
        "--comments",
        type=int,
        default=50,
        help="Maximum number of comments to fetch (default: 50)",
    )
    parser.add_argument(
        "--language",
        default="Russian",
        help="Language for the summary (default: Russian)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Also print raw thread data before summary",
    )

    args = parser.parse_args()

    try:
        config = load_config()
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("\nPlease create a .env file with required credentials.")
        print("See .env.example for reference.")
        return 1

    print(f"Initializing Reddit client...")
    reddit = create_reddit_client(config)

    print(f"Fetching thread...")
    try:
        thread_id = extract_thread_id(args.thread)
        thread = fetch_thread(reddit, thread_id, args.comments)
    except Exception as e:
        print(f"Error fetching thread: {e}")
        return 1

    print(f"Thread: {thread['title']}")
    print(f"Subreddit: r/{thread['subreddit']}")
    print(f"Comments loaded: {len(thread['comments'])}")
    print()

    thread_text = format_thread_for_summary(thread)

    if args.raw:
        print("=" * 60)
        print("RAW THREAD DATA:")
        print("=" * 60)
        print(thread_text)
        print()

    print("Generating summary...")
    print()

    openai_client = OpenAI(api_key=config["openai_api_key"])

    try:
        summary = generate_summary(openai_client, thread_text, args.language)
    except Exception as e:
        print(f"Error generating summary: {e}")
        return 1

    print("=" * 60)
    print("SUMMARY:")
    print("=" * 60)
    print(summary)

    return 0


if __name__ == "__main__":
    exit(main())
