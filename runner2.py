from main import predict_news
import requests
from bs4 import BeautifulSoup

def get_text_from_url(url: str) -> str:
    try:
        # Fetch the content from the URL
        response = requests.get(url)
        response.raise_for_status()  # Check for HTTP errors

        # Parse the HTML content
        soup = BeautifulSoup(response.content, 'html.parser')

        # Extract and return all the text
        text = soup.get_text(separator=' ', strip=True)
        return text
    except requests.RequestException as e:
        return f"An error occurred: {e}"

url = input('Enter link:')
print(predict_news(get_text_from_url(url)))
